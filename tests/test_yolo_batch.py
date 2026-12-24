import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.archive_profile import ArchiveProfile, direct
from core.archive_read_ahead import ReadAhead
from core.detector import PersonDetector
from core.service import batched_packets
from core.video_source import VideoFrame
from core.yolo_batch import BatchSession, model_profile, verified_shapes
from tools.archive_yolo_probe import METRICS, compare_boxes
from web.portal.archive_profile_export import attempt_profile


class BatchTests(unittest.TestCase):
    def test_tail_sizes_and_reused_decoder_memory(self):
        for tail in (1, 2, 3):
            with self.subTest(tail=tail):
                batches, output = self.consume(4+tail)
                self.assertEqual(batches, [[0, 1, 2, 3], list(range(4, 4+tail))])
                self.assertEqual(output, [(i, i, i, False, i) for i in range(4+tail)])
                for mode in ('early', 'inference'):
                    self.assertEqual(self.consume(4+tail, read_ahead=True, mode=mode), (batches, output))

    def test_resume_cursor_and_time_cut_split_batches(self):
        batches, output = self.consume(9, cut=5, cursor=5, resume_pts=2, skew=-2)
        self.assertEqual(batches, [[0, 1, 2], [3, 4], [5, 6, 7, 8]])
        self.assertEqual(output, [(i-2, i, i, True, i) for i in range(3)] +
                         [(i+2, i, i, False, i) for i in range(3, 9)])
        self.assertEqual(self.consume(9, cut=5, cursor=5, resume_pts=2, skew=-2, read_ahead=True), (batches, output))
        self.assertEqual(self.consume(9, cut=5, cursor=5, resume_pts=2, skew=-2, read_ahead=True, mode='inference'),
                         (batches, output))

    def test_prefetch_preserves_shape_and_timestamp_discontinuities(self):
        def factory():
            source = self.reader(7, cut=5)
            read = source.read
            def change_shape():
                packet = read()
                if packet is not None and packet.index >= 3:
                    packet.image = packet.image[:2]
                return packet
            source.read = change_shape
            return source
        batches = []
        def infer(images, *, before_run):
            before_run()
            batches.append((len(images), images[0].shape))
            return images, 0
        stop = Event()
        reader = ReadAhead(factory, stop, 0, None, False, profiling=False)
        try:
            packets = batched_packets(reader, SimpleNamespace(predict_appearance=infer), stop, direct,
                                      None, 0, None, False, None, read_ahead=True, read_ahead_start='inference')
            self.assertEqual([p[0].timestamp for p in packets if p is not None], list(range(7)))
            self.assertEqual(batches, [(3, (4, 4, 3)), (2, (2, 4, 3)), (2, (2, 4, 3))])
        finally:
            reader.close()

    def test_prefetch_starts_at_session_and_closes_full_queue_on_consumer_failure(self):
        ahead_ready = Event()
        owner_calls = []
        main = get_ident()
        maximum = []
        def factory():
            owner_calls.append(get_ident())
            source = self.reader(20)
            read = source.read
            def observed_read():
                owner_calls.append(get_ident())
                packet = read()
                if packet.index == 7:
                    ahead_ready.set()
                return packet
            source.read = observed_read
            source.close = lambda: owner_calls.append(get_ident())
            return source
        stop = Event()
        reader = ReadAhead(factory, stop, 0, None, False, profiling=True)
        def infer(images, *, before_run):
            self.assertEqual(get_ident(), main)
            self.assertFalse(ahead_ready.is_set())
            before_run()
            self.assertTrue(ahead_ready.wait(2))
            self.assertEqual([int(im[0, 0, 0]) for im in images], [0, 1, 2, 3])
            with reader.condition:
                maximum.append(reader.depth)
            raise RuntimeError('consumer failure')
        try:
            packets = batched_packets(reader, SimpleNamespace(predict_appearance=infer), stop, direct,
                                      None, 0, None, False, None, read_ahead=True, read_ahead_start='inference')
            with self.assertRaisesRegex(RuntimeError, 'consumer failure'):
                next(packets)
        finally:
            reader.close()
        self.assertFalse(reader.thread.is_alive())
        self.assertEqual(len(set(owner_calls)), 1)
        self.assertNotEqual(owner_calls[0], main)
        self.assertEqual(maximum, [4])
        _, counts = reader.take_stats()
        self.assertEqual((counts['read'], counts['transferred'], counts['max_depth']), (8, 4, 4))

    def test_prefetch_closes_full_queue_when_preparation_fails_or_is_cancelled(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                stop = Event()
                reader = ReadAhead(lambda: self.reader(20), stop, 0, None, False, profiling=True)
                def infer(images, *, before_run):
                    if cancel:
                        stop.set()
                        before_run()
                    raise ValueError('preprocessing failed')
                try:
                    packets = batched_packets(reader, SimpleNamespace(predict_appearance=infer), stop, direct,
                                              None, 0, None, False, None, read_ahead=True, read_ahead_start='inference')
                    with self.assertRaises(InterruptedError if cancel else ValueError):
                        next(packets)
                finally:
                    reader.close()
                self.assertFalse(reader.thread.is_alive())
                _, counts = reader.take_stats()
                self.assertEqual((counts['read'], counts['transferred']), (4, 4))

    def test_decoder_failure_is_ordered_after_buffered_frames(self):
        def factory():
            source = self.reader(10)
            read = source.read
            def fail():
                if source.index == 3:
                    raise ValueError('decode failure')
                return read()
            source.read = fail
            return source
        reader = ReadAhead(factory, Event(), 0, None, False, profiling=True)
        try:
            self.assertEqual([reader.take()[0].index for _ in range(3)], [0, 1, 2])
            with self.assertRaisesRegex(ValueError, 'decode failure'):
                reader.take()
        finally:
            reader.close()
        self.assertFalse(reader.thread.is_alive())
        self.assertFalse(reader.eof)

    def test_cancel_empty_queue_wakes_consumer_and_stops_owner(self):
        from threading import Thread

        entered = Event()
        release = Event()
        returned = []
        stop = Event()
        def factory():
            source = self.reader(1)
            def read():
                entered.set()
                release.wait(2)
                return None
            source.read = read
            return source
        reader = ReadAhead(factory, stop, 0, None, False, profiling=True)
        consumer = Thread(target=lambda: returned.append(reader.take()), daemon=True)
        try:
            self.assertTrue(entered.wait(2))
            consumer.start()
            stop.set()
            consumer.join(1)
            self.assertEqual([entry[0] for entry in returned], [None])
        finally:
            release.set()
            reader.close()
        self.assertFalse(reader.thread.is_alive())

    def test_cancel_during_inference_keeps_prefetched_frames_unapplied(self):
        stop = Event()
        reader = self.reader(9)
        def infer(images):
            stop.set()
            return images, 0
        packets = batched_packets(reader, SimpleNamespace(predict_appearance=infer), stop, direct, None, 0, None, False, None)
        self.assertEqual(list(packets), [])
        self.assertTrue(stop.is_set())
        self.assertEqual(reader.index, 4)

    @staticmethod
    def reader(count, cut=None, skew=0):
        buffer = np.zeros((4, 4, 3), dtype=np.uint8)
        reader = SimpleNamespace(index=skew, eof=False, total_frames=count, close=lambda: None)
        start = iter(range(count))

        def read():
            index = next(start, None)
            if index is None:
                reader.eof = True
                return None
            buffer.fill(index)
            packet = VideoFrame(buffer, index, reader.index, index == 0, index, index == cut)
            reader.index += 1
            return packet
        reader.read = read
        return reader

    def consume(self, count, cut=None, cursor=0, resume_pts=None, skew=0, read_ahead=False, mode='early'):
        batches = []
        def infer(images, *, before_run=None):
            if before_run:
                before_run()
            values = [int(image[0, 0, 0]) for image in images]
            batches.append(values)
            return values, 0
        stop = Event()
        def source():
            return self.reader(count, cut, skew)
        reader = (ReadAhead(source, stop, cursor, resume_pts, bool(skew), profiling=False)
                  if read_ahead else source())
        try:
            packets = batched_packets(reader, SimpleNamespace(predict_appearance=infer), stop, direct, None, cursor,
                                      resume_pts, bool(skew), None, read_ahead=read_ahead, read_ahead_start=mode)
            return batches, [(p[0].index, p[0].timestamp, p[0].media_seconds, p[1], p[2])
                             for p in packets if p is not None]
        finally:
            reader.close()

    def test_callback_after_validation_and_preparation_with_lazy_session(self):
        from config.settings import Settings

        calls = []
        input_info = SimpleNamespace(name='images', type='tensor(float)', shape=['batch', 3, 'h', 'w'])
        raw = Mock()
        raw.run.side_effect = lambda *_: calls.append('onnx')
        backend = SimpleNamespace(session=Mock(get_inputs=Mock(return_value=[input_info])))
        predictor = SimpleNamespace(model=SimpleNamespace(backend=backend, metadata={'dynamic': True}, stride=32),
                                    imgsz=(640, 640))
        detector = PersonDetector.__new__(PersonDetector)
        detector.batch_session = detector._configured_backend = detector.archive_profile = None
        detector.yolo_batch = 4
        detector.cfg = Settings(YOLO_TENSORRT_FP16=1)
        detector.yolo_cache = Path('cache')
        detector.onnx_profile_prefix = None
        detector.appearance_tracker = SimpleNamespace(detection_floor=.1)
        failure = None
        def predict(images, **_):
            calls.append('prepare')
            detector._configure_onnx(predictor)
            if failure == 'prepare':
                raise RuntimeError('preparation failed')
            backend.session.run(None, {'images': np.empty((1 if failure == 'shape' else len(images), 3, 384, 640))})
            return images
        detector.model = SimpleNamespace(predict=predict, predictor=predictor)
        grant = lambda: calls.append('grant')
        with patch('core.onnx_runtime.onnx_session', return_value=raw):
            detector.predict_appearance([None]*4, before_run=grant)
            self.assertEqual(calls, ['prepare', 'grant', 'onnx'])
            for failure in ('prepare', 'shape'):
                calls.clear()
                with self.assertRaises(RuntimeError):
                    detector.predict_appearance([None]*3, before_run=grant)
                self.assertEqual(calls, ['prepare'])
                self.assertIsNone(detector.batch_session.before_run)
            failure = None
            calls.clear()
            raw.run.side_effect = RuntimeError('onnx failure')
            with self.assertRaisesRegex(RuntimeError, 'onnx failure'):
                detector.predict_appearance([None]*2, before_run=grant)
            self.assertEqual(calls, ['prepare', 'grant'])
            self.assertIsNone(detector.batch_session.before_run)
            calls.clear()
            raw.run.side_effect = lambda *_: calls.append('onnx')
            detector.predict_appearance([None])
            self.assertEqual(calls, ['prepare', 'onnx'])

    def test_session_validates_real_input_instead_of_ultralytics_request(self):
        image = SimpleNamespace(name='images', type='tensor(float)', shape=['batch', 3, 'h', 'w'])
        shapes = model_profile([image], (640, 640), 32)
        self.assertEqual(shapes['trt_profile_opt_shapes'], 'images:4x3x480x640')
        session = Mock()
        guard = BatchSession(session, shapes)
        guard.expect(4)
        with self.assertRaisesRegex(RuntimeError, 'expected one'):
            guard.run(None, {'images': np.empty((1, 3, 384, 640))})
        session.run.assert_not_called()
        guard.run(None, {'images': np.empty((4, 3, 384, 640))})
        session.run.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'expected one'):
            guard.run(None, {'images': np.empty((4, 3, 384, 640))})
        self.assertEqual(verified_shapes([{'input_type_shape': [{'float': [4, 3, 384, 640]}]}]),
                         [(4, 3, 384, 640)])
        image.shape[0] = 1
        with self.assertRaisesRegex(ValueError, 'Unsupported YOLO input'):
            model_profile([image], (640, 640), 32)

    def test_profile_counts_one_call_for_four_frames(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'profile-windows.jsonl'
            profile = ArchiveProfile(path, interval_ns=1)
            profile.details['resume_count'] = 0
            profile.switch('count')
            profile.yolo_batch(4, 'full', False, 120, {'inference': .00002})
            for frame in range(4):
                profile.frame(frame, frame, profile.started, 0, {'yolo': (0, 30)}, flush=frame == 3)
            profile.yolo_batch(2, 'eof', False, 50, {})
            for frame in (4, 5):
                profile.frame(frame, frame, profile.started, 0, {'yolo': (0, 25)}, flush=frame == 5)
            path.with_name('profile.json').write_text(json.dumps(profile.finish()))
            attempt, rows, coverage = attempt_profile(path, dict(job=1, attempt=1))
            self.assertEqual(attempt['stages']['yolo'], [2, 170])
            self.assertEqual(attempt['yolo_summary']['count']['input_sizes'], {'4': 1, '2': 1})
            self.assertEqual(attempt['yolo_summary']['count']['tails'], {'eof': 1})
            self.assertEqual(coverage, [(0, 4), (4, 6)])
            self.assertEqual(sum(row['scenes'].get('0', {}).get('yolo', [0, 0])[1] for row in rows), 170)

    def test_probe_matches_boxes_and_reports_unmatched_and_numeric_differences(self):
        stats = dict.fromkeys(METRICS, 0)
        stats['iou_min'] = 1
        compare_boxes([(0, 0, 10, 10, .8, 0), (50, 50, 60, 60, .8, 0)],
                      [(0, 0, 10, 10, .7, 1), (80, 80, 90, 90, .8, 0)], stats)
        self.assertEqual(stats['matched'], 1)
        self.assertEqual(stats['unmatched_1'], 1)
        self.assertEqual(stats['unmatched_4'], 1)
        self.assertEqual(stats['class_mismatches'], 1)
        self.assertEqual(stats['confidence_mismatches'], 1)
