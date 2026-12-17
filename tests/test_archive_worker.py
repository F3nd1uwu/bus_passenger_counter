from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from config.settings import Settings
from tools import archive_protocol as protocol
from tools import archive_engines as engines
from tools.archive_worker import ReviewRequired, confirmed_day, deliver_completed, execute, freeze_recipe, prepare_clock


class ArchiveWorkerTests(unittest.TestCase):
    def test_new_jobs_use_verified_shared_engines_and_record_first_frame_and_delivery(self):
        def fake_warm(cfg, path):
            for model in ('yolo', 'reid'):
                (path / model).mkdir()
                (path / model / 'graph.engine').write_bytes(model.encode())
            return {}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shared = root / 'shared'
            defaults = Settings(YOLO_TENSORRT_FP16=1, REID_TENSORRT_FP16=1)
            clock = Mock(payload={'source_sha256': 'a' * 64, 'decode_backend': 'nvdec'}, end_frame=10)
            with patch.object(engines, 'fingerprint', return_value='a' * 64), \
                    patch.object(engines, 'warm_models', side_effect=fake_warm) as warm:
                manifest, _ = engines.prepare(shared, defaults)
                for number in (7, 42, 761):
                    job = root / str(number)
                    attempt = job / 'attempt'
                    protocol.write(job / 'lease.json', dict(token='t', expires=time.monotonic() + 60))

                    def count(cfg, **options):
                        options['onnx_cache_guard']()
                        options['on_first_frame'](0)
                        self.assertEqual(options['onnx_cache_root'], job / 'prepared-engines')

                    spec = dict(root=str(job), attempt_dir=str(attempt), token='t', source='archive.mp4',
                                bus='BUS', camera='CAM', threads=1, profile='test2', backend='onnx',
                                inference_backend='cuda', video_decode_backend='nvdec', stage='count',
                                archive_sha256='a' * 64, archive_day=None)
                    with patch('tools.archive_worker.os', wraps=os) as worker_os, \
                            patch('config.settings.Settings.from_env', return_value=defaults), \
                            patch('core.camera_clock.ClockMap.load', return_value=clock), \
                            patch('tools.archive_worker.confirmed_day', return_value=None), \
                            patch('tools.archive_worker.deliver_completed', return_value=True), \
                            patch('core.service.run', side_effect=count):
                        worker_os.getenv.return_value = str(shared)
                        execute(spec)
                    self.assertEqual(protocol.read(attempt / 'result.json')['outcome'], 'succeeded')
                    self.assertEqual(protocol.read(attempt / 'engines.json'), dict(
                        generation=manifest, verified_after_load=True, verified_after_count=True))
                    timings = protocol.read(attempt / 'timings.json')
                    self.assertEqual(timings['first_frame_index'], 0)
                    self.assertGreaterEqual(timings['delivered_at'], timings['first_frame_at'])
                warm.assert_called_once()

    def test_worker_selects_osnet_tensorrt_through_real_service_and_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            attempt = root / 'attempt'
            source = root / 'recording.mp4'
            source.touch()
            protocol.write(root / 'lease.json', dict(token='full', expires=time.monotonic() + 60))
            spec = dict(root=str(root), attempt_dir=str(attempt), token='full', source=str(source),
                        bus='BENCH', camera='CAM', threads=1, profile='test2', backend='onnx',
                        inference_backend='cuda', video_decode_backend='nvdec')
            model = Mock(names={0: 'person'}, task='detect')
            clock = Mock(payload={}, end_frame=10)
            settings = Settings(YOLO_TENSORRT_FP16=1, REID_TENSORRT_FP16=1)
            with patch('config.settings.Settings.from_env', return_value=settings), \
                    patch('tools.archive_worker.prepare_clock', return_value=clock), \
                    patch('tools.archive_worker.freeze_recipe') as freeze, \
                    patch('core.service.ClockMap.load', return_value=clock), \
                    patch('core.service.os', Mock(getenv=lambda _: None)), \
                    patch('core.detector.YOLO', return_value=model), \
                    patch('core.detector.ReIDEncoder', side_effect=RuntimeError('stop after backend selection')) as encoder, \
                    self.assertLogs(level='ERROR'):
                execute(spec)
            self.assertEqual(freeze.call_args.args[0].REID_TENSORRT_FP16, 1)
            self.assertEqual(encoder.call_args.kwargs, dict(onnx_backend='tensorrt_fp16',
                             profile_prefix=attempt / 'reid-ort', trt_cache=str(root / 'tensorrt' / 'reid')))
            self.assertTrue((root / 'tensorrt' / 'reid').is_dir())
            self.assertTrue((root / 'tensorrt' / 'yolo').is_dir())

    def test_clock_stage_prepares_without_freezing_count_backend_or_opening_counter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            attempt = root / 'attempt'
            protocol.write(root / 'lease.json', dict(token='clock', expires=time.monotonic() + 60))
            spec = dict(root=str(root), attempt_dir=str(attempt), token='clock', source='recording.mp4',
                        bus='BUS', camera='CAM', threads=1, profile='test2', backend='onnx',
                        inference_backend='cuda', video_decode_backend='nvdec', stage='clock')
            clock = Mock(payload={'source_sha256': 'a' * 64})
            with patch('config.settings.Settings.from_env', return_value=Settings(YOLO_TENSORRT_FP16=1)), \
                 patch('tools.archive_worker.prepare_clock', return_value=clock) as prepare, \
                 patch('tools.archive_worker.confirmed_day', return_value='2026-11-01'), \
                 patch('tools.archive_worker.freeze_recipe') as freeze, patch('core.service.run') as run:
                execute(spec)
            self.assertEqual(prepare.call_args.args[0].ONNX_INFERENCE_BACKEND, 'cpu')
            self.assertEqual(prepare.call_args.args[0].YOLO_TENSORRT_FP16, 0)
            self.assertEqual(prepare.call_args.args[0].VIDEO_DECODE_BACKEND, 'nvdec')
            freeze.assert_not_called()
            run.assert_not_called()
            self.assertEqual(protocol.read(attempt / 'result.json'), dict(
                token='clock', outcome='clock_ready', error='', archive_sha256='a' * 64, archive_day='2026-11-01'))

    def test_confirmed_day_requires_matching_camera_evidence_at_both_edges(self):
        from core.camera_clock import ClockMap
        start = datetime(2026, 11, 1, 12, tzinfo=timezone.utc).timestamp()
        observations = [dict(frame=0, pts=0, timestamp=start), dict(frame=1, pts=1, timestamp=start + 1)]
        clock = ClockMap(dict(format='camera_clock_map_v1', end_frame=2,
                              segments=[dict(frame=0, pts=0, offset=start)], observations=observations))
        self.assertEqual(confirmed_day(clock, 'Europe/Saratov'), '2026-11-01')
        observations[-1]['timestamp'] = None
        self.assertIsNone(confirmed_day(clock, 'Europe/Saratov'))

    def test_unstarted_old_review_map_is_backed_up_and_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, state = root/'clock.json', root/'counter.sqlite3'
            protocol.write(output, dict(builder_sha256='previous-builder'))
            cfg = replace(Settings(), STATE_PATH=str(state))
            expected = object()
            with patch('core.camera_clock.sha256', return_value='current-builder'), \
                 patch('core.camera_clock.ClockMap.load', side_effect=[ValueError('unreviewed montage transitions'), expected]), \
                 patch('tools.build_clock_map.build', side_effect=lambda cfg, out, **kwargs: protocol.write(out, {'new': True})) as build:
                self.assertIs(prepare_clock(cfg, output, ''), expected)
            build.assert_called_once_with(cfg, output, allow_media_fallback=True)
            self.assertEqual(len(list(root.glob('clock.before-media-fallback-*.json'))), 1)
            self.assertEqual(protocol.read(output), {'new': True})

    def test_clock_upgrade_never_rewrites_an_existing_counter_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, state = root/'clock.json', root/'counter.sqlite3'
            protocol.write(output, dict(builder_sha256='previous-builder'))
            state.write_bytes(b'existing durable counter state')
            cfg = replace(Settings(), STATE_PATH=str(state))
            with patch('core.camera_clock.ClockMap.load', side_effect=ValueError('unreviewed montage transitions')), \
                 patch('tools.build_clock_map.build') as build, self.assertLogs(level='ERROR'):
                with self.assertRaises(ReviewRequired):
                    prepare_clock(cfg, output, '')
            build.assert_not_called()
            self.assertEqual(state.read_bytes(), b'existing durable counter state')
            self.assertEqual(protocol.read(output), dict(builder_sha256='previous-builder'))

    def test_clock_builder_failure_keeps_the_original_reason_in_private_logs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch('core.camera_clock.sha256', return_value='source'), \
                 patch('tools.build_clock_map.build', side_effect=ValueError('No readable camera date/time at frame 0')), \
                 self.assertLogs(level='ERROR') as captured:
                with self.assertRaises(ReviewRequired):
                    prepare_clock(Settings(), root/'clock.json', '')
            self.assertIn('No readable camera date/time at frame 0', '\n'.join(captured.output))

    def test_recipe_freezes_assets_but_never_writes_database_credentials(self):
        with tempfile.TemporaryDirectory() as folder:
            asset = Path(folder)/'model.bin'
            asset.write_bytes(b'first')
            cfg = replace(Settings(), DB_PASS='private-connection-password', MODEL_PATH=str(asset),
                          REID_MODEL_PATH=str(asset), TRACKER_PATH=str(asset), CLOCK_MODEL_PATH=str(asset))
            path = Path(folder)/'recipe.json'
            freeze_recipe(cfg, path)
            self.assertNotIn('private-connection-password', path.read_text())
            self.assertFalse(any(key.startswith('DB_') for key in protocol.read(path)))
            self.assertNotIn('YOLO_TENSORRT_FP16', protocol.read(path))
            freeze_recipe(replace(cfg, CPU_THREADS=2, DETECTOR_CPU_THREADS=2), path)
            with self.assertRaises(ReviewRequired):
                freeze_recipe(replace(cfg, CONFIDENCE=.33), path)
            with self.assertRaises(ReviewRequired):
                freeze_recipe(replace(cfg, VIDEO_DECODE_BACKEND='nvdec'), path)
            asset.write_bytes(b'changed')
            with self.assertRaises(ReviewRequired):
                freeze_recipe(cfg, path)

    def test_completed_means_final_delivery_succeeded(self):
        store = Mock(load=lambda:dict(payload=dict(completed=True)))
        db = Mock()
        with patch('database.local_store.LocalStore', return_value=store), patch('database.db_client.DatabaseClient', return_value=db), patch('core.service.synchronize') as sync:
            self.assertTrue(deliver_completed(Settings()))
            sync.assert_called_once_with(store, db)
            store.close.assert_called_once()
            db.close.assert_called_once()

    def test_database_failure_does_not_report_success(self):
        store = Mock(load=lambda:dict(payload=dict(completed=True)))
        with patch('database.local_store.LocalStore', return_value=store), patch('database.db_client.DatabaseClient'), patch('core.service.synchronize', side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                deliver_completed(Settings())
        store.close.assert_called_once()

    def test_partial_recording_cannot_be_marked_completed(self):
        store = Mock(load=lambda:dict(payload=dict(completed=False)))
        with patch('database.local_store.LocalStore', return_value=store), patch('database.db_client.DatabaseClient'), patch('core.service.synchronize') as sync:
            self.assertFalse(deliver_completed(Settings()))
            sync.assert_not_called()

    def test_worker_without_current_lease_does_not_start_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol.write(root/'lease.json', dict(token='other', expires=time.time()+60))
            execute(dict(root=folder, attempt_dir=str(root/'old'), token='old'))
            result = protocol.read(root/'old'/'result.json')
            self.assertEqual(result['outcome'], 'interrupted')
            self.assertEqual(result['token'], 'old')

    def test_busy_worker_lock_prevents_second_attempt(self):
        from tools.archive_resources import ProcessLock
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock = ProcessLock(root/'worker.lock')
            try:
                execute(dict(root=folder, attempt_dir=str(root/'next'), token='new'))
            finally:
                lock.close()
            self.assertEqual(protocol.read(root/'next'/'result.json')['outcome'], 'retry')


if __name__ == '__main__':
    unittest.main()
