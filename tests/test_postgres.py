"""Opt-in integration tests: TEST_DB_PORT must point at a disposable PostgreSQL."""
from datetime import datetime, timezone
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from uuid import UUID, uuid4
from unittest.mock import patch

import cv2
import numpy as np
import psycopg2

from config.settings import Settings
from core.counter_engine import PassengerCounterEngine
from core.service import synchronize
from core.service import run
from core.types import CrossingEvent, Detection
from database.db_client import DatabaseClient
from database.local_store import LocalStore


@unittest.skipUnless(os.getenv("TEST_DB_PORT"), "Set TEST_DB_PORT for disposable PostgreSQL tests")
class PostgresTests(unittest.TestCase):
    def test_portal_export_uses_exact_checkpoint_key_even_for_same_bus_and_camera(self):
        from web.portal.archive_export import postgres_rows

        payload = {'bus_id': self.bus, 'camera_id': self.cfg.CAMERA_ID, 'engine': {'day': '2026-11-15'},
                   'completed': True, 'next_frame': 12, 'processed_source_frames': 12,
                   'record_totals': {'in': 1, 'out': 0, 'complete': True}}
        other = self.source_key + '-other'
        first = self.event()
        second = self.event()
        self.db.deliver([dict(first, source_key=self.source_key), dict(second, source_key=other)],
                        {'source_key': self.source_key, 'revision': 1, 'payload': payload})
        checkpoint, events = postgres_rows(self.db, self.source_key)
        self.assertEqual(checkpoint['record_totals'], payload['record_totals'])
        self.assertEqual([str(event[0]) for event in events], [first['event_id']])

    def test_parallel_initialization_of_fresh_schema(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from psycopg2 import sql
        schema = 'counter_init_test_' + uuid4().hex
        with self.db.get_cursor() as cursor:
            cursor.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        clients = [DatabaseClient('127.0.0.1', int(os.environ['TEST_DB_PORT']),
                                  'bus_analytics', 'bus_counter', 'test-local-only') for _ in range(4)]
        barrier = Barrier(4)
        def initialize(client):
            client.params['options'] += ' -c search_path=' + schema
            barrier.wait(timeout=10)
            client.initialize()
            with client.get_cursor() as cursor:
                cursor.execute('SELECT COUNT(*) FROM counter_runtime_state')
                return cursor.fetchone()[0]
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(initialize, clients)), [0, 0, 0, 0])
        finally:
            for client in clients:
                client.close()
            with self.db.get_cursor() as cursor:
                cursor.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))

    def setUp(self):
        self.bus = "TEST_" + uuid4().hex[:20]
        self.cfg = Settings(TIME_SOURCE="pts", BUS_ID=self.bus)
        self.db = DatabaseClient("127.0.0.1", int(os.environ["TEST_DB_PORT"]),
                                 "bus_analytics", "bus_counter", "test-local-only")
        self.db.initialize()
        self.source_key = uuid4().hex

    def tearDown(self):
        with self.db.get_cursor() as cur:
            for table in ("raw_passenger_events", "daily_passenger_traffic", "current_day_passenger_traffic"):
                cur.execute(f"DELETE FROM {table} WHERE bus_id=%s", (self.bus,))
            cur.execute("DELETE FROM counter_runtime_state WHERE source_key=%s", (self.source_key,))
        self.db.close()

    def event(self, direction="IN", counted=True):
        return CrossingEvent.create(self.cfg, datetime(2026, 11, 6, 22, tzinfo=timezone.utc),
                                    direction, 10, "person", counted,
                                    "COUNTED" if counted else "REPEAT_WITHIN_HOUR").to_dict()

    def test_duplicate_delivery_cannot_increment_twice(self):
        events = [self.event(), self.event("OUT"), self.event(counted=False)]
        self.db.deliver(events)
        self.db.deliver(events)
        with self.db.get_cursor() as cur:
            cur.execute("SELECT total_passengers,total_out,traffic_date::text FROM daily_passenger_traffic WHERE bus_id=%s", (self.bus,))
            self.assertEqual(cur.fetchone(), (1, 1, "2026-11-07"))
            cur.execute("SELECT total_in,total_out FROM current_day_passenger_traffic WHERE bus_id=%s", (self.bus,))
            self.assertEqual(cur.fetchone(), (1, 1))
            cur.execute("SELECT COUNT(*) FROM raw_passenger_events WHERE bus_id=%s", (self.bus,))
            self.assertEqual(cur.fetchone()[0], 3)

    def test_failed_batch_rolls_back_event_and_aggregate(self):
        good, invalid = self.event(), self.event()
        invalid["camera_id"] = "X" * 33
        with self.assertRaises(psycopg2.DataError):
            self.db.deliver([good, invalid])
        with self.db.get_cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM raw_passenger_events WHERE bus_id=%s", (self.bus,))
            self.assertEqual(cur.fetchone()[0], 0)
            cur.execute("SELECT COUNT(*) FROM daily_passenger_traffic WHERE bus_id=%s", (self.bus,))
            self.assertEqual(cur.fetchone()[0], 0)

    def test_checkpoint_and_event_replayed_after_lost_acknowledgement(self):
        with tempfile.TemporaryDirectory() as folder:
            store = LocalStore(Path(folder) / "state.db")
            try:
                event = CrossingEvent(**self.event())
                engine = PassengerCounterEngine(self.cfg)
                engine.day = event.traffic_date
                payload = {"engine": engine.snapshot(), "next_frame": 42, "completed": False,
                           "bus_id": self.bus, "camera_id": self.cfg.CAMERA_ID}
                store.save(self.source_key, payload, [event])
                # Simulate PostgreSQL commit followed by process death before local ack.
                self.db.deliver(store.pending(), store.load())
                self.assertEqual(store.pending_count(), 1)
                synchronize(store, self.db)
                self.assertEqual(store.pending_count(), 0)
                self.assertEqual(self.db.load_checkpoint(self.source_key)["payload"]["next_frame"], 42)
                with self.db.get_cursor() as cur:
                    cur.execute("SELECT total_passengers FROM daily_passenger_traffic WHERE bus_id=%s", (self.bus,))
                    self.assertEqual(cur.fetchone()[0], 1)
            finally:
                store.close()

    def test_checkpoint_cannot_regress(self):
        payload = {"engine": PassengerCounterEngine(self.cfg).snapshot(), "bus_id": self.bus,
                   "camera_id": self.cfg.CAMERA_ID, "next_frame": 100}
        self.db.deliver([], {"source_key": self.source_key, "revision": 5, "payload": payload})
        payload = dict(payload, next_frame=10)
        self.db.deliver([], {"source_key": self.source_key, "revision": 4, "payload": payload})
        self.assertEqual(self.db.load_checkpoint(self.source_key)["payload"]["next_frame"], 100)

    def test_equal_revision_does_not_rewrite_runtime_or_heartbeat(self):
        engine = PassengerCounterEngine(self.cfg)
        engine.day = '2026-11-15'
        payload = {"engine": engine.snapshot(), "bus_id": self.bus, "camera_id": self.cfg.CAMERA_ID,
                   "next_frame": 100}
        checkpoint = {"source_key": self.source_key, "revision": 5, "payload": payload}
        self.db.deliver([], checkpoint)
        with self.db.get_cursor() as cur:
            cur.execute('SELECT xmin::text, updated_at FROM counter_runtime_state WHERE source_key=%s', (self.source_key,))
            before = cur.fetchone()
            cur.execute('SELECT updated_at FROM current_day_passenger_traffic WHERE bus_id=%s', (self.bus,))
            heartbeat = cur.fetchone()
        payload['next_frame'] = 200
        self.db.deliver([], checkpoint)
        with self.db.get_cursor() as cur:
            cur.execute('SELECT xmin::text, updated_at FROM counter_runtime_state WHERE source_key=%s', (self.source_key,))
            self.assertEqual(cur.fetchone(), before)
            cur.execute('SELECT updated_at FROM current_day_passenger_traffic WHERE bus_id=%s', (self.bus,))
            self.assertEqual(cur.fetchone(), heartbeat)
        self.assertEqual(self.db.load_checkpoint(self.source_key)['payload']['next_frame'], 100)

    def test_schema_migration_can_run_repeatedly(self):
        self.db.initialized = False
        self.db.initialize()
        self.db.deliver([self.event()])

    def test_server_connection_loss_can_be_retried(self):
        self.db.close()
        self.db.deliver([self.event()])
        with self.db.get_cursor() as cur:
            cur.execute("SELECT pg_backend_pid()")
            pid = cur.fetchone()[0]
        other = psycopg2.connect(**self.db.params)
        try:
            other.autocommit = True
            with other.cursor() as cur:
                cur.execute("SELECT pg_terminate_backend(%s)", (pid,))
        finally:
            other.close()
        event = self.event("OUT")
        with self.assertRaises((psycopg2.OperationalError, psycopg2.InterfaceError)):
            self.db.deliver([event])
        self.db.deliver([event])

    def _service_config(self, folder):
        path = Path(folder)
        video = path / "crossing.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 100))
        self.assertTrue(writer.isOpened())
        for y in [20, 20, 50, 80, 80, 80]:
            writer.write(np.full((100, 100, 3), y, np.uint8))
        writer.release()
        for name in ("reid.pt", "vest.pt"):
            (path / name).write_bytes(b"test stub: not a real model")
        return replace(self.cfg, VIDEO_SOURCE=str(video), VIDEO_START="2026-11-06T22:00:00+00:00",
                       DB_PORT=int(os.environ["TEST_DB_PORT"]), DB_PASS="test-local-only",
                       STATE_PATH=str(path / "runtime.db"), REID_MODEL_PATH=str(path / "reid.pt"),
                       VEST_MODEL_PATH=str(path / "vest.pt"))

    def test_service_restart_mid_crossing_and_completed_file(self):
        class DetectorStub:
            def __init__(self, *args, **kwargs):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y - 10, 60, y + 10), 1, np.array([1, 0]), 0)]

        with tempfile.TemporaryDirectory() as folder, patch("core.service.PersonDetector", DetectorStub):
            cfg = self._service_config(folder)
            from core.service import configuration_key
            self.source_key = configuration_key(cfg)
            self.assertEqual(run(cfg, max_frames=3)["in"], 0)
            self.assertEqual(run(cfg)["in"], 1)
            self.assertEqual(run(cfg)["frames"], 0)
            with self.db.get_cursor() as cur:
                cur.execute("SELECT total_passengers FROM daily_passenger_traffic WHERE bus_id=%s", (self.bus,))
                self.assertEqual(cur.fetchone()[0], 1)

    def test_profile_preserves_processing_and_delivered_crossing_events(self):
        from core.archive_profile import ArchiveProfile

        class Detector:
            reid = None
            frame_profile = (1, {})

            def __init__(self, *args, **kwargs):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y-10, 60, y+10), 1, np.array([1, 0]), 0)]

        with tempfile.TemporaryDirectory() as work, patch('core.service.PersonDetector', Detector):
            root = Path(work)
            cfg = self._service_config(root)
            progress = []
            first = run(cfg, on_progress=progress.append)
            with self.db.get_cursor() as cur:
                cur.execute('SELECT source_key FROM raw_passenger_events WHERE bus_id=%s', (self.bus,))
                self.source_key = cur.fetchone()[0]
                cur.execute('SELECT event_type,counted,reason,traffic_date,detected_at FROM raw_passenger_events WHERE bus_id=%s', (self.bus,))
                events = cur.fetchall()
            self.assertTrue(events)
            self.tearDown()  # Run the same recording again from an empty checkpoint and event ledger.
            profile = ArchiveProfile(root / 'windows.jsonl', interval_ns=1)
            measured_progress = []
            second = run(replace(cfg, STATE_PATH=str(root / 'measured.sqlite3')),
                         on_progress=measured_progress.append, profile=profile)
            self.assertEqual(profile.finish()['frames'], first['frames'])
            self.assertEqual(second, first)
            self.assertEqual({key: value for key, value in measured_progress[-1].items() if key != 'processing_fps'},
                             {key: value for key, value in progress[-1].items() if key != 'processing_fps'})
            with self.db.get_cursor() as cur:
                cur.execute('SELECT event_type,counted,reason,traffic_date,detected_at FROM raw_passenger_events WHERE bus_id=%s', (self.bus,))
                self.assertEqual(cur.fetchall(), events)

    def test_record_totals_cover_two_days_and_restart(self):
        from datetime import timedelta
        from core.video_source import VideoFrame
        class Reader:
            fps, total_frames = 10, 12
            def __init__(self, cfg, start=None, resume_frame=0, **kwargs):
                self.index, self.start, self.eof = resume_frame, start, False
            def read(self):
                i = self.index
                if i >= 12:
                    self.eof = True
                    return None
                self.index += 1
                image = np.full((100,100,3), [20,20,50,80,80,80][i%6], np.uint8)
                return VideoFrame(image, self.start+timedelta(days=i//6, seconds=i/10), i, i==0, i/10)
            def close(self):
                pass
        class Detector:
            def __init__(self, *args, **kwargs):pass
            def reset(self):pass
            def detect(self, frame):
                y = float(frame.mean())
                return [Detection(1, (40,y-10,60,y+10),1,np.array([1,0]),0)]
        with tempfile.TemporaryDirectory() as folder, patch('core.service.PersonDetector', Detector), patch('core.service.VideoSource', Reader):
            cfg = self._service_config(folder)
            from core.service import configuration_key
            self.source_key = configuration_key(cfg)
            progress=[]
            run(cfg, max_frames=8, on_progress=progress.append)
            self.assertEqual(progress[-1]['counted_in'], 1)
            run(cfg, on_progress=progress.append)
            self.assertEqual(progress[-1]['counted_in'], 2)
            self.assertTrue(progress[-1]['totals_complete'])
            run(cfg, on_progress=progress.append)
            self.assertEqual(progress[-1]['counted_in'], 2)
            with self.db.get_cursor() as cur:
                cur.execute('SELECT COUNT(*),SUM(total_passengers) FROM daily_passenger_traffic WHERE bus_id=%s',(self.bus,))
                self.assertEqual(tuple(map(int,cur.fetchone())), (2,2))

    def test_yolo_batches_replay_last_applied_checkpoint_and_preserve_crossings(self):
        from datetime import timedelta
        from types import SimpleNamespace
        from core.archive_profile import ArchiveProfile
        from core.service import configuration_key
        from core.video_source import VideoFrame

        class Reader:
            fps, total_frames = 10, 6
            read_until = 0

            def __init__(self, _cfg, start, resume_frame, **_kwargs):
                self.index = resume_frame
                self.start = start
                self.eof = False
                self.buffer = np.zeros((100, 100, 3), np.uint8)

            def read(self):
                i = self.index
                if i == self.total_frames:
                    self.eof = True
                    return None
                self.index += 1
                type(self).read_until = self.index
                self.buffer.fill((20, 20, 50, 80, 80, 80)[i])
                return VideoFrame(self.buffer, self.start + timedelta(seconds=i/10), i, i == 0, i/10)

            def close(self):
                pass

        class Detector:
            fail_once = False
            frame_profile = (1, {})

            def __init__(self, *_args, **_kwargs):
                self.reid = SimpleNamespace(onnx_audit={}, session=None)
                self.seen = 0

            def reset(self):
                pass

            def detect(self, frame):
                y = int(frame[0, 0, 0])
                return [Detection(1, (40, y-10, 60, y+10), 1, np.array([1, 0]), 0)]

            def predict_appearance(self, images, *, before_run=None):
                self.expected_batch = len(images)
                if before_run:
                    before_run()
                return [SimpleNamespace(speed={}, marker=int(frame[0, 0, 0])) for frame in images], 120

            def apply_appearance(self, frame, result, _elapsed, *, shared):
                if result.marker != frame[0, 0, 0] or not shared:
                    raise AssertionError('Batch frame and post-NMS result are out of sequence')
                self.seen += 1
                if self.seen == 3 and type(self).fail_once:
                    type(self).fail_once = False
                    raise RuntimeError('interrupted inside batch')
                return self.detect(frame)

            def tensorrt_audit(self, _sizes=()):
                return {}

        def result_rows():
            with self.db.get_cursor() as cur:
                cur.execute('SELECT event_type,counted,reason,traffic_date,detected_at,track_id '
                            'FROM raw_passenger_events WHERE bus_id=%s ORDER BY id', (self.bus,))
                return cur.fetchall()

        def checkpoint(path):
            store = LocalStore(path)
            try:
                return store.load()['payload']
            finally:
                store.close()

        with tempfile.TemporaryDirectory() as work, patch('core.service.PersonDetector', Detector), \
                patch('core.service.VideoSource', Reader), patch('core.counter_engine.uuid4', return_value=UUID(int=1)):
            root = Path(work)
            cfg = replace(self._service_config(root), MODEL_PATH='models/candidates/person_test2_v2.onnx',
                          REID_MODEL_PATH='models/person_reid.onnx', VEST_MODEL_PATH='models/candidates/work_vest_v4.onnx',
                          TRACKING_MODE='appearance', ONNX_INFERENCE_BACKEND='cuda', VIDEO_DECODE_BACKEND='nvdec',
                          YOLO_TENSORRT_FP16=1, REID_TENSORRT_FP16=1, CHECKPOINT_INTERVAL_SEC=1000)
            self.source_key = configuration_key(cfg)
            options = dict(onnx_audit_dir=root, onnx_cache_root=root, onnx_cache_guard=lambda: None)
            run(cfg, **options, yolo_batch=4, read_ahead=True)
            baseline, events = checkpoint(cfg.STATE_PATH), result_rows()
            self.assertTrue(events)
            self.tearDown()
            cfg = replace(cfg, STATE_PATH=str(root / 'batch.sqlite3'))
            Detector.fail_once = True
            with self.assertRaisesRegex(RuntimeError, 'inside batch'):
                run(cfg, **options, yolo_batch=4, read_ahead=True, read_ahead_start='inference')
            self.assertGreaterEqual(Reader.read_until, 4)
            self.assertEqual(checkpoint(cfg.STATE_PATH)['next_frame'], 1)
            profile = ArchiveProfile(root / 'windows.jsonl')
            run(cfg, **options, yolo_batch=4, profile=profile, read_ahead=True, read_ahead_start='inference')
            measured = profile.finish()
            self.assertEqual((measured['frames'], measured['warmup_frames']), (5, 1))
            self.assertEqual([measured['counts'][key] for key in ('reader_grants', 'reader_granted_frames',
                                                                 'yolo_session_runs', 'yolo_session_frames')], [3, 6, 3, 6])
            self.assertEqual({key: measured['read_ahead'][key] for key in ('read', 'transferred', 'applied')},
                             {'read': 6, 'transferred': 6, 'applied': 5})
            self.assertEqual(checkpoint(cfg.STATE_PATH), baseline)
            self.assertEqual(result_rows(), events)

    def test_file_replays_unsaved_frames_with_long_checkpoint_interval(self):
        class InterruptedDetector:
            fail_once = True

            def __init__(self, *args, **kwargs):
                self.seen = 0

            def reset(self):
                pass

            def detect(self, frame):
                self.seen += 1
                if self.seen == 6 and type(self).fail_once:
                    type(self).fail_once = False
                    raise RuntimeError('test process failure between checkpoints')
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y - 10, 60, y + 10), 1, np.array([1, 0]), 0)]

        with tempfile.TemporaryDirectory() as folder, patch('core.service.PersonDetector', InterruptedDetector):
            cfg = replace(self._service_config(folder), CHECKPOINT_INTERVAL_SEC=10.0)
            from core.service import configuration_key
            self.source_key = configuration_key(cfg)
            with self.assertRaisesRegex(RuntimeError, 'between checkpoints'):
                run(cfg)
            # The crossing already happened, but its event and cursor were
            # not committed. Restart must recreate it exactly once.
            with self.db.get_cursor() as cur:
                cur.execute('SELECT COUNT(*) FROM raw_passenger_events WHERE bus_id=%s', (self.bus,))
                self.assertEqual(cur.fetchone()[0], 0)
            store = LocalStore(cfg.STATE_PATH)
            try:
                self.assertEqual(store.load()['payload']['next_frame'], 1)
            finally:
                store.close()
            self.assertEqual(run(cfg)['in'], 1)
            self.assertEqual(run(cfg)['frames'], 0)
            with self.db.get_cursor() as cur:
                cur.execute('SELECT COUNT(*) FROM raw_passenger_events WHERE bus_id=%s AND counted', (self.bus,))
                self.assertEqual(cur.fetchone()[0], 1)

    def test_service_keeps_outbox_during_database_outage(self):
        class DetectorStub:
            def __init__(self, *args, **kwargs):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y - 10, 60, y + 10), 1, np.array([1, 0]), 0)]

        with tempfile.TemporaryDirectory() as folder, patch("core.service.PersonDetector", DetectorStub):
            cfg = self._service_config(folder)
            from core.service import configuration_key
            self.source_key = configuration_key(cfg)
            with patch.object(DatabaseClient, "deliver", side_effect=psycopg2.OperationalError("test outage")):
                self.assertEqual(run(cfg)["in"], 1)
            store = LocalStore(cfg.STATE_PATH)
            try:
                self.assertEqual(store.pending_count(), 1)
            finally:
                store.close()
            self.assertEqual(run(cfg)["frames"], 0)
            with self.db.get_cursor() as cur:
                cur.execute("SELECT total_passengers FROM daily_passenger_traffic WHERE bus_id=%s", (self.bus,))
                self.assertEqual(cur.fetchone()[0], 1)

    def test_camera_clock_drives_event_date_and_ignores_legacy_video_start(self):
        import json
        from core.camera_clock import sha256
        from core.service import configuration_key

        class DetectorStub:
            def __init__(self, *a, **kw):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y - 10, 60, y + 10), 1, np.array([1, 0]), 0)]

        with tempfile.TemporaryDirectory() as folder, patch('core.service.PersonDetector', DetectorStub):
            cfg = self._service_config(folder)
            clock_model = Path(folder) / 'clock.onnx'
            clock_model.write_bytes(b'not loaded: map is already built')
            clock_path = Path(folder) / 'clock.json'
            start = datetime(2026, 11, 1, 1, 39, 57, tzinfo=timezone.utc)
            payload = dict(format='camera_clock_map_v1', end_frame=6,
                           segments=[dict(frame=0, pts=0., offset=start.timestamp())],
                           source_sha256=sha256(cfg.VIDEO_SOURCE), model_sha256=sha256(clock_model),
                           timezone=cfg.TIMEZONE, roi=list(map(float, cfg.CLOCK_ROI.split(','))))
            clock_path.write_text(json.dumps(payload), encoding='utf-8')
            cfg = replace(cfg, TIME_SOURCE='camera', CLOCK_MAP_PATH=str(clock_path),
                          CLOCK_MODEL_PATH=str(clock_model), VIDEO_START='ignored-invalid-legacy-value')
            self.source_key = configuration_key(cfg)
            self.assertEqual(run(cfg)['in'], 1)
            with self.db.get_cursor() as cur:
                cur.execute('SELECT traffic_date::text, detected_at FROM raw_passenger_events WHERE bus_id=%s', (self.bus,))
                day, stamp = cur.fetchone()
            self.assertEqual(day, '2026-11-01')
            self.assertAlmostEqual((stamp - start).total_seconds(), .4, places=2)

    def test_resume_uses_media_cursor_when_decoder_frame_index_is_skewed(self):
        from datetime import timedelta
        from core.video_source import VideoFrame
        from core.service import configuration_key

        class DetectorStub:
            def __init__(self, *a, **kw):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                y = round(float(frame.mean()) / 10) * 10
                return [Detection(1, (40, y - 10, 60, y + 10), 1, np.array([1, 0]), 0)]

        class SkewedReader:
            def __init__(self, cfg, start, resume_frame=0, **kw):
                self.actual = resume_frame
                self.index = resume_frame + 2
                self.start = start
                self.eof = False
                self.fps = 10

            def read(self):
                if self.actual == 6:
                    self.eof = True
                    return None
                y = [20, 20, 50, 80, 80, 80][self.actual]
                pts = self.actual / 10
                result = VideoFrame(np.full((100, 100, 3), y, np.uint8),
                                    self.start + timedelta(seconds=pts), self.index,
                                    self.actual == 0, pts)
                self.actual += 1
                self.index += 1
                return result

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as folder, patch('core.service.PersonDetector', DetectorStub):
            cfg = self._service_config(folder)
            self.source_key = configuration_key(cfg)
            self.assertEqual(run(cfg, max_frames=3)['in'], 0)
            with patch('core.service.VideoSource', SkewedReader):
                self.assertEqual(run(cfg)['in'], 1)
            store = LocalStore(cfg.STATE_PATH)
            try:
                payload = store.load()['payload']
                self.assertEqual(payload['next_frame'], 6)
                self.assertAlmostEqual(payload['last_media_seconds'], .5)
            finally:
                store.close()
            with self.db.get_cursor() as cur:
                cur.execute('SELECT COUNT(*) FROM raw_passenger_events WHERE bus_id=%s AND counted', (self.bus,))
                self.assertEqual(cur.fetchone()[0], 1)

    @unittest.skipUnless(os.getenv('RUN_ARCHIVE_REGRESSION') == '1', 'Private MP4 and prepared camera map')
    def test_real_mp4_resume_near_an_edit_uses_saved_pts(self):
        from core.camera_clock import ClockMap
        from core.service import configuration_key
        from config.settings import ROOT

        class EmptyDetector:
            def __init__(self, *a, **kw):
                pass

            def reset(self):
                pass

            def detect(self, frame):
                return []

        with tempfile.TemporaryDirectory() as folder, patch('core.service.PersonDetector', EmptyDetector):
            cfg = replace(self._service_config(folder), VIDEO_SOURCE=str(ROOT / 'data/test.mp4'),
                          TIME_SOURCE='camera', CLOCK_MAP_PATH=str(ROOT / 'data/test.clock.json'))
            clock = ClockMap.load(cfg.path(cfg.CLOCK_MAP_PATH), cfg)
            point = next(row for row in clock.payload['observations'] if row['frame'] == 214875)
            stamp, _ = clock.at(point['frame'], point['pts'])
            engine = PassengerCounterEngine(cfg)
            engine.update(np.zeros((480, 640, 3), np.uint8), [], stamp)
            self.source_key = configuration_key(cfg)
            store = LocalStore(cfg.STATE_PATH)
            store.save(self.source_key, dict(bus_id=self.bus, camera_id=cfg.CAMERA_ID,
                       engine=engine.snapshot(), next_frame=214876, last_media_seconds=point['pts'], completed=False))
            store.close()
            self.assertEqual(run(cfg, max_frames=20)['frames'], 20)
            store = LocalStore(cfg.STATE_PATH)
            try:
                saved = store.load()['payload']
                self.assertEqual(saved['next_frame'], 214896)
                self.assertGreater(saved['last_media_seconds'], point['pts'])
            finally:
                store.close()
