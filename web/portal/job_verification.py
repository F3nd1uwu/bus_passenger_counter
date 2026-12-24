"""Queue and admission tests, without inference or production databases."""
from datetime import date, timedelta
from io import BytesIO, StringIO
import json
import tempfile
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase, override_settings
from django.core.management import call_command
from django.core.management.base import CommandError
from django.utils import timezone

from tools import archive_protocol as protocol
from tools.archive_resources import ProcessLock, can_start, idle_cores
from .models import User, Bus, VideoUpload, ProcessingJob
from . import jobs


@override_settings(STORAGES={'staticfiles': {'BACKEND': 'django.contrib.staticfiles.storage.StaticFilesStorage'}})
class QueueTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user('employee')
        self.other = User.objects.create_user('other')
        self.admin = User.objects.create_user('admin', role='admin')
        self.bus = Bus.objects.create(bus_id='BUS_A', name='Автобус А')
        self.bus.users.add(self.user)
        self.client.force_login(self.user)

    def upload(self, camera='FRONT'):
        return VideoUpload.objects.create(owner=self.user, bus=self.bus, camera_id=camera,
                   original_name='sample.mp4', size=8, received=8, fingerprint='a'*64, status='ready')

    def test_enqueue_is_idempotent_and_rejects_partial(self):
        upload = self.upload()
        self.assertEqual(jobs.enqueue(upload).pk, jobs.enqueue(upload).pk)
        upload.status = 'uploading'
        with self.assertRaises(ValueError):
            jobs.enqueue(upload)

    def test_three_job_archive_reconciles_checkpoints_events_and_exact_portal_csv(self):
        from .archive_export import write_batch

        selected = [jobs.enqueue(self.upload(f'CAM{i}')) for i in range(3)]
        started = timezone.now() + timedelta(seconds=2)
        finished = started + timedelta(seconds=10)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for job in selected:
                job.status, job.processed_frame, job.total_frames, job.counted_in = 'succeeded', 12, 12, 1
                job.archive_runs = 1
                job.started_at, job.finished_at, job.archive_sha256 = started, finished, 'b' * 64
                job.save()
                path = root / str(job.pk) / 'private-lease-token'
                protocol.write(path / 'attempt.json', dict(run=1))
                protocol.write(path / 'result.json', dict(outcome='succeeded', token='private-lease-token'))
                protocol.write(path / 'timings.json', dict(delivered_at=finished.timestamp()))
                protocol.write(path / 'engines.json', dict(generation={'key': 'warm'}, verified_after_load=True,
                                                          verified_after_count=True))
                for model in ('yolo', 'reid'):
                    protocol.write(path / f'{model}-audit.json', dict(provider='TensorrtExecutionProvider',
                                                                       verified_compute_nodes=1))
                (path / 'telemetry.jsonl').write_text(json.dumps(dict(
                    scheduler_started_at=1, sample_at=2, cpu_stat={}, gpu=[], job=job.pk)) + '\n')
            by_key = {str(job.pk): job for job in selected}

            def postgres_rows(db, key):
                job = by_key[key]
                checkpoint = dict(revision=1, completed=True, bus=job.bus_id_snapshot, camera=job.camera_id_snapshot,
                                  next_frame=12, processed_source_frames=12, record_totals={'in': 1, 'out': 0, 'complete': True})
                return checkpoint, [('event', job.bus_id_snapshot, job.camera_id_snapshot, 'day', 'time', 'IN', True, '', 1)]

            def make_archive(drop_events=False, require_profile=False):
                stream = BytesIO()
                with patch('web.portal.archive_export.local_checkpoint', side_effect=lambda path:
                           dict(source_key=path.parent.name, revision=1, outbox=0)), \
                        patch('web.portal.archive_export.postgres_rows', side_effect=lambda db, key:
                              (postgres_rows(db, key)[0], []) if drop_events else postgres_rows(db, key)):
                    complete = write_batch(stream, selected, root, None, 'c' * 40, require_profile=require_profile)
                stream.seek(0)
                return complete, tarfile.open(fileobj=stream, mode='r:gz')

            complete, archive = make_archive()
            with archive:
                self.assertTrue(complete)
                self.assertNotIn('profile.json', archive.getnames())
                self.assertEqual(len(archive.extractfile('events.csv').read().splitlines()), 4)
                self.assertNotIn(b'private-lease-token', archive.extractfile('jobs.json').read())
                for job in selected:
                    response = self.client.get(f'/videos/{job.upload_id}/result.csv')
                    self.assertEqual(archive.extractfile(f'portal/{job.pk}.csv').read(), response.content)
            complete, archive = make_archive(drop_events=True)
            with archive:
                self.assertFalse(complete)
                issues = json.load(archive.extractfile('jobs.json'))[0]['issues']
                self.assertIn('PostgreSQL events by source_key differ from the portal result CSV', issues)
            complete, archive = make_archive(require_profile=True)
            with archive:
                self.assertFalse(complete)
                self.assertIn('profile_windows.jsonl', archive.getnames())
                summary = json.load(archive.extractfile('summary.json'))
                self.assertFalse(summary['profile_complete'])
                self.assertTrue(any('profiling not enabled' in issue for issue in summary['issues']))
            from core.archive_profile import ArchiveProfile
            for job in selected:
                path = root / str(job.pk) / 'private-lease-token'
                protocol.write(path / 'attempt.json', dict(run=1, settings=dict(profiling=True)))
                profile = ArchiveProfile(path / 'profile-windows.jsonl')
                profile.details['resume_count'] = 0
                profile.switch('count')
                for frame in range(12):
                    profile.frame(frame, frame, profile.started, 0, {})
                protocol.write(path / 'profile.json', profile.finish())
            complete, archive = make_archive(require_profile=True)
            with archive:
                self.assertTrue(complete)
                self.assertTrue(json.load(archive.extractfile('summary.json'))['profile_complete'])
                self.assertEqual(len(json.load(archive.extractfile('profile.json'))['jobs']), 3)
                data = archive.extractfile('profile_windows.jsonl').read()
                self.assertEqual(sum(json.loads(line)['frames'] for line in data.splitlines()), 36)
                self.assertNotIn(b'private-lease-token', data)
            for job in selected:
                path = root / str(job.pk) / 'private-lease-token'
                protocol.write(path / 'attempt.json', dict(run=1, stage='count',
                               settings=dict(profiling=True, yolo_batch=4, read_ahead=True, read_ahead_start='inference')))
                (path / 'profile-windows.jsonl').unlink()
                profile = ArchiveProfile(path / 'profile-windows.jsonl')
                profile.details['resume_count'] = 0
                profile.switch('count')
                for start in range(0, 12, 4):
                    profile.yolo_batch(4, 'full', False, 120, {})
                    profile.counts.update(reader_grants=1, reader_granted_frames=4,
                                          yolo_session_runs=1, yolo_session_frames=4)
                    for frame in range(start, start+4):
                        profile.frame(frame, frame, profile.started, 0, {'yolo': (0, 30)})
                profile.read_ahead = SimpleNamespace(take_stats=lambda: (
                    {'reader_read': (12, 120), 'reader_wait_data': (1, 10)},
                    {'read': 12, 'transferred': 12, 'max_depth': 4}))
                protocol.write(path / 'profile.json', profile.finish())
            complete, archive = make_archive(require_profile=True)
            with archive:
                self.assertFalse(complete)
                self.assertTrue(any('Missing batch 4 probe' in issue for issue in
                                    json.load(archive.extractfile('summary.json'))['issues']))
            from tools.archive_yolo_probe import METRICS
            ready = max(job.upload.updated_at.timestamp() for job in selected)
            protocol.write(root / 'yolo-batch-probe.json', dict(job=selected[1].pk, jobs=[job.pk for job in selected],
                release='c'*40, generation='warm', started_at=ready, finished_at=ready+.1, duration_ns=100_000_000,
                first_frame=100, last_frame=107, frames=8, timed_frames=4, predict_1_ns=8, predict_4_ns=4,
                requested_start=100, scout_frames=1, detections=dict.fromkeys(METRICS, 0),
                verified_input_shapes=[[1, 3, 480, 640], [4, 3, 480, 640]], private='never-export'))
            complete, archive = make_archive(require_profile=True)
            with archive:
                self.assertTrue(complete)
                summary = json.load(archive.extractfile('summary.json'))
                self.assertTrue(summary['profile_complete'])
                self.assertTrue(summary['read_ahead'])
                self.assertEqual(summary['read_ahead_start'], 'inference')
                self.assertEqual(summary['yolo_probe_seconds'], .1)
                probe = json.load(archive.extractfile('yolo_batch_probe.json'))
                self.assertIn('No people', probe['limitation'])
                self.assertNotIn('private', probe)
                profiles = json.load(archive.extractfile('profile.json'))['jobs']
                self.assertEqual([job['yolo_summary']['count']['runs'] for job in profiles], [3, 3, 3])
                self.assertEqual([job['read_ahead']['applied'] for job in profiles], [12, 12, 12])
            windows_path = path / 'profile-windows.jsonl'
            rows = [json.loads(line) for line in windows_path.read_text().splitlines()]
            with_grants = next(row for row in rows if row['counts'].get('reader_grants'))
            with_grants['counts']['reader_grants'] -= 1
            windows_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            total = protocol.read(path / 'profile.json')
            total['counts']['reader_grants'] -= 1
            protocol.write(path / 'profile.json', total)
            complete, archive = make_archive(require_profile=True)
            with archive:
                self.assertFalse(complete)
                summary = json.load(archive.extractfile('summary.json'))
                self.assertFalse(summary['profile_complete'])
                self.assertTrue(any('read-ahead grants do not match YOLO packets' in issue for issue in summary['issues']))

    def test_scheduler_records_cpu_and_gpu_with_current_job_progress(self):
        from .scheduler import Scheduler

        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            job = jobs.enqueue(self.upload())
            scheduler = Scheduler()
            scheduler.inference_backend = 'cuda'
            scheduler.active[job.pk] = dict(job=job, attempt=path)
            protocol.write(path / 'progress.json', dict(phase='processing', processed_frame=100, total_frames=300))
            with patch('web.portal.scheduler.read', return_value='usage_usec 100\nnr_throttled 3'), \
                    patch('web.portal.scheduler.subprocess.check_output', return_value='75, 1200\n'):
                scheduler.sample()
            row = json.loads((path / 'telemetry.jsonl').read_text())
            self.assertEqual((row['job'], row['active'], row['phase'], row['processed_frame']),
                             (job.pk, 1, 'processing', 100))
            self.assertEqual(row['gpu'], [dict(utilization_pct=75, memory_mib=1200)])
            self.assertEqual(row['cpu_stat']['nr_throttled'], 3)

    def test_claim_is_fifo_and_same_camera_cannot_run_twice(self):
        first = jobs.enqueue(self.upload())
        second = jobs.enqueue(self.upload())
        third = jobs.enqueue(self.upload('BACK'))
        self.assertEqual(jobs.claim().pk, first.pk)
        self.assertEqual(jobs.claim().pk, third.pk)
        self.assertIsNone(jobs.claim())
        jobs.release(ProcessingJob.objects.get(pk=first.pk), outcome='succeeded')
        self.assertEqual(jobs.claim().pk, second.pk)

    def test_claim_preserves_bus_camera_snapshot(self):
        job = jobs.enqueue(self.upload())
        self.bus.bus_id = 'NEW_BUS'
        self.bus.save()
        self.assertEqual(jobs.claim().bus_id_snapshot, 'BUS_A')

    def test_parallel_count_requires_distinct_confirmed_days(self):
        active = jobs.enqueue(self.upload())
        same_day = jobs.enqueue(self.upload())
        other_day = jobs.enqueue(self.upload())
        uncertain = jobs.enqueue(self.upload())
        for job, day, digit in (
                (active, date(2026, 11, 1), 'a'), (same_day, date(2026, 11, 1), 'b'),
                (other_day, date(2026, 11, 2), 'c'), (uncertain, None, 'd')):
            ProcessingJob.objects.filter(pk=job.pk).update(archive_day=day, archive_sha256=digit * 64)
        first = jobs.claim(parallel_days=True)
        second = jobs.claim(parallel_days=True)
        self.assertEqual((first.pk, second.pk), (active.pk, other_day.pk))
        self.assertIsNone(jobs.claim(parallel_days=True))
        jobs.release(first, outcome='succeeded')
        self.assertEqual(jobs.claim(parallel_days=True).pk, same_day.pk)

    def test_preparation_is_parallel_and_duplicate_is_not_counted(self):
        first = jobs.enqueue(self.upload())
        second = jobs.enqueue(self.upload())
        first = jobs.claim(parallel_days=True)
        second = jobs.claim(parallel_days=True)
        self.assertEqual((first.phase, second.phase), ('preparing_clock', 'preparing_clock'))
        self.assertNotEqual(first.pk, second.pk)
        jobs.finish_clock(first, digest='a' * 64, day=date(2026, 11, 1))
        jobs.finish_clock(second, digest='a' * 64, day=date(2026, 11, 1))
        second.refresh_from_db()
        self.assertEqual(second.status, 'review')
        counted = jobs.claim(parallel_days=True)
        self.assertEqual((counted.pk, counted.attempts, counted.phase), (first.pk, 1, 'starting'))

    def test_preparation_result_from_old_worker_is_ignored(self):
        job = jobs.enqueue(self.upload())
        old = jobs.claim(parallel_days=True)
        jobs.recover_interrupted()
        current = jobs.claim(parallel_days=True)
        jobs.finish_clock(old, digest='a' * 64, day=None)
        job.refresh_from_db()
        self.assertEqual(job.token, current.token)
        self.assertEqual(job.archive_sha256, '')

    def test_batch_measurement_flags_an_extra_worker_start(self):
        records = [self.upload() for _ in range(14)]
        for record in records:
            jobs.enqueue(record)
        ready = timezone.now() - timedelta(hours=3)
        VideoUpload.objects.filter(pk__in=[record.pk for record in records]).update(
            duration_seconds=18000, updated_at=ready)
        ProcessingJob.objects.update(status='succeeded', started_at=ready, finished_at=timezone.now(),
                                     archive_sha256='a' * 64, archive_runs=2)
        uploads = [str(record.pk) for record in records]
        output = StringIO()
        call_command('measure_archive_batch', *uploads, stdout=output)
        self.assertTrue(json.loads(output.getvalue())['within_limit'])
        ProcessingJob.objects.filter(upload=records[0]).update(archive_runs=3)
        with self.assertRaises(CommandError):
            call_command('measure_archive_batch', *uploads, stdout=StringIO())

    def test_stale_attempt_cannot_update_or_complete_new_attempt(self):
        jobs.enqueue(self.upload())
        old = jobs.claim()
        jobs.recover_interrupted()
        new = jobs.claim()
        self.assertNotEqual(old.token, new.token)
        self.assertEqual(jobs.update(old, counted_in=999), 0)
        self.assertEqual(jobs.release(old, outcome='succeeded'), 0)
        new.refresh_from_db()
        self.assertEqual(new.status, 'running')

    def test_retry_delay_limit_and_shutdown_recovery(self):
        jobs.enqueue(self.upload())
        job = jobs.claim()
        jobs.release(job, outcome='retry', max_attempts=3)
        self.assertIsNone(jobs.claim())
        ProcessingJob.objects.filter(pk=job.pk).update(available_at=timezone.now()-timedelta(seconds=1), attempts=2)
        job = jobs.claim()
        jobs.release(job, outcome='retry', max_attempts=3)
        job.refresh_from_db()
        self.assertEqual(job.status, 'failed')
        ProcessingJob.objects.filter(pk=job.pk).update(status='queued', available_at=timezone.now())
        job = jobs.claim()
        jobs.release(job, outcome='interrupted', max_attempts=3)
        job.refresh_from_db()
        self.assertEqual(job.status, 'retry')

    def test_review_never_restarts_automatically(self):
        jobs.enqueue(self.upload())
        job = jobs.claim()
        jobs.release(job, outcome='review', error='Проверьте время')
        self.assertIsNone(jobs.claim())

    def test_normal_restarts_do_not_exhaust_failure_budget(self):
        job = jobs.enqueue(self.upload())
        for _ in range(5):
            ProcessingJob.objects.filter(pk=job.pk).update(available_at=timezone.now())
            job = jobs.claim()
            jobs.release(job, outcome='interrupted', max_attempts=3)
        job.refresh_from_db()
        self.assertEqual(job.status, 'retry')
        self.assertEqual(job.attempts, 0)

    def test_stale_unspawned_claim_is_recovered_without_touching_active_worker(self):
        first = jobs.enqueue(self.upload('FRONT'))
        second = jobs.enqueue(self.upload('BACK'))
        jobs.claim()
        jobs.claim()
        ProcessingJob.objects.update(heartbeat=timezone.now()-timedelta(seconds=120))
        jobs.recover_interrupted(active_ids=[second.pk])
        first.refresh_from_db()
        second.refresh_from_db()
        self.assertEqual(first.status, 'retry')
        self.assertEqual(second.status, 'running')

    def test_status_endpoint_is_scoped_and_revocation_applies(self):
        upload = self.upload()
        jobs.enqueue(upload)
        url = f'/videos/status/?ids={upload.pk}'
        self.assertEqual(len(self.client.get(url).json()['jobs']), 1)
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(url).json()['jobs'], [])
        self.client.force_login(self.user)
        self.bus.users.clear()
        self.assertEqual(self.client.get(url).json()['jobs'], [])
        self.assertEqual(self.client.get('/videos/status/?ids=not-a-uuid').status_code, 400)

    def test_clock_estimation_note_is_visible_on_owned_record_and_status(self):
        upload = self.upload()
        job = jobs.enqueue(upload)
        job.clock_note = 'Время восстановлено по видео; на склейках возможна погрешность.'
        job.save()
        status = self.client.get(f'/videos/status/?ids={upload.pk}').json()['jobs'][0]
        self.assertEqual(status['clock_note'], job.clock_note)
        self.assertContains(self.client.get(f'/videos/{upload.pk}/'), job.clock_note)
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(f'/videos/status/?ids={upload.pk}').json()['jobs'], [])

    def test_only_admin_can_retry_and_running_completed_jobs_are_protected(self):
        upload = self.upload()
        job = jobs.enqueue(upload)
        url = f'/videos/{upload.pk}/retry/'
        self.assertEqual(self.client.post(url).status_code, 403)
        self.client.force_login(self.admin)
        self.assertEqual(self.client.post(url).status_code, 409)
        job.status = 'review'
        job.save()
        self.assertEqual(self.client.post(url).status_code, 302)
        job.refresh_from_db()
        self.assertEqual(job.status, 'queued')
        job.status = 'succeeded'
        job.save()
        self.assertEqual(self.client.post(url).status_code, 409)

    def test_ui_does_not_display_full_completion_before_database_commit(self):
        job = jobs.enqueue(self.upload())
        job.status, job.processed_frame, job.total_frames = 'running', 100, 100
        self.assertEqual(job.progress_percent, 99)
        job.status = 'succeeded'
        self.assertEqual(job.progress_percent, 100)

    def test_record_detail_csv_and_revocation(self):
        upload = self.upload()
        upload.original_name = '=formula.mp4'
        upload.save()
        job = jobs.enqueue(upload)
        detail, download = f'/videos/{upload.pk}/', f'/videos/{upload.pk}/result.csv'
        self.assertEqual(self.client.get(detail).status_code, 200)
        self.assertEqual(self.client.get(download).status_code, 409)
        job.status, job.counted_in, job.finished_at = 'succeeded', 7, timezone.now()
        job.save()
        result = self.client.get(download)
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.content.startswith(b'\xef\xbb\xbf'))
        self.assertIn("'=formula.mp4", result.content.decode('utf-8-sig'))
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.assertEqual(self.client.get(download).status_code, 404)
        self.client.force_login(self.user)
        self.bus.users.clear()
        self.assertEqual(self.client.get(download).status_code, 404)

    def test_cpu_ram_admission_reserves_starting_processes(self):
        limits = dict(max_workers=2, threads=1, memory_mb=1400, available_mb=4000, cpu=3)
        self.assertTrue(can_start([], **limits))
        self.assertTrue(can_start([100], **limits))
        self.assertFalse(can_start([100, 100], **limits))
        self.assertFalse(can_start([100], **{**limits, 'available_mb': 2000}))
        self.assertFalse(can_start([], **{**limits, 'cpu': .5}))
        self.assertFalse(can_start([], **{**limits, 'available_mb': 1000}))
        self.assertEqual(idle_cores((100, 20), (200, 45), 4), 1)
        self.assertIsNone(idle_cores((100, 20), (100, 20), 4))

    def test_process_lock_and_lease_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'worker.lock'
            lock = ProcessLock(path)
            try:
                with self.assertRaises(RuntimeError):
                    ProcessLock(path)
            finally:
                lock.close()
            other = ProcessLock(path)
            other.close()
            lease = Path(folder)/'lease.json'
            protocol.write(lease, dict(token='new', expires=1e20))
            self.assertFalse(protocol.lease_valid(lease, 'old'))
            self.assertTrue(protocol.lease_valid(lease, 'new'))
            protocol.write(lease, dict(token='new', expires=0))
            self.assertFalse(protocol.lease_valid(lease, 'new'))

    def test_collection_ignores_result_from_another_attempt(self):
        from .scheduler import Scheduler
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'ARCHIVE_STATE_DIR':folder}), patch('web.portal.scheduler.cpu_capacity', return_value=4):
            scheduler = Scheduler()
            jobs.enqueue(self.upload())
            job = jobs.claim()
            root = Path(folder)/str(job.pk)
            attempt = root/str(job.token)
            protocol.write(attempt/'result.json', dict(token=str(uuid4()), outcome='succeeded'))
            scheduler.active[job.pk] = dict(job=job, process=Mock(poll=lambda:0), root=root, attempt=attempt)
            scheduler.collect()
            job.refresh_from_db()
            self.assertEqual(job.status, 'retry')

    def test_collection_queues_count_after_clock_result(self):
        from .scheduler import Scheduler
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                'os.environ', {'ARCHIVE_STATE_DIR': folder, 'ARCHIVE_PARALLEL_CAMERA_DAYS': '1'}), patch(
                'web.portal.scheduler.cpu_capacity', return_value=4):
            scheduler = Scheduler()
            jobs.enqueue(self.upload())
            prep = jobs.claim(parallel_days=True)
            root = Path(folder) / str(prep.pk)
            attempt = root / str(prep.token)
            protocol.write(attempt / 'result.json', dict(token=str(prep.token), outcome='clock_ready',
                           archive_sha256='b' * 64, archive_day='2026-11-02'))
            scheduler.active[prep.pk] = dict(job=prep, process=Mock(poll=lambda: 0), root=root, attempt=attempt)
            scheduler.collect()
            job = jobs.claim(parallel_days=True)
            self.assertEqual((job.pk, job.phase, job.archive_runs), (prep.pk, 'starting', 2))
            self.assertEqual(job.archive_day, date(2026, 11, 2))

    def test_stalled_worker_is_stopped_then_killed_and_retried(self):
        import time
        from .scheduler import Scheduler
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'ARCHIVE_STATE_DIR':folder}), patch('web.portal.scheduler.cpu_capacity', return_value=4):
            scheduler = Scheduler()
            jobs.enqueue(self.upload())
            job = jobs.claim()
            root, attempt = Path(folder)/'job', Path(folder)/'job'/'attempt'
            protocol.write(attempt/'progress.json', dict(token=str(job.token), updated=1, phase='processing'))
            process = Mock()
            process.poll.return_value = None
            item = dict(job=job, process=process, root=root, attempt=attempt,
                        last_activity=time.monotonic()-301, seen_update=1, stall_since=None)
            scheduler.active[job.pk] = item
            scheduler.collect()
            process.terminate.assert_called_once()
            item['stall_since'] = time.monotonic()-20
            scheduler.collect()
            process.kill.assert_called_once()
            process.poll.return_value = 0
            scheduler.collect()
            job.refresh_from_db()
            self.assertEqual(job.status, 'retry')
            self.assertIn('прогрессе', job.error)
