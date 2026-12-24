"""Single-host dispatcher: durable queue + bounded isolated worker processes."""
from datetime import date
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Event
import time

from django.conf import settings
from django.db import DatabaseError
from django.utils import timezone

from tools import archive_protocol as protocol
from tools.archive_resources import ProcessLock, can_start, cpu_capacity, memory_available_mb, rss_mb, cpu_times, idle_cores, read
from . import jobs
from .models import VideoUpload
from .uploads import paths

log = logging.getLogger(__name__)


class Scheduler:
    def __init__(self):
        self.root = Path(os.environ.get('ARCHIVE_STATE_DIR', settings.STATE_DIR / 'archive-jobs')).resolve()
        self.max_workers = int(os.environ.get('ARCHIVE_MAX_WORKERS', '2'))
        self.threads = int(os.environ.get('ARCHIVE_THREADS_PER_WORKER', '1'))
        self.memory_mb = int(os.environ.get('ARCHIVE_MEMORY_PER_WORKER_MB', '1400'))
        self.max_attempts = int(os.environ.get('ARCHIVE_MAX_ATTEMPTS', '3'))
        self.cpu = min(cpu_capacity(), float(os.environ.get('ARCHIVE_CPU_BUDGET', '3')))
        from config.profiles import archive_vision_profile
        self.profile = archive_vision_profile()
        profiling = os.environ.get('ARCHIVE_PROFILE', '0')
        if profiling not in ('0', '1', 'test2'):
            raise ValueError('ARCHIVE_PROFILE must be 0 or 1')
        self.profiling = profiling == '1'
        self.backend = os.environ.get('ARCHIVE_DETECTOR_BACKEND', 'onnx')
        self.inference_backend = os.environ.get('ARCHIVE_INFERENCE_BACKEND', 'cpu')
        self.video_decode_backend = os.environ.get('ARCHIVE_VIDEO_DECODE_BACKEND', 'opencv')
        parallel_days = os.environ.get('ARCHIVE_PARALLEL_CAMERA_DAYS', '0')
        self.parallel_days = parallel_days == '1'
        self.clock_library = os.environ.get('ARCHIVE_CLOCK_LIBRARY', '')
        self.stall_timeout = int(os.environ.get('ARCHIVE_STALL_TIMEOUT_SEC', '300'))
        self.clock_timeout = int(os.environ.get('ARCHIVE_CLOCK_TIMEOUT_SEC', '7200'))
        if (min(self.max_workers, self.threads, self.memory_mb, self.max_attempts) < 1
                or min(self.stall_timeout, self.clock_timeout) < 30
                or not math.isfinite(self.cpu) or self.cpu < self.threads or self.backend not in ('onnx', 'openvino')):
            raise ValueError('Invalid archive CPU/memory/worker configuration')
        if parallel_days not in ('0', '1') or self.inference_backend not in ('cpu', 'cuda'):
            raise ValueError('Invalid archive parallelism or inference backend')
        if self.inference_backend == 'cuda' and self.backend != 'onnx':
            raise ValueError('CUDA archive inference requires ARCHIVE_DETECTOR_BACKEND=onnx')
        if self.video_decode_backend not in ('opencv', 'nvdec'):
            raise ValueError('ARCHIVE_VIDEO_DECODE_BACKEND must be opencv or nvdec')
        from core.yolo_batch import archive_yolo_batch, validate_archive_batch
        self.yolo_batch = archive_yolo_batch(os.environ.get('ARCHIVE_YOLO_BATCH', '1'))
        validate_archive_batch(self.yolo_batch, self.profile, self.backend, self.inference_backend,
                               self.video_decode_backend, os.environ.get('FRAME_STRIDE', '1'),
                               os.environ.get('YOLO_TENSORRT_FP16', '0'), os.environ.get('REID_TENSORRT_FP16', '0'))
        from core.archive_read_ahead import archive_read_ahead, archive_read_ahead_start
        self.read_ahead = archive_read_ahead(os.environ.get('ARCHIVE_READ_AHEAD', '0'),
                                            self.yolo_batch, self.video_decode_backend)
        self.read_ahead_start = archive_read_ahead_start(os.environ.get('ARCHIVE_READ_AHEAD_START', 'early'), self.read_ahead)
        self.active = {}
        self.stop = Event()
        self.last_cpu = cpu_times()
        self.started_at = time.time()
        self.next_sample = 0
        self.telemetry = os.environ.get('ARCHIVE_TELEMETRY', '0') == '1'

    def start(self, job):
        root = self.root / str(job.pk)
        attempt = root / str(job.token)
        token = str(job.token)
        spec = dict(root=str(root), attempt_dir=str(attempt), token=token, source=str(paths(job.upload)[1]),
                    bus=job.bus_id_snapshot, camera=job.camera_id_snapshot,
                    threads=self.threads, profile=self.profile, backend=self.backend, clock_library=self.clock_library,
                    inference_backend=self.inference_backend, video_decode_backend=self.video_decode_backend,
                    profiling=self.profiling, yolo_batch=self.yolo_batch, read_ahead=self.read_ahead,
                    read_ahead_start=self.read_ahead_start,
                    queue_wait_ns=max(0, round((time.time()-job.available_at.timestamp())*1e9)),
                    spawn_ns=time.perf_counter_ns())
        if job.phase == 'preparing_clock':
            spec['stage'] = 'clock'
        elif self.parallel_days:
            spec.update(stage='count', archive_sha256=job.archive_sha256,
                        archive_day=job.archive_day.isoformat() if job.archive_day else None)
        protocol.write(root / 'lease.json', dict(token=token, expires=time.monotonic()+60))
        protocol.write(attempt / 'spec.json', spec)
        protocol.write(attempt / 'attempt.json', dict(
            attempt=job.attempts, run=job.archive_runs, stage=spec.get('stage', 'clock_and_count'),
            started_at=time.time(), settings=dict(
                release=os.environ.get('ARCHIVE_RELEASE_COMMIT', ''),
                capacity=min(self.max_workers, math.floor(self.cpu / self.threads)),
                cpu_budget=self.cpu, cpu_max=read('/sys/fs/cgroup/cpu.max'),
                memory_max=read('/sys/fs/cgroup/memory.max'), threads=self.threads,
                profile=self.profile, profiling=self.profiling, yolo_batch=self.yolo_batch, read_ahead=self.read_ahead,
                read_ahead_start=self.read_ahead_start,
                inference=self.inference_backend, decoder=self.video_decode_backend,
                frame_stride=os.environ.get('FRAME_STRIDE', '1'),
                yolo_fp16=os.environ.get('YOLO_TENSORRT_FP16', '0'),
                reid_fp16=os.environ.get('REID_TENSORRT_FP16', '0'))))
        stream = (attempt / 'worker.log').open('ab')
        env = dict(os.environ, OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS=str(self.threads), PYTHONUNBUFFERED='1')
        try:
            process = subprocess.Popen([sys.executable, '-m', 'tools.archive_worker', '--spec', str(attempt / 'spec.json')],
                                       env=env, stdout=stream, stderr=subprocess.STDOUT, close_fds=True)
        finally:
            stream.close()
        self.active[job.pk] = dict(job=job, process=process, root=root, attempt=attempt,
                                  last_activity=time.monotonic(), seen_update=None, stall_since=None)
        log.info('Started archive job=%s attempt=%s pid=%s', job.pk, job.attempts, process.pid)

    def collect(self):
        for key, item in list(self.active.items()):
            job, process = item['job'], item['process']
            preparing = job.phase == 'preparing_clock'
            token = str(job.token)
            protocol.write(item['root'] / 'lease.json', dict(token=token, expires=time.monotonic()+60))
            progress = protocol.read(item['attempt'] / 'progress.json')
            fields = {}
            if progress.get('token') == token:
                if progress.get('updated') != item.get('seen_update'):
                    item['last_activity'] = time.monotonic()
                    item['seen_update'] = progress.get('updated')
                for name in ('processed_frame', 'total_frames', 'counted_in', 'counted_out'):
                    value = progress.get(name)
                    if type(value) is int and value >= 0:
                        fields[name] = value
                value = progress.get('processing_fps', 0)
                if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0:
                    fields['processing_fps'] = value
                if not preparing and progress.get('phase') in ('starting', 'clock', 'processing', 'syncing'):
                    fields['phase'] = progress['phase']
                if isinstance(progress.get('clock_note'), str):
                    fields['clock_note'] = progress['clock_note'][:300]
            jobs.update(job, heartbeat=timezone.now(), **fields)
            if process.poll() is None:
                timeout = self.clock_timeout if preparing or fields.get('phase') == 'clock' else self.stall_timeout
                if time.monotonic() - item.get('last_activity', time.monotonic()) > timeout:
                    if item.get('stall_since') is None:
                        item['stall_since'] = time.monotonic()
                        try:
                            process.terminate()
                        except ProcessLookupError:
                            pass
                    elif time.monotonic() - item['stall_since'] > 15:
                        process.kill()
                continue
            result = protocol.read(item['attempt'] / 'result.json')
            completed = 'clock_ready' if preparing else 'succeeded'
            if result.get('token') != token or result.get('outcome') not in (completed, 'review', 'failed', 'retry', 'interrupted'):
                result = dict(outcome='retry', error='Обработчик неожиданно завершился. Повторим с сохранённого состояния.')
            if item.get('stall_since') is not None:
                result = dict(outcome='retry', error='Обработчик долго не сообщал о прогрессе. Повторим с сохранённого состояния.')
            if result['outcome'] == 'clock_ready':
                try:
                    digest = result['archive_sha256']
                    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
                        raise ValueError('Invalid archive digest')
                    raw_day = result['archive_day']
                    day = None if raw_day is None else date.fromisoformat(raw_day)
                except (KeyError, TypeError, ValueError):
                    result = dict(outcome='retry', error='Не удалось подтвердить сведения о записи.')
                else:
                    jobs.finish_clock(job, digest=digest, day=day)
            if result['outcome'] != 'clock_ready':
                jobs.release(job, outcome=result['outcome'], error=result.get('error', ''), max_attempts=self.max_attempts)
            protocol.write(item['attempt'] / 'scheduler-result.json',
                           dict(outcome=result['outcome'], finished_at=time.time()))
            del self.active[key]
            log.info('Finished archive job=%s outcome=%s', key, result['outcome'])

    def tick(self):
        self.collect()
        jobs.recover_interrupted(active_ids=list(self.active))
        # Also pick up files uploaded before this feature was installed.
        for upload in VideoUpload.objects.select_related('bus').filter(status='ready', job__isnull=True)[:100]:
            jobs.enqueue(upload)
        available = memory_available_mb()
        current_cpu = cpu_times()
        free_cpu = idle_cores(self.last_cpu, current_cpu,
                             len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1)
        self.last_cpu = current_cpu
        while can_start([rss_mb(item['process'].pid) for item in self.active.values()],
                        max_workers=self.max_workers, threads=self.threads, memory_mb=self.memory_mb,
                        available_mb=available, cpu=self.cpu):
            if current_cpu and (free_cpu is None or free_cpu < self.threads * .75):
                break
            job = jobs.claim(parallel_days=True) if self.parallel_days else jobs.claim()
            if job is None:
                break
            try:
                self.start(job)
            except OSError:
                log.exception('Cannot spawn archive worker')
                jobs.release(job, outcome='retry', error='Не удалось запустить обработчик.', max_attempts=self.max_attempts)
                break
            available = memory_available_mb()
            if free_cpu is not None:
                free_cpu -= self.threads
        protocol.write(settings.STATE_DIR / 'dispatcher.json', dict(updated=time.time(), active=len(self.active),
            capacity=min(self.max_workers, math.floor(self.cpu/self.threads)), available_memory_mb=round(available),
            profiling=self.profiling, yolo_batch=self.yolo_batch, read_ahead=self.read_ahead,
            read_ahead_start=self.read_ahead_start))
        if self.telemetry and self.active and time.monotonic() >= self.next_sample:
            self.next_sample = time.monotonic() + 30
            self.sample()

    def sample(self):
        taken = time.time()
        try:
            counters = {key: int(value) for key, value in (line.split() for line in
                        read('/sys/fs/cgroup/cpu.stat').splitlines())}
        except ValueError:
            counters = {}
        gpu = []
        if self.inference_backend == 'cuda':
            try:
                output = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits'], text=True, timeout=2, stderr=subprocess.DEVNULL)
                for line in output.splitlines():
                    utilization, memory = (value.strip() for value in line.split(','))
                    gpu.append(dict(utilization_pct=int(utilization), memory_mib=int(memory)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        if self.profiling and gpu:
            for item in gpu:
                item['decoder_pct'] = None
            try:
                output = subprocess.check_output(['nvidia-smi', 'dmon', '-s', 'u', '-c', '1'],
                    text=True, timeout=2, stderr=subprocess.DEVNULL)
                lines = [line.split() for line in output.splitlines()]
                column = next(row[1:].index('dec') for row in lines if row[:2] == ['#', 'gpu'] and 'dec' in row)
                for item, row in zip(gpu, (row for row in lines if row and row[0].isdigit())):
                    item['decoder_pct'] = int(row[column]) if row[column].isdigit() else None
            except (OSError, ValueError, subprocess.SubprocessError, StopIteration, IndexError):
                pass
        for item in self.active.values():
            progress = protocol.read(item['attempt'] / 'progress.json')
            job = item['job']
            row = dict(sample_at=taken, scheduler_started_at=self.started_at, active=len(self.active), gpu=gpu,
                       cpu_stat=counters, job=job.pk, camera=job.camera_id_snapshot,
                       phase=job.phase if job.phase == 'preparing_clock' else progress.get('phase', job.phase),
                       **{key: progress.get(key) for key in ('processed_frame', 'total_frames', 'processing_fps')})
            with (item['attempt'] / 'telemetry.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')

    def shutdown(self):
        for item in self.active.values():
            if item['process'].poll() is None:
                try:
                    item['process'].terminate()
                except ProcessLookupError:
                    pass
        deadline = time.monotonic()+45
        while self.active and time.monotonic() < deadline:
            try:
                self.collect()
            except (DatabaseError, OSError):
                pass
            time.sleep(.2)
        for item in self.active.values():
            process = item['process']
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            try:
                jobs.release(item['job'], outcome='interrupted', error='Служба остановлена. Продолжим с контрольной точки.')
            except DatabaseError:
                pass  # Next controller recovers this running row after taking the lifetime lock.

    def run(self, once=False):
        lock = ProcessLock(settings.STATE_DIR / 'archive-dispatcher.lock')
        handlers = {}
        try:
            jobs.recover_interrupted()
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, lambda *_: self.stop.set())
            log.info('Archive scheduler: CPU budget %.2f, max %s workers, %s threads and %s MB per worker',
                     self.cpu, self.max_workers, self.threads, self.memory_mb)
            while not self.stop.is_set():
                try:
                    self.tick()
                except (DatabaseError, OSError):
                    log.exception('Archive scheduler temporarily unavailable')
                if once:
                    break
                self.stop.wait(5)
        finally:
            self.shutdown()
            protocol.write(settings.STATE_DIR / 'dispatcher.json', dict(updated=0, active=0, capacity=0))
            lock.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def dispatcher_status():
    result = protocol.read(settings.STATE_DIR / 'dispatcher.json')
    result['online'] = 0 <= time.time() - result.get('updated', 0) < 30
    return result
