"""One archive attempt. Invoked only by the local scheduler, never from HTTP."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import logging
import os
from pathlib import Path
import shutil
import signal
from threading import Event, Thread
import time
from zoneinfo import ZoneInfo

from core.archive_profile import ArchiveProfile, direct
from core.archive_read_ahead import archive_read_ahead, archive_read_ahead_start
from core.yolo_batch import archive_yolo_batch, validate_archive_batch
from tools import archive_protocol as protocol
from tools.archive_engines import EngineCacheError, copy_for_attempt, verify_attempt
from tools.archive_resources import ProcessLock


class ReviewRequired(Exception):
    pass


def freeze_recipe(cfg, path, *, yolo_batch=1):
    values = {k: v for k, v in asdict(cfg).items() if not k.startswith('DB_')
              and k not in ('CPU_THREADS', 'DETECTOR_CPU_THREADS', 'STATE_PATH', 'SYNC_INTERVAL_SEC', 'CHECKPOINT_INTERVAL_SEC')}
    if values.get('ONNX_INFERENCE_BACKEND') == 'cpu':
        values.pop('ONNX_INFERENCE_BACKEND')
    if not values.get('YOLO_TENSORRT_FP16'):
        values.pop('YOLO_TENSORRT_FP16', None)
    if not values.get('REID_TENSORRT_FP16'):
        values.pop('REID_TENSORRT_FP16', None)
    if cfg.VIDEO_DECODE_BACKEND == 'opencv':
        values.pop('VIDEO_DECODE_BACKEND', None)
    if yolo_batch == 4:
        values['ARCHIVE_YOLO_BATCH'] = yolo_batch
    assets = ['MODEL_PATH', 'REID_MODEL_PATH', 'TRACKER_PATH', 'CLOCK_MODEL_PATH']
    if cfg.STAFF_MODE == 'model':
        assets.append('VEST_MODEL_PATH')
    if cfg.CHILD_MODE == 'model':
        assets.append('CHILD_MODEL_PATH')
    values['asset_sha256'] = {k: hashlib.sha256(cfg.path(getattr(cfg, k)).read_bytes()).hexdigest() for k in assets}
    if path.exists():
        if protocol.read(path) != values:
            raise ReviewRequired('Настройки или модели изменились. Продолжение требует проверки администратора.')
    else:
        protocol.write(path, values)


def prepare_clock(cfg, output, library, *, profile=None):
    from core.camera_clock import ClockMap, sha256
    from tools.build_clock_map import build
    measure = profile.call if profile else direct
    extra = {'profile': profile} if profile else {}

    def build_current():
        try:
            if profile:
                profile.details['clock_source'] = 'built'
            measure('clock_build', build, cfg, output, allow_media_fallback=True, **extra)
        except (ValueError, RuntimeError) as error:
            logging.exception('Camera clock preparation rejected: %s', error)
            raise ReviewRequired('Не удалось подтвердить начальное время записи. Нужна проверка часов камеры.') from error

    def restore_library(digest):
        candidates = list(Path(library).glob('*.clock.json')) if library else []
        for candidate in candidates:
            metadata = protocol.read(candidate)
            if (metadata.get('source_sha256') != digest
                    or metadata.get('decode_backend', 'opencv') != cfg.VIDEO_DECODE_BACKEND):
                continue
            try:
                clock = ClockMap.load(candidate, cfg)
                protocol.write(output, clock.payload)
                return True
            except ValueError:
                continue
        return False

    if output.exists():
        if profile:
            profile.details['clock_source'] = 'existing_job'
    else:
        digest = measure('source_sha256', sha256, cfg.path(cfg.VIDEO_SOURCE))
        if measure('clock_library', restore_library, digest):
            if profile:
                profile.details['clock_source'] = 'library'
        else:
            build_current()
    try:
        clock = measure('clock_validate', ClockMap.load, output, cfg, **extra)
        if clock.payload.get('decode_backend', 'opencv') != cfg.VIDEO_DECODE_BACKEND:
            raise ReviewRequired('Карта времени создана другим декодером. Требуется исходная конфигурация.')
        return clock
    except ValueError as error:
        # Upgrade only unstarted jobs rejected by an older strict builder.
        # Preserve the old map, OCR cache and every existing counter checkpoint.
        metadata = protocol.read(output)
        if ('unreviewed' in str(error) and not cfg.path(cfg.STATE_PATH).exists()
                and metadata.get('builder_sha256') != sha256(Path(__file__).with_name('build_clock_map.py'))):
            backup = output.with_name(f'{output.stem}.before-media-fallback-{time.time_ns()}.json')
            output.rename(backup)
            logging.info('Rebuilding unstarted job clock with media fallback; previous map saved as %s', backup.name)
            build_current()
            try:
                return measure('clock_validate', ClockMap.load, output, cfg, **extra)
            except ValueError as rebuilt_error:
                logging.exception('Rebuilt camera clock map rejected: %s', rebuilt_error)
                raise ReviewRequired('Новая карта времени требует проверки.') from rebuilt_error
        logging.exception('Camera clock map rejected: %s', error)
        raise ReviewRequired('Карта экранного времени требует проверки. Подсчёт не начат.') from error


def deliver_completed(cfg):
    from database.local_store import LocalStore
    from database.db_client import DatabaseClient
    from core.service import synchronize
    store = LocalStore(cfg.path(cfg.STATE_PATH))
    db = DatabaseClient(cfg.DB_HOST, cfg.DB_PORT, cfg.DB_NAME, cfg.DB_USER, cfg.DB_PASS, cfg.DB_SSLMODE)
    try:
        checkpoint = store.load()
        if not checkpoint or not checkpoint['payload'].get('completed'):
            return False
        synchronize(store, db)  # Success means final checkpoint and events committed remotely.
        return True
    finally:
        store.close()
        db.close()


def confirmed_day(clock, timezone):
    if clock.payload.get('excluded_tail_frames', 0):
        return None
    last_frame = clock.end_frame - 1
    boundary_frames = (0, last_frame)
    observations = {row['frame']: row for row in clock.payload.get('observations', [])
                    if row['frame'] in boundary_frames}
    zone = ZoneInfo(timezone)
    dates = set()
    for frame in boundary_frames:
        row = observations.get(frame)
        if row is None or row.get('timestamp') is None:
            return None
        if row.get('chronology_review_required') or row.get('rejected_unconfirmed_jump'):
            return None
        mapped, _ = clock.at(frame, row['pts'])
        verified = datetime.fromtimestamp(row['timestamp'], zone)
        if abs(mapped.timestamp() - verified.timestamp()) > 1.5:
            return None
        dates.update((mapped.astimezone(zone).date(), verified.date()))
    return next(iter(dates)).isoformat() if len(dates) == 1 else None


def execute(spec):
    root = Path(spec['root'])
    attempt = Path(spec['attempt_dir'])
    token = spec['token']
    stage = spec.get('stage')
    yolo_batch = archive_yolo_batch(spec.get('yolo_batch', 1))
    read_ahead = archive_read_ahead(spec.get('read_ahead', False), yolo_batch,
                                   spec.get('video_decode_backend', 'opencv'))
    read_ahead_start = archive_read_ahead_start(spec.get('read_ahead_start', 'early'), read_ahead)
    stop = Event()
    lease_lost = Event()
    lock = None
    progress = {'token': token, 'phase': 'starting'}
    previous = {}
    timings = {}
    shared_cache = None
    profile = ArchiveProfile(attempt / 'profile-windows.jsonl') if spec.get('profiling') else None
    measure = profile.call if profile else direct
    profile_extra = {'profile': profile} if profile else {}
    if profile:
        profile.details['queue_wait_ns'] = spec['queue_wait_ns']
        profile.details['spawn_to_worker_ns'] = max(0, profile.started - spec['spawn_ns'])

    def mark(**values):
        timings.update(values)
        protocol.write(attempt / 'timings.json', timings)

    def interrupted(*_):
        raise InterruptedError('Worker stopped')

    def publish(**values):
        if not protocol.lease_valid(root / 'lease.json', token):
            raise InterruptedError('Worker lease expired')
        progress.update(values, token=token, updated=time.time())
        protocol.write(attempt / 'progress.json', progress)

    def watchdog():
        while not stop.wait(3):
            if not protocol.lease_valid(root / 'lease.json', token):
                lease_lost.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return

    outcome, error = 'retry', 'Обработчик завершился до сохранения результата.'
    archive_details = {}
    try:
        lock = ProcessLock(root / 'worker.lock')
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, interrupted)
        Thread(target=watchdog, daemon=True).start()
        mark(worker_started_at=time.time())
        publish(phase='starting')
        from config.settings import Settings
        from config.profiles import apply_profile
        defaults = Settings.from_env()
        cfg = replace(apply_profile(replace(defaults, YOLO_TENSORRT_FP16=0, REID_TENSORRT_FP16=0), spec['profile']),
                      VIDEO_SOURCE=spec['source'], SOURCE_KIND='file', BUS_ID=spec['bus'], CAMERA_ID=spec['camera'],
                      STATE_PATH=str(root / 'counter.sqlite3'), CLOCK_MAP_PATH=str(root / 'clock.json'),
                      TIME_SOURCE='camera', VIDEO_START='', DEVICE='cpu', CPU_THREADS=spec['threads'],
                      DETECTOR_CPU_THREADS=spec['threads'], CPU_DETECTOR_BACKEND=spec['backend'],
                      VIDEO_DECODE_BACKEND=spec.get('video_decode_backend', 'opencv'),
                      ONNX_INFERENCE_BACKEND='cpu' if stage == 'clock' else spec.get('inference_backend', 'cpu'),
                      YOLO_TENSORRT_FP16=0 if stage == 'clock' else defaults.YOLO_TENSORRT_FP16,
                      REID_TENSORRT_FP16=0 if stage == 'clock' else defaults.REID_TENSORRT_FP16)
        cfg.validate()
        if stage != 'clock':
            validate_archive_batch(yolo_batch, spec['profile'], cfg.CPU_DETECTOR_BACKEND, cfg.ONNX_INFERENCE_BACKEND,
                                   cfg.VIDEO_DECODE_BACKEND, cfg.FRAME_STRIDE, cfg.YOLO_TENSORRT_FP16, cfg.REID_TENSORRT_FP16)
        if stage == 'count':
            from core.camera_clock import ClockMap
            try:
                if profile:
                    profile.switch('count_setup')
                    profile.details['clock_source'] = 'prepared_stage'
                clock = measure('clock_validate', ClockMap.load, root / 'clock.json', cfg, **profile_extra)
                if (clock.payload.get('decode_backend', 'opencv') != cfg.VIDEO_DECODE_BACKEND
                        or clock.payload['source_sha256'] != spec['archive_sha256']
                        or confirmed_day(clock, cfg.TIMEZONE) != spec['archive_day']):
                    raise ValueError('Prepared recording evidence changed')
            except (OSError, ValueError) as exception:
                raise ReviewRequired('Файл или подтверждённая карта времени изменились.') from exception
        else:
            if stage is None:
                measure('recipe', freeze_recipe, cfg, root / 'recipe.json', yolo_batch=yolo_batch)
            publish(phase='clock')
            if profile:
                profile.switch('clock')
            started = time.monotonic()
            mark(clock_started_at=time.time())
            try:
                clock = measure('clock_prepare', prepare_clock, cfg, root / 'clock.json', spec.get('clock_library'),
                                **profile_extra)
            finally:
                mark(clock_seconds=time.monotonic() - started, clock_finished_at=time.time())
                if cfg.REID_TENSORRT_FP16:
                    archive_details['clock_seconds'] = timings['clock_seconds']
        if profile:
            profile.details.update(clock_media_fallback=clock.payload.get('clock_policy') == 'camera_with_media_fallback_v1',
                                   clock_estimated_ranges=len(clock.payload.get('estimated_time_ranges', [])))
        if ('expected_source_sha256' in spec and clock.payload['source_sha256'] != spec['expected_source_sha256']
                or 'expected_frames' in spec and clock.end_frame != spec['expected_frames']):
            raise ReviewRequired('Исходник или длина карты не совпадают с манифестом замера.')
        if lease_lost.is_set():
            raise InterruptedError
        if stage == 'clock':
            archive_details = dict(archive_sha256=clock.payload['source_sha256'],
                                   archive_day=confirmed_day(clock, cfg.TIMEZONE))
            outcome, error = 'clock_ready', ''
            return
        if stage == 'count':
            measure('recipe', freeze_recipe, cfg, root / 'recipe.json', yolo_batch=yolo_batch)
        elif profile:
            profile.switch('count_setup')
        publish(phase='processing', total_frames=clock.end_frame,
                clock_note=('Время камеры восстанавливается по времени видео между читаемыми отметками. На склейках возможна погрешность.'
                            if clock.payload.get('clock_policy') == 'camera_with_media_fallback_v1' else ''))
        from core.service import run
        def report(values):
            if values.get('totals_complete') is False:
                raise ReviewRequired('Старое состояние не содержит полного итога записи через полночь. Нужна проверка администратора.')
            publish(phase='processing', **values)
        def first_frame(index):
            mark(first_frame_at=time.time(), first_frame_index=index)

        options = dict(on_first_frame=first_frame, **profile_extra)
        if yolo_batch == 4:
            options['yolo_batch'] = yolo_batch
        if read_ahead:
            options.update(read_ahead=True, read_ahead_start=read_ahead_start)
        if cfg.REID_TENSORRT_FP16:
            options.update(onnx_audit_dir=attempt, onnx_cache_root=root / "tensorrt")
        cache_root = os.getenv('ARCHIVE_TENSORRT_CACHE_ROOT')
        if cfg.REID_TENSORRT_FP16 and cfg.YOLO_TENSORRT_FP16 and cache_root:
            shared_cache = root / 'prepared-engines'
            if shared_cache.exists():
                shutil.rmtree(shared_cache)
            mark(cache_copy_started_at=time.time())
            warm, before = measure('cache_copy_verify', copy_for_attempt, Path(cache_root), cfg, shared_cache,
                                   **({'yolo_batch': yolo_batch} if yolo_batch == 4 else {}))
            mark(cache_copy_finished_at=time.time())
            evidence = {'generation': warm, 'verified_after_load': False, 'verified_after_count': False}
            protocol.write(attempt / 'engines.json', evidence)

            def verify_loaded():
                verify_attempt(shared_cache, before)
                evidence['verified_after_load'] = True
                protocol.write(attempt / 'engines.json', evidence)

            options.update(onnx_cache_root=shared_cache, onnx_cache_guard=verify_loaded)
            logging.info('Using prepared TensorRT generation %s', warm['key'])
        mark(count_started_at=time.time())
        started = time.monotonic()
        try:
            run(cfg, on_progress=report, **options)
        finally:
            mark(count_finished_at=time.time(), count_seconds=time.monotonic() - started)
            if cfg.REID_TENSORRT_FP16:
                archive_details['count_seconds'] = time.monotonic() - started
        if shared_cache is not None:
            measure('cache_verify', verify_attempt, shared_cache, before)
            evidence['verified_after_count'] = True
            protocol.write(attempt / 'engines.json', evidence)
        if lease_lost.is_set():
            raise InterruptedError
        publish(phase='syncing')
        if profile:
            profile.switch('delivery')
        started = time.monotonic()
        if not measure('delivery', deliver_completed, cfg):
            raise InterruptedError
        mark(delivered_at=time.time(), delivery_seconds=time.monotonic() - started)
        if cfg.REID_TENSORRT_FP16:
            archive_details['final_delivery_seconds'] = time.monotonic() - started
        outcome, error = 'succeeded', ''
        if cfg.REID_TENSORRT_FP16:
            archive_details['confirmed_monotonic'] = time.monotonic()
    except EngineCacheError:
        logging.exception('Prepared TensorRT engines unavailable or modified')
        outcome, error = 'review', 'Кеш движков TensorRT отсутствует или изменился. Проверьте прогрев.'
    except ReviewRequired as exception:
        outcome, error = 'review', str(exception)
    except InterruptedError:
        outcome, error = 'interrupted', 'Обработка прервана. Продолжим с сохранённого состояния.'
    except Exception as exception:
        # Detailed diagnostics stay in the private attempt log, not in the UI.
        logging.exception('Archive attempt failed (%s)', type(exception).__name__)
        if shared_cache is not None and not (attempt / 'yolo-audit.json').exists():
            outcome, error = 'retry', 'Не подтверждён запуск TensorRT. Проверьте журнал попытки и прогрев.'
        else:
            outcome, error = 'retry', f'Ошибка обработчика ({type(exception).__name__}). Состояние сохранено для повторного запуска.'
    finally:
        stop.set()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if profile:
            try:
                protocol.write(attempt / 'profile.json', profile.finish())
            except (OSError, ValueError):
                logging.exception('Archive profile final write failed')
        protocol.write(attempt / 'result.json', dict(token=token, outcome=outcome, error=error, **archive_details))
        if lock:
            try:
                if shared_cache is not None:
                    shutil.rmtree(shared_cache, ignore_errors=True)
            finally:
                lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    execute(protocol.read(args.spec))


if __name__ == '__main__':
    main()
