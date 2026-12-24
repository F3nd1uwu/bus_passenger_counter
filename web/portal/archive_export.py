"""Export an audited portal batch without exposing raw state or worker credentials."""
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile

import psycopg2

from tools.archive_protocol import read
from .video_csv import video_csv


EVENT_FIELDS = ('event_id', 'bus_id', 'camera_id', 'traffic_date', 'detected_at', 'event_type', 'counted', 'reason', 'track_id')
TIMINGS = ('worker_started_at', 'clock_started_at', 'clock_finished_at', 'clock_seconds', 'cache_copy_started_at',
           'cache_copy_finished_at', 'count_started_at', 'count_finished_at', 'count_seconds',
           'first_frame_at', 'first_frame_index', 'delivered_at', 'delivery_seconds')
TENSORRT = 'TensorrtExecutionProvider'


def local_checkpoint(path):
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute('SELECT source_key, revision, (SELECT count(*) FROM outbox) FROM checkpoint WHERE id=1').fetchone()
    return dict(zip(('source_key', 'revision', 'outbox'), row)) if row else None


def postgres_rows(db, source_key):
    with db.get_cursor() as cursor:
        cursor.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        cursor.execute("""SELECT revision, updated_at, payload->>'bus_id', payload->>'camera_id',
                                 payload->'completed', payload->'next_frame', payload->'processed_source_frames',
                                 payload->'record_totals' FROM counter_runtime_state WHERE source_key=%s""", (source_key,))
        row = cursor.fetchone()
        checkpoint = dict(zip(('revision', 'updated_at', 'bus', 'camera', 'completed', 'next_frame',
                               'processed_source_frames', 'record_totals'), row)) if row else None
        cursor.execute("""SELECT event_id, bus_id, camera_id, traffic_date, detected_at, event_type, counted, reason, track_id
                          FROM raw_passenger_events WHERE source_key=%s ORDER BY detected_at, id""", (source_key,))
        return checkpoint, cursor.fetchall()


def attempts_for(root):
    attempts, telemetry = [], []
    for path in root.glob('*/attempt.json'):
        attempt = read(path)
        if not attempt:
            continue
        directory = path.parent
        details = read(directory / 'timings.json')
        attempt['timings'] = {key: details[key] for key in TIMINGS if key in details}
        attempt['engine_cache'] = read(directory / 'engines.json')
        attempt['providers'] = {model: read(directory / f'{model}-audit.json') for model in ('yolo', 'reid')}
        attempt['worker_outcome'] = read(directory / 'result.json').get('outcome')
        attempt['scheduler_outcome'] = read(directory / 'scheduler-result.json')
        if (directory / 'telemetry.jsonl').is_file():
            for line in (directory / 'telemetry.jsonl').read_text(encoding='utf-8').splitlines():
                try:
                    telemetry.append(json.loads(line))
                except ValueError:
                    continue  # An interrupted append may leave only its last line incomplete.
        attempts.append(attempt)
    return sorted(attempts, key=lambda row: row['run']), telemetry


def status_row(job):
    return dict(id=job.pk, upload=str(job.upload_id), camera=job.camera_id_snapshot, bus=job.bus_id_snapshot,
                file=job.upload.original_name, upload_status=job.upload.status, ready_at=job.upload.updated_at,
                video_seconds=job.upload.duration_seconds, status=job.status, phase=job.phase,
                started_at=job.started_at, portal_finished_at=job.finished_at, runs=job.archive_runs,
                processed_frame=job.processed_frame, total_frames=job.total_frames,
                counted_in=job.counted_in, counted_out=job.counted_out)


def collect(job, root, db):
    row = status_row(job)
    row['attempts'], samples = attempts_for(root)
    row['source_sha256'] = job.archive_sha256 or read(root / 'clock.json').get('source_sha256')
    row['asset_sha256'] = read(root / 'recipe.json').get('asset_sha256', {})
    errors = row['issues'] = []
    if not row['source_sha256']:
        from .uploads import paths
        try:
            with paths(job.upload)[1].open('rb') as stream:
                row['source_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        except OSError:
            errors.append('Video SHA-256 unavailable')
    remote, events = None, []
    try:
        local = local_checkpoint(root / 'counter.sqlite3')
        if local:
            remote, events = postgres_rows(db, local['source_key'])
    except (OSError, sqlite3.Error, psycopg2.Error) as error:
        local = None
        errors.append(f'Checkpoint/event query failed ({type(error).__name__})')
    row['checkpoint'] = dict(local=local, postgres=remote)
    totals = Counter(event[5] for event in events if event[6])
    row.update(event_rows=len(events), event_counted_in=totals['IN'], event_counted_out=totals['OUT'])
    expected = (job.counted_in, job.counted_out)
    if job.status != 'succeeded':
        errors.append(f'Portal status: {job.status}')
    if not local or not remote or local['outbox'] or local['revision'] != remote['revision']:
        errors.append('Final PostgreSQL checkpoint does not match local revision/outbox')
    record = (remote or {}).get('record_totals') or {}
    if (not remote or not remote['completed'] or (remote['bus'], remote['camera']) != (row['bus'], row['camera'])
            or remote['next_frame'] != job.processed_frame or job.processed_frame != job.total_frames
            or remote['processed_source_frames'] != job.processed_frame or not record.get('complete')
            or (record.get('in'), record.get('out')) != expected):
        errors.append('Checkpoint cursors or totals differ from the portal result CSV')
    if (totals['IN'], totals['OUT']) != expected or any(
            (event[1], event[2]) != (row['bus'], row['camera']) for event in events):
        errors.append('PostgreSQL events by source_key differ from the portal result CSV')
    audits = [attempt for attempt in row['attempts'] if attempt['engine_cache'].get('verified_after_load')
              and all(audit.get('provider') == TENSORRT and audit.get('verified_compute_nodes', 0) > 0
                      for audit in attempt['providers'].values())]
    row['engine_generations'] = sorted({attempt['engine_cache']['generation']['key'] for attempt in audits})
    if not audits or not any(attempt['engine_cache'].get('verified_after_count') for attempt in audits):
        errors.append('No completed cache and provider verification for both TensorRT models')
    deliveries = [attempt['timings']['delivered_at'] for attempt in row['attempts']
                  if attempt['worker_outcome'] == 'succeeded' and 'delivered_at' in attempt['timings']]
    row['delivered_at'] = max(deliveries, default=None)
    if row['delivered_at'] is None:
        errors.append('No confirmed delivery timestamp')
    elif job.started_at:
        row['elapsed_seconds'] = row['delivered_at'] - job.started_at.timestamp()
    return row, events, samples


def telemetry_summary(samples):
    sessions = defaultdict(dict)
    for row in samples:
        sessions[row['scheduler_started_at']][row['sample_at']] = row['cpu_stat']
    delta = Counter()
    for by_time in sessions.values():
        times = sorted(by_time)
        first, last = by_time[times[0]], by_time[times[-1]]
        for key in first.keys() & last.keys():
            delta[key] += last[key] - first[key]
    return dict(snapshots=sum(len(session) for session in sessions.values()), cpu_stat_delta=dict(delta),
                sampled_peak_vram_mib=max((gpu['memory_mib'] for row in samples for gpu in row['gpu']), default=None))


def write_batch(output, jobs, state, db, revision, *, require_profile=False, profile_diagnostics=None):
    def encode(value):
        return json.dumps(value, default=str, ensure_ascii=False, indent=2).encode('utf-8')

    def add(archive, name, data):
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    reports, samples = [], []
    event_stream = io.StringIO(newline='')
    events_csv = csv.writer(event_stream)
    events_csv.writerow(('job', 'source_key', *EVENT_FIELDS))
    with tarfile.open(fileobj=output, mode='w|gz') as archive:
        for job in jobs:
            row, events, telemetry = collect(job, Path(state) / str(job.pk), db)
            reports.append(row)
            samples.extend(telemetry)
            if events:
                events_csv.writerows((job.pk, row['checkpoint']['local']['source_key'], *event) for event in events)
            if job.status == 'succeeded':
                add(archive, f'portal/{job.pk}.csv', video_csv(job))
        generations = set().union(*(row['engine_generations'] for row in reports))
        started = [job.started_at.timestamp() for job in jobs if job.started_at]
        delivered = [row['delivered_at'] for row in reports if row['delivered_at'] is not None]
        all_ready = max(job.upload.updated_at.timestamp() for job in jobs)
        final = max(delivered) if len(delivered) == len(jobs) else None
        issues = []
        if not revision:
            issues.append('Missing release revision')
        if len(generations) != 1:
            issues.append('Jobs did not verify one shared TensorRT generation')
        if not samples:
            issues.append('No 30-second telemetry samples recorded')
        if started and min(started) < all_ready:
            issues.append('Processing began before the last upload became ready')
        batch4 = any(attempt.get('settings', {}).get('yolo_batch') == 4 for report in reports
                     for attempt in report['attempts'])
        read_ahead = any(attempt.get('settings', {}).get('read_ahead') is True for report in reports
                         for attempt in report['attempts'])
        probe_seconds = None
        if batch4:
            from .archive_profile_export import integer
            from tools.archive_yolo_probe import export_probe
            try:
                raw = read(Path(state) / 'yolo-batch-probe.json')
                if (raw.get('jobs') != [job.pk for job in jobs] or not integer(raw.get('job'))
                        or raw['job'] not in raw['jobs'] or raw.get('release') != revision
                        or len(generations) != 1 or raw.get('generation') not in generations):
                    raise ValueError('Missing batch 4 probe for this release, batch or engine generation')
                probe = export_probe(raw)
                if not started or not all_ready <= probe['started_at'] <= probe['finished_at'] <= min(started):
                    raise ValueError('Batch 4 probe did not run between readiness and dispatch')
                probe_seconds = probe['duration_ns']/1e9
                add(archive, 'yolo_batch_probe.json', encode(probe))
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append(f'YOLO batch probe: {error}')
        profile_issues = []
        has_profile = require_profile or any(attempt.get('settings', {}).get('profiling') for report in reports
                                             for attempt in report['attempts'])
        if has_profile:
            from core.archive_profile import VERSION, PARENTS
            from .archive_profile_export import profiles_for
            profiles, windows = [], []
            for report in reports:
                details, rows = profiles_for(Path(state) / str(report['id']), report)
                profiles.append(details)
                windows.extend(rows)
                profile_issues.extend(details['issues'])
            add(archive, 'profile.json', encode(dict(version=VERSION, duration_unit='ns', wall_clock='unix_utc_seconds',
                timing='monotonic host wall time; includes device waits; no extra synchronization',
                nesting=PARENTS, window_target_seconds=30, profile_complete=not profile_issues, jobs=profiles)))
            add(archive, 'profile_windows.jsonl', ''.join(json.dumps(row) + '\n' for row in sorted(
                windows, key=lambda row: (row['start_utc'], row['job'], row['attempt']))).encode())
            if require_profile:
                issues.extend(profile_issues)
            if profile_diagnostics is not None:
                profile_diagnostics.extend(profile_issues)
        summary = dict(complete=not issues and not any(row['issues'] for row in reports),
                       source_commit=revision, issues=issues, first_job_start_at=min(started, default=None),
                       last_upload_ready_at=all_ready, final_postgres_delivery_at=final,
                       first_start_to_delivery_seconds=final - min(started) if final and started else None,
                       all_ready_to_delivery_seconds=final - all_ready if final else None,
                       last_delivered_job=next((row['id'] for row in reports if final is not None and row['delivered_at'] == final), None),
                       engine_generations=sorted(generations), total_frames=sum(job.processed_frame for job in jobs),
                       **telemetry_summary(samples))
        if has_profile:
            summary['profile_complete'] = not profile_issues
        if batch4:
            summary.update(yolo_batch=4, yolo_probe_seconds=probe_seconds)
        if read_ahead:
            summary['read_ahead'] = True
            modes = {attempt['settings']['read_ahead_start'] for report in reports for attempt in report['attempts']
                     if attempt.get('settings', {}).get('read_ahead') is True and
                     attempt['settings'].get('read_ahead_start') in ('early', 'inference')}
            if modes:
                summary['read_ahead_start'] = next(iter(modes)) if len(modes) == 1 else 'mixed'
        add(archive, 'summary.json', encode(summary))
        add(archive, 'jobs.json', encode(reports))
        add(archive, 'checkpoints.json', encode([dict(job=row['id'], **row['checkpoint']) for row in reports]))
        add(archive, 'telemetry.jsonl', ''.join(json.dumps(row) + '\n' for row in sorted(
            samples, key=lambda row: (row['sample_at'], row['job']))).encode())
        add(archive, 'events.csv', event_stream.getvalue().encode('utf-8'))
    return summary['complete']
