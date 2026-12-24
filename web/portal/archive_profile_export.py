"""Verify and project profiling data before including it in a portal export."""
import json
import math
import re

from tools.archive_protocol import read


def integer(value):
    return type(value) is int and value >= 0


def metrics(value, keys):
    if not isinstance(value, dict) or not value.keys() <= set(keys):
        raise ValueError('unknown metric')
    if any(not isinstance(pair, list) or len(pair) != 2 or not all(map(integer, pair)) for pair in value.values()):
        raise ValueError('invalid metric counter')
    return value


YOLO_KEY = re.compile(r'(count|replay):([1-4]):(full|eof|read_gap|resume|reset|shape|limit)')


def yolo_summary(groups):
    result = {}
    for mode in ('count', 'replay'):
        sizes, tails = {}, {}
        frames = runs = elapsed = 0
        for key, (calls, ns) in groups.items():
            scope, size, reason = key.split(':')
            if scope == mode:
                sizes[size] = sizes.get(size, 0) + calls
                frames += int(size)*calls
                runs += calls
                elapsed += ns
                if reason != 'full':
                    tails[reason] = tails.get(reason, 0) + calls
        result[mode] = dict(input_sizes=sizes, tails=tails, runs=runs, frames=frames, elapsed_ns=elapsed,
                            ns_per_batch=elapsed/runs if runs else None, ns_per_frame=elapsed/frames if frames else None)
    return result


def attempt_profile(path, identity):
    from core.archive_profile import (VERSION, PARENTS, STAGES, COUNTS, DETAILS, PHASES, SCENES, SCENE_STAGES,
                                      add_metrics, add_counts, add_groups, add_read_ahead)
    from core.archive_read_ahead import COUNTERS as READ_AHEAD_COUNTERS, DEPTH, PARALLEL_STAGES

    total = read(path.parent / 'profile.json')
    if not total or total.get('version') != VERSION:
        raise ValueError('missing or unsupported profile.json')
    if total.get('error'):
        raise ValueError('worker could not persist its profiling data')
    rows = []
    stages = {}
    total_counts, total_scenes, total_batches, phases = {}, {}, {}, {}
    total_yolo = {}
    total_read_ahead = {}
    offset = 0
    coverage = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['phase'] not in PHASES or row['start_ns'] != offset or not integer(row['end_ns']) or row['end_ns'] <= offset:
                raise ValueError('non-contiguous profile windows')
            duration = row['end_ns'] - offset
            offset = row['end_ns']
            if any(type(row[key]) not in (int, float) or not math.isfinite(row[key])
                   for key in ('start_utc', 'end_utc', 'fps')):
                raise ValueError('invalid wall clock or FPS')
            if (abs((row['end_utc'] - row['start_utc']) - duration / 1e9) > .00001
                    or (rows and row['start_utc'] != rows[-1]['end_utc'])):
                raise ValueError('inconsistent UTC window boundaries')
            if not all(integer(row[key]) for key in ('frames', 'warmup_frames')):
                raise ValueError('invalid frame counts')
            if row['frames'] and not integer(row['first_count']):
                raise ValueError('invalid counted-frame range')
            if row['frames'] or row['warmup_frames'] or row['counts'].get('clock_frames_read'):
                if not integer(row['first_frame']) or not integer(row['last_frame']) or row['last_frame'] < row['first_frame']:
                    raise ValueError('invalid source-frame range')
            if abs(row['fps'] - row['frames']*1e9/duration) > 1e-6:
                raise ValueError('inconsistent window FPS')
            stats = metrics(row['stages'], STAGES)
            add_metrics(stages, stats)
            ahead = row.get('read_ahead')
            parallel = set()
            if ahead is not None:
                if (set(ahead) != set(READ_AHEAD_COUNTERS) or not all(map(integer, ahead.values()))
                        or ahead['max_depth'] > DEPTH or ahead['applied'] != row['frames']):
                    raise ValueError('invalid NVDEC read-ahead counters')
                add_read_ahead(total_read_ahead, ahead)
                parallel = set(PARALLEL_STAGES) & stats.keys()
            yolo = row.get('yolo_batches', {})
            if yolo:
                if (any(not YOLO_KEY.fullmatch(key) or ((key.split(':')[1] == '4') != key.endswith(':full'))
                        for key in yolo) or sum(pair[0] for pair in metrics(yolo, yolo).values()) != stats.get('yolo', [0])[0]
                        or sum(pair[1] for pair in yolo.values()) != stats.get('yolo', [0, 0])[1]):
                    raise ValueError('YOLO session batches differ from model calls or elapsed time')
                add_metrics(total_yolo, yolo)
            scenes = row['scenes']
            if not scenes.keys() <= set(SCENES):
                raise ValueError('unknown scene bucket')
            for scene in scenes.values():
                metrics(scene, SCENE_STAGES)
            if sum(scene.get('frame', [0])[0] for scene in scenes.values()) != row['frames']:
                raise ValueError('scene buckets do not cover the counted frames')
            if row['frames']:
                coverage.append((row['first_count'], row['first_count'] + row['frames']))
                if len(coverage) > 1 and coverage[-2][1] != coverage[-1][0]:
                    raise ValueError('counted-frame gap within an attempt')
            counts = row['counts']
            if not counts.keys() <= COUNTS or not all(map(integer, counts.values())):
                raise ValueError('invalid profiling counters')
            batches = row['reid_batches']
            if not batches.keys() <= {'request_sizes', 'batch_sizes', 'session_batch_sizes'}:
                raise ValueError('invalid ReID batch groups')
            for histogram in batches.values():
                if any(not re.fullmatch(r'[0-9]+', key) or not integer(value) for key, value in histogram.items()):
                    raise ValueError('invalid ReID histogram')
            if batches and sum(int(key)*value for key, value in batches['session_batch_sizes'].items()) != counts.get('valid_crops', 0):
                raise ValueError('ReID batches do not match valid crop count')
            add_counts(total_counts, counts)
            add_groups(total_scenes, scenes, add_metrics)
            add_groups(total_batches, batches, add_counts)
            add_counts(phases.setdefault(row['phase'], {}), dict(duration_ns=duration, frames=row['frames'],
                                                                warmup_frames=row['warmup_frames']))
            exclusive = {key: max(0, pair[1] - sum(stats.get(child, (0, 0))[1] for child in PARENTS.get(key, ())))
                         for key, pair in stats.items() if key not in parallel}
            children = {child for parent in stats for child in PARENTS.get(parent, ())}
            remainder = max(0, duration - sum(pair[1] for key, pair in stats.items() if key not in children | parallel))
            safe = {key: row[key] for key in ('phase', 'start_ns', 'end_ns', 'start_utc', 'end_utc', 'frames',
                    'warmup_frames', 'fps', 'stages', 'counts', 'scenes', 'reid_batches')}
            safe.update({key: row[key] if integer(row[key]) else None for key in ('first_frame', 'last_frame', 'first_count')})
            if yolo:
                safe.update(yolo_batches=yolo, scene_yolo_time='equal share of batch host time')
            if ahead is not None:
                safe.update(read_ahead=ahead, parallel_stages=sorted(parallel))
            rows.append(dict(identity, **safe, exclusive_ns=exclusive, remainder_ns=remainder,
                             clock_read_fps=counts.get('clock_frames_read', 0)*1e9/duration))
    if (not rows or len(rows) != total.get('windows') or stages != total.get('stages')
            or total_counts != total.get('counts') or total_scenes != total.get('scenes') or total_batches != total.get('reid_batches')
            or total_yolo != total.get('yolo_batches', {})
            or total_read_ahead != total.get('read_ahead', {})
            or any(sum(row[key] for row in rows) != total.get(key) for key in ('frames', 'warmup_frames'))):
        raise ValueError('window sums differ from attempt totals')
    details = {}
    for key in DETAILS & total.get('details', {}).keys():
        value = total['details'][key]
        if (integer(value) or type(value) is bool
                or (key == 'clock_source' and value in ('built', 'library', 'existing_job', 'prepared_stage'))):
            details[key] = value
    if coverage and coverage[0][0] != details.get('resume_count'):
        raise ValueError('first window does not agree with restored checkpoint')
    attempt = dict(identity, windows=len(rows), frames=total['frames'], warmup_frames=total['warmup_frames'],
                   stages=stages, counts=total_counts, scenes=total_scenes, reid_batches=total_batches,
                   phases=phases, details=details)
    if total_yolo:
        attempt.update(yolo_batches=total_yolo, yolo_summary=yolo_summary(total_yolo))
    if total_read_ahead:
        attempt.update(read_ahead=total_read_ahead, parallel_stages=sorted(set(PARALLEL_STAGES) & stages.keys()))
    return attempt, rows, coverage


def profiles_for(root, report):
    from core.archive_profile import VERSION, add_metrics, add_read_ahead
    from core.archive_read_ahead import DEPTH

    job = report['id']
    attempts, windows, issues, ranges = [], [], [], []
    for path in sorted(root.glob('*/attempt.json')):
        raw = read(path)
        run = raw.get('run')
        marker = f'job {job}, attempt {run if integer(run) else "unknown"}'
        if not integer(run) or raw.get('settings', {}).get('profiling') is not True:
            issues.append(f'{marker}: profiling not enabled or attempt metadata missing')
            continue
        try:
            attempt, rows, coverage = attempt_profile(path.parent / 'profile-windows.jsonl', dict(job=job, attempt=run))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            message = str(error) if type(error) is ValueError else type(error).__name__
            issues.append(f'{marker}: {message}')
            continue
        attempt['settings'] = {key: raw['settings'][key] for key in
            ('release', 'capacity', 'cpu_budget', 'cpu_max', 'memory_max', 'threads', 'profile', 'inference',
             'decoder', 'frame_stride', 'yolo_fp16', 'reid_fp16', 'profiling', 'yolo_batch', 'read_ahead')
            if key in raw['settings']}
        mode = raw['settings'].get('read_ahead_start')
        if mode in ('early', 'inference'):
            attempt['settings']['read_ahead_start'] = mode
        if attempt['settings'].get('yolo_batch') == 4 and raw.get('stage') != 'clock':
            outcome = read(path.parent / 'result.json').get('outcome')
            session = attempt.get('yolo_summary', {})
            maximum_read_ahead = 0 if outcome == 'succeeded' else DEPTH
            for scope, field in (('count', 'frames'), ('replay', 'warmup_frames')):
                excess = session.get(scope, {}).get('frames', 0) - attempt[field]
                if not 0 <= excess <= maximum_read_ahead:
                    issues.append(f'{marker}: YOLO {scope} inputs do not cover applied frames')
            if attempt['settings'].get('read_ahead') is True:
                ahead = attempt.get('read_ahead', {})
                applied = attempt['frames'] + attempt['warmup_frames']
                transferred, decoded = ahead.get('transferred', 0), ahead.get('read', 0)
                if not (0 <= decoded - transferred <= maximum_read_ahead
                        and 0 <= transferred - applied <= maximum_read_ahead):
                    issues.append(f'{marker}: read-ahead counters do not cover applied and replayed frames')
                if mode in ('early', 'inference'):
                    counters = attempt['counts']
                    allowance = int(outcome != 'succeeded')
                    grant_allowance = allowance if mode == 'early' else 0
                    for unit, tally, grants, entered, limit in (
                            ('packets', 'runs', 'reader_grants', 'yolo_session_runs', 1),
                            ('frames', 'frames', 'reader_granted_frames', 'yolo_session_frames', DEPTH)):
                        completed = sum(part[tally] for part in session.values())
                        started = counters.get(entered, 0)
                        if not (0 <= started-completed <= allowance*limit
                                and 0 <= counters.get(grants, 0)-started <= grant_allowance*limit):
                            issues.append(f'{marker}: read-ahead grants do not match YOLO {unit}')
                elif mode is not None:
                    issues.append(f'{marker}: invalid read-ahead start mode')
        attempts.append(attempt)
        windows.extend(rows)
        ranges.extend(coverage)
    if not attempts or len(attempts) != report['runs'] or len({entry['attempt'] for entry in attempts}) != len(attempts):
        issues.append(f'job {job}: expected {report["runs"]} profiled attempts, found {len(attempts)}')
    covered = 0
    for start, end in sorted(ranges):
        if start > covered:
            break
        covered = max(covered, end)
    remote = report['checkpoint']['postgres'] or {}
    expected = remote.get('processed_source_frames')
    if expected is None:
        expected = report['processed_frame']
    if covered != expected or any(end > expected for _, end in ranges):
        issues.append(f'job {job}: counted frame coverage {covered}, expected {expected}')
    result = dict(job=job, version=VERSION, unique_covered_frames=covered, expected_frames=expected,
                  attempts=sorted(attempts, key=lambda a: a['attempt']), issues=issues)
    yolo = {}
    ahead = {}
    for attempt in attempts:
        add_metrics(yolo, attempt.get('yolo_batches', {}))
        if 'read_ahead' in attempt:
            add_read_ahead(ahead, attempt['read_ahead'])
    if yolo:
        result['yolo_summary'] = yolo_summary(yolo)
    if ahead:
        result['read_ahead'] = ahead
    return result, windows
