"""Bounded host-wall timings for one archive attempt."""
from collections import Counter
import json
import logging
from math import isfinite
from time import perf_counter_ns, time

from core.archive_read_ahead import COUNTERS as READ_AHEAD_COUNTERS, PARALLEL_STAGES


VERSION = 1
WINDOW_NS = 30_000_000_000
SCENES = ('0', '1', '2-4', '5+')
SCENE_STAGES = ('frame', 'yolo', 'reid', 'tracker', 'vest')
PARENTS = {
    'detector': ('yolo', 'reid', 'tracker', 'vest'),
    'yolo': ('yolo_preprocess', 'yolo_inference', 'yolo_postprocess'),
    'reid': ('reid_crop', 'reid_input', 'reid_session_run', 'reid_output'),
    'reader_read': ('video_open_and_seek',),
    'clock_build': ('clock_decode', 'clock_download', 'clock_ocr', 'clock_model_load', 'clock_open',
                    'clock_sha256', 'clock_cache_write', 'clock_map_write', 'clock_build_validate', 'clock_segment_fit'),
    'clock_prepare': ('clock_build', 'clock_library', 'source_sha256', 'clock_validate'),
    'clock_validate': ('clock_validate_sha256',),
}
STAGES = frozenset(PARENTS) | set(PARALLEL_STAGES) | {child for children in PARENTS.values() for child in children} | {
    'model_load', 'counter_setup', 'restore', 'checkpoint_lookup', 'configuration_key', 'engine_update',
    'snapshot', 'store_save', 'synchronize', 'finalize', 'cleanup', 'delivery', 'cache_copy_verify', 'cache_verify',
    'worker_setup', 'recipe', 'clock_segment_fit', 'reader_wait_data',
}
COUNTS = {'detections', 'requested_crops', 'valid_crops', 'empty_reid_calls', 'clock_frames_read',
          'clock_frames_recognized', 'clock_frames_accepted', 'clock_fallback_reads', 'clock_cached_observations',
          'reader_grants', 'reader_granted_frames', 'yolo_session_runs', 'yolo_session_frames'}
DETAILS = {'queue_wait_ns', 'spawn_to_worker_ns', 'first_frame_ns', 'first_1000_frames_ns',
           'resume_count', 'clock_source', 'clock_media_fallback', 'clock_estimated_ranges'}
PHASES = {'startup', 'clock', 'count_setup', 'count', 'finalize', 'delivery'}


def direct(_stage, function, *args, **kwargs):
    return function(*args, **kwargs)


def add_metrics(total, values):
    for key, (calls, ns) in values.items():
        old_calls, old_ns = total.get(key, (0, 0))
        total[key] = [old_calls + calls, old_ns + ns]


def add_groups(total, groups, merge):
    for key, values in groups.items():
        merge(total.setdefault(key, {}), values)


def add_counts(total, values):
    for key, value in values.items():
        total[key] = total.get(key, 0) + value


def add_read_ahead(total, values):
    add_counts(total, {key: values[key] for key in ('read', 'transferred', 'applied')})
    total['max_depth'] = max(total.get('max_depth', 0), values['max_depth'])


class ArchiveProfile:
    def __init__(self, path, *, interval_ns=WINDOW_NS):
        self.path = path
        self.interval_ns = interval_ns
        self.started = self.window_start = perf_counter_ns()
        self.wall = time()
        self.phase = 'startup'
        self.details = {}
        self.totals = {}
        self.total_counts = {}
        self.total_scenes = {}
        self.total_batches = {}
        self.total_yolo = {}
        self.total_read_ahead = {}
        self.read_ahead = None
        self.total_frames = self.total_warmup = self.windows = 0
        self.error = None
        self.reid = None
        self.active = []
        self.count_started = self.started
        self.clear()

    def clear(self):
        self.stages = {}
        self.counts = Counter()
        self.scenes = {}
        self.yolo = {}
        self.frames = self.warmup = 0
        self.first = self.last = self.first_count = None

    def add(self, stage, ns, calls=1):
        prior_calls, prior_ns = self.stages.get(stage, (0, 0))
        self.stages[stage] = (prior_calls + calls, prior_ns + ns)

    def call(self, stage, function, *args, **kwargs):
        entry = [stage, perf_counter_ns()]
        self.active.append(entry)
        try:
            return function(*args, **kwargs)
        finally:
            self.active.pop()
            self.add(stage, perf_counter_ns() - entry[1])

    def switch(self, phase):
        self.flush()
        self.phase = phase

    def frame(self, index, ordinal, started, detections=None, stages=None, *, extra_ns=0, flush=True):
        self.first = index if self.first is None else self.first
        self.last = index
        if ordinal is None:
            self.warmup += 1
        else:
            self.frames += 1
            if self.first_count is None:
                self.first_count = ordinal
            if detections is not None:
                scene = SCENES[0 if detections == 0 else 1 if detections == 1 else 2 if detections <= 4 else 3]
                add_metrics(self.scenes.setdefault(scene, {}),
                            dict(stages, frame=(1, perf_counter_ns() - started + extra_ns)))
        if flush:
            self.maybe_flush()

    def yolo_stages(self, speed, size=1):
        for name in ('preprocess', 'inference', 'postprocess'):
            value = speed.get(name)
            if isinstance(value, (int, float)) and isfinite(value) and value >= 0:
                self.add('yolo_' + name, round(value * size * 1_000_000))

    def yolo_batch(self, size, reason, warmup, elapsed, speed):
        key = f'{"replay" if warmup else "count"}:{size}:{reason}'
        add_metrics(self.yolo, {key: (1, elapsed)})
        self.add('detector', elapsed, 0)
        self.add('yolo', elapsed)
        self.yolo_stages(speed, size)

    def maybe_flush(self):
        now = perf_counter_ns()
        if now - self.window_start >= self.interval_ns:
            self.flush(now)

    def clock_frame(self, index):
        self.counts['clock_frames_read'] += 1
        self.first = index if self.first is None else min(index, self.first)
        self.last = index if self.last is None else max(index, self.last)
        self.maybe_flush()

    def flush(self, now=None):
        now = perf_counter_ns() if now is None else now
        if now <= self.window_start:
            return
        for entry in self.active:
            self.add(entry[0], now - entry[1], 0)
            entry[1] = now
        batches = {}
        if self.reid is not None:
            p = self.reid
            for name in ('crop', 'input', 'session_run', 'output'):
                calls = p['session_calls'] if name == 'session_run' else p['calls'] - (0 if name == 'crop' else p['empty_calls'])
                self.add('reid_' + name, p[name + '_ns'], calls)
            self.counts.update(requested_crops=p['requested_crops'], valid_crops=p['valid_crops'],
                               empty_reid_calls=p['empty_calls'])
            batches = {key: dict(p[key]) for key in ('request_sizes', 'batch_sizes', 'session_batch_sizes')}
            for key, value in p.items():
                if isinstance(value, Counter):
                    value.clear()
                else:
                    p[key] = 0
        read_ahead = None
        if self.read_ahead is not None:
            stages, counts = self.read_ahead.take_stats()
            if stages or counts or self.frames:
                add_metrics(self.stages, stages)
                read_ahead = {key: counts.get(key, 0) for key in READ_AHEAD_COUNTERS}
                read_ahead['applied'] = self.frames
                add_read_ahead(self.total_read_ahead, read_ahead)
        duration = now - self.window_start
        row = dict(phase=self.phase, start_ns=self.window_start-self.started, end_ns=now-self.started,
                   start_utc=self.wall+(self.window_start-self.started)/1e9, end_utc=self.wall+(now-self.started)/1e9,
                   frames=self.frames, warmup_frames=self.warmup, first_frame=self.first, last_frame=self.last,
                   first_count=self.first_count, fps=self.frames*1e9/duration, stages=self.stages,
                   counts=self.counts, scenes=self.scenes, reid_batches=batches)
        if self.yolo:
            row['yolo_batches'] = self.yolo
            add_metrics(self.total_yolo, self.yolo)
        if read_ahead is not None:
            row['read_ahead'] = read_ahead
        add_metrics(self.totals, self.stages)
        add_counts(self.total_counts, self.counts)
        add_groups(self.total_scenes, self.scenes, add_metrics)
        add_groups(self.total_batches, batches, add_counts)
        self.total_frames += self.frames
        self.total_warmup += self.warmup
        self.windows += 1
        self.window_start = now
        self.clear()
        if not self.error:
            try:
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
            except (OSError, ValueError) as error:
                self.error = type(error).__name__
                logging.warning('Archive profile window write failed: %s', self.error)

    def finish(self):
        self.flush()
        total = dict(version=VERSION, windows=self.windows, frames=self.total_frames, warmup_frames=self.total_warmup,
                     stages=self.totals, counts=self.total_counts, scenes=self.total_scenes,
                     reid_batches=self.total_batches, details=self.details, error=self.error)
        if self.total_yolo:
            total['yolo_batches'] = self.total_yolo
        if self.total_read_ahead:
            total['read_ahead'] = self.total_read_ahead
        return total
