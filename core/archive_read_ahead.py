"""Own one decoder thread and reserve at most one future YOLO batch."""
from collections import Counter, deque
from threading import Condition, Thread
from time import perf_counter_ns


DEPTH = 4
PARALLEL_STAGES = ('reader_read', 'video_open_and_seek', 'reader_copy', 'reader_wait_full')
COUNTERS = ('read', 'transferred', 'applied', 'max_depth')


def archive_read_ahead(value, yolo_batch, decoder):
    if type(value) is bool:
        value = int(value)
    if str(value) not in ('0', '1'):
        raise ValueError('ARCHIVE_READ_AHEAD must be 0 or 1')
    enabled = str(value) == '1'
    if enabled and (yolo_batch != 4 or decoder != 'nvdec'):
        raise ValueError('ARCHIVE_READ_AHEAD=1 requires archive NVDEC and ARCHIVE_YOLO_BATCH=4')
    return enabled


def archive_read_ahead_start(value, enabled):
    if value not in ('early', 'inference'):
        raise ValueError('ARCHIVE_READ_AHEAD_START must be early or inference')
    if value == 'inference' and not enabled:
        raise ValueError('ARCHIVE_READ_AHEAD_START=inference requires ARCHIVE_READ_AHEAD=1')
    return value


def align_packet(reader, packet, cursor, resume_pts, align):
    warmup = (packet.media_seconds <= resume_pts + 1e-7 if resume_pts is not None else packet.index < cursor)
    if align and not warmup:
        packet.index = cursor
        reader.index = cursor + 1
        align = False
    return warmup, align


class ReadAhead:
    def __init__(self, factory, stop, cursor, resume_pts, align, *, profiling):
        self.stop = stop
        self.profiling = profiling
        self.condition = Condition()
        self.queue = deque()
        self.depth = 0  # Includes the in-flight read and frames being grouped by the caller.
        self.cancelled = self.finished = self.eof = False
        self.error = None
        self.total_frames = 0
        self.stages = {}
        self.counts = Counter()
        self.thread = Thread(target=self._produce, args=(factory, cursor, resume_pts, align),
                             name='archive-nvdec', daemon=True)
        self.thread.start()

    def _add(self, stage, elapsed):
        calls, ns = self.stages.get(stage, (0, 0))
        self.stages[stage] = (calls + 1, ns + elapsed)

    def call(self, stage, function, *args):
        if not self.profiling:
            return function(*args)
        started = perf_counter_ns()
        try:
            return function(*args)
        finally:
            with self.condition:
                self._add(stage, perf_counter_ns() - started)

    def _produce(self, factory, cursor, resume_pts, align):
        reader = None
        error = None
        try:
            reader = factory()
            reader.cancel_read = lambda: self.cancelled or self.stop.is_set()
            if self.profiling:
                reader.archive_profile = self
            while True:
                with self.condition:
                    if self.depth == DEPTH and not self.cancelled and not self.stop.is_set():
                        started = perf_counter_ns()
                        self.condition.wait_for(lambda: self.depth < DEPTH or self.cancelled or self.stop.is_set())
                        if self.profiling:
                            self._add('reader_wait_full', perf_counter_ns() - started)
                    if self.cancelled or self.stop.is_set():
                        break
                    self.depth += 1
                packet = self.call('reader_read', reader.read)
                warmup = False
                if packet is not None:
                    warmup, align = align_packet(reader, packet, cursor, resume_pts, align)
                    # The synchronous path already copies once. Do it before the next decode.
                    packet.image = self.call('reader_copy', packet.image.copy)
                with self.condition:
                    if packet is not None and self.profiling:
                        self.counts['read'] += 1
                        self.counts['max_depth'] = max(self.counts['max_depth'], self.depth)
                    if self.cancelled or self.stop.is_set() or (packet is None and reader.eof):
                        break
                    self.queue.append((packet, warmup, reader.total_frames))
                    self.condition.notify_all()
        except Exception as exc:
            error = exc
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception as exc:
                    error = error or exc
            with self.condition:
                self.error = error
                self.finished = True
                self.condition.notify_all()

    def take(self):
        waited = 0
        with self.condition:
            if not (self.queue or self.finished or self.cancelled or self.stop.is_set()):
                started = perf_counter_ns()
                while not (self.queue or self.finished or self.cancelled or self.stop.is_set()):
                    self.condition.wait(.1)  # Signal handlers set the event without taking this lock.
                waited = perf_counter_ns() - started
                if self.profiling:
                    self._add('reader_wait_data', waited)
            if self.cancelled or self.stop.is_set():
                return None, False, waited
            if self.queue:
                packet, warmup, self.total_frames = self.queue.popleft()
                if packet is None:
                    self.depth -= 1
                    self.condition.notify_all()
                elif self.profiling:
                    self.counts['transferred'] += 1
                return packet, warmup, waited
            if self.error is not None:
                raise self.error
            self.eof = True
            return None, False, waited

    def consume(self, size):
        with self.condition:
            self.depth -= size
            self.condition.notify_all()

    def take_stats(self):
        with self.condition:
            stages, counts = self.stages, self.counts
            self.stages, self.counts = {}, Counter()
            return stages, counts

    def close(self):
        with self.condition:
            self.cancelled = True
            self.queue.clear()
            self.condition.notify_all()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError('NVDEC did not stop after cancellation; worker must retry the saved checkpoint')
