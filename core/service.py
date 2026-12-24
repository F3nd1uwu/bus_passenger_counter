"""Application loop, recovery, graceful shutdown and outbox synchronisation."""
from dataclasses import asdict
from collections import deque
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
from threading import Event
import time
from zoneinfo import ZoneInfo

import cv2
import psycopg2

from core.camera_clock import ClockMap, write_json_atomic
from core.archive_profile import direct
from core.archive_read_ahead import DEPTH, ReadAhead, align_packet, archive_read_ahead, archive_read_ahead_start
from core.counter_engine import PassengerCounterEngine
from core.detector import PersonDetector
from core.preview_player import PreviewPlayer
from core.video_source import VideoSource, parse_start, source_kind
from core.visualization import PreviewWriter, draw_preview
from database.db_client import DatabaseClient
from database.local_store import LocalStore

log = logging.getLogger(__name__)
TRANSIENT_DB_ERRORS = (psycopg2.OperationalError, psycopg2.InterfaceError)


class RecordingTotals:
    """File-wide totals committed with the cursor, independent of daily resets."""
    def __init__(self):
        self.incoming = self.outgoing = 0
        self.complete = True

    def restore(self, payload, cfg, clock_map=None):
        saved = payload.get('record_totals')
        if saved is not None:
            if (not isinstance(saved, dict) or any(type(saved.get(k)) is not int or saved[k] < 0 for k in ('in', 'out'))
                    or type(saved.get('complete')) is not bool):
                raise ValueError('Invalid recording totals in checkpoint')
            self.incoming, self.outgoing, self.complete = saved['in'], saved['out'], saved['complete']
            return
        engine = payload['engine']
        self.incoming, self.outgoing = engine['total_in'], engine['total_out']
        first = clock_map.at(0, 0)[0] if clock_map else parse_start(cfg.VIDEO_START)
        self.complete = engine['day'] in (None, first.astimezone(ZoneInfo(cfg.TIMEZONE)).date().isoformat())

    def add(self, events):
        self.incoming += sum(e.counted and e.event_type == 'IN' for e in events)
        self.outgoing += sum(e.counted and e.event_type == 'OUT' for e in events)

    def snapshot(self):
        return {'in': self.incoming, 'out': self.outgoing, 'complete': self.complete}


def configuration_key(cfg):
    # Fingerprint models as well as thresholds so incompatible state is never reused.
    values = asdict(cfg)
    for key in list(values):
        if key.startswith("DB_") or key in {"STATE_PATH", "SYNC_INTERVAL_SEC", "CHECKPOINT_INTERVAL_SEC", "DEVICE", "CPU_THREADS", "DETECTOR_CPU_THREADS"}:
            del values[key]
    if cfg.CPU_DETECTOR_BACKEND == 'onnx':
        values.pop('CPU_DETECTOR_BACKEND', None)
    if values.get('ONNX_INFERENCE_BACKEND') == 'cpu':
        values.pop('ONNX_INFERENCE_BACKEND')
    if not values.get('YOLO_TENSORRT_FP16'):
        values.pop('YOLO_TENSORRT_FP16', None)
    if not values.get('REID_TENSORRT_FP16'):
        values.pop('REID_TENSORRT_FP16', None)
    if cfg.VIDEO_DECODE_BACKEND == "opencv":
        values.pop("VIDEO_DECODE_BACKEND", None)
    if cfg.TRACKING_MODE == "iou":
        values.pop("TRACKING_MODE", None)
        values.pop("TRACKER_IDENTITY_MIN_SIMILARITY", None)
    if cfg.TRACKING_MODE == "iou" or cfg.TRACKER_DRIFT_THRESHOLD == 0:
        # Disabled guard preserves fingerprints of existing installations.
        values.pop("TRACKER_DRIFT_THRESHOLD", None)
    if cfg.CHILD_MODE == "disabled":
        for key in list(values):
            if key.startswith('CHILD_'):
                values.pop(key)
    if cfg.POSE_ANCHOR == "bbox":
        values.pop("POSE_ANCHOR", None)
        values.pop("POSE_ANCHOR_CONFIDENCE", None)
    if cfg.FRAME_STRIDE == 1:
        values.pop("FRAME_STRIDE", None)
    if cfg.TIME_SOURCE == "pts":
        for key in list(values):
            if key == "TIME_SOURCE" or key.startswith("CLOCK_"):
                values.pop(key)
    else:
        values.pop("VIDEO_START", None)
        if not cfg.CLOCK_MAP_PATH:
            raise ValueError("Camera time requires CLOCK_MAP_PATH / --clock-map")
        clock_payload = json.loads(cfg.path(cfg.CLOCK_MAP_PATH).read_text(encoding='utf-8'))
        semantic_clock = {name: clock_payload.get(name) for name in
                          ('source_sha256', 'model_sha256', 'timezone', 'roi', 'end_frame')}
        semantic_clock['segments'] = [{name: segment.get(name) for name in
                                      ('frame', 'pts', 'offset', 'excluded_transition_start', 'excluded_start_pts', 'reviewed')}
                                     for segment in clock_payload['segments']]
        for original, semantic in zip(clock_payload['segments'], semantic_clock['segments']):
            if 'clock_floor' in original:
                semantic['clock_floor'] = original['clock_floor']
        if 'clock_policy' in clock_payload:
            semantic_clock['clock_policy'] = clock_payload['clock_policy']
        values['CLOCK_MAP_PATH'] = hashlib.sha256(json.dumps(semantic_clock, sort_keys=True).encode()).hexdigest()
        values['VIDEO_SOURCE'] = clock_payload['source_sha256']
        values['SOURCE_KIND'] = 'file'
    model_names = ["MODEL_PATH", "REID_MODEL_PATH", "TRACKER_PATH"]
    if cfg.TIME_SOURCE == "camera":
        model_names.append("CLOCK_MODEL_PATH")
    if cfg.CHILD_MODE == "model":
        model_names.append('CHILD_MODEL_PATH')
    if cfg.STAFF_MODE == "model":
        model_names.append("VEST_MODEL_PATH")
    else:
        values.pop("VEST_MODEL_PATH", None)
        values.pop("STAFF_DECISION_DELAY_SEC", None)
    for name in model_names:
        path = cfg.path(getattr(cfg, name))
        with path.open("rb") as stream:
            values[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if source_kind(cfg.VIDEO_SOURCE, cfg.SOURCE_KIND) == "file":
        path = cfg.path(cfg.VIDEO_SOURCE).resolve()
        stat = path.stat()
        values["file"] = [clock_payload["source_sha256"]] if cfg.TIME_SOURCE == "camera" else [str(path), stat.st_size, stat.st_mtime_ns]
    # Persist only the fingerprint, not the full source configuration.
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def synchronize(store, db):
    while True:
        events = store.pending()
        # A remote checkpoint must never get ahead of its delivered events.
        finished = store.pending_count() <= len(events)
        checkpoint = None
        header = store.checkpoint_header()
        if finished:
            if header is not None and (events or not store.is_synchronized(db, header)):
                checkpoint = store.load_for_delivery()
        if not events and checkpoint is None:
            return
        db.deliver([dict(event, source_key=header['source_key']) for event in events] if header else events, checkpoint)
        store.acknowledge(events)
        if checkpoint is not None:
            store.mark_synchronized(db, checkpoint)
        if finished:
            return


def batched_packets(reader, detector, stop, measure, profile, cursor, resume_pts, align, max_frames, *,
                    read_ahead=False, read_ahead_start='early'):
    pending = []
    counted = 0

    def infer(reason):
        size = len(pending)
        if stop.is_set() or not size:
            return
        def grant():
            reader.consume(size)
            if profile:
                profile.counts.update(reader_grants=1, reader_granted_frames=size)

        def begin_session():
            if read_ahead_start == 'inference':
                if stop.is_set():
                    raise InterruptedError('Archive stopped before YOLO inference')
                grant()
            if profile:
                profile.counts.update(yolo_session_runs=1, yolo_session_frames=size)

        if read_ahead and read_ahead_start == 'early':
            grant()
        options = {'before_run': begin_session} if read_ahead and (profile or read_ahead_start == 'inference') else {}
        results, elapsed = detector.predict_appearance([entry[0].image for entry in pending], **options)
        if profile:
            profile.yolo_batch(size, reason, pending[0][1], elapsed, results[0].speed)
        if stop.is_set():
            pending.clear()
            return
        per_frame, remainder = divmod(elapsed, size)
        for index, ((packet, warmup, read_ns), result) in enumerate(zip(pending, results)):
            yield packet, warmup, result, per_frame + (index < remainder), read_ns, index == size - 1
        pending.clear()

    while not stop.is_set():
        if read_ahead:
            packet, warmup, read_ns = reader.take()
        else:
            started = time.perf_counter_ns() if profile else 0
            packet = measure('reader_read', reader.read)
            if packet is not None:
                warmup, align = align_packet(reader, packet, cursor, resume_pts, align)
                # A decoder may reuse its host buffer on the very next read.
                packet.image = packet.image.copy()
            read_ns = time.perf_counter_ns() - started if profile else 0
        if packet is None:
            yield from infer('eof' if reader.eof else 'read_gap')
            yield None
            if reader.eof:
                return
            continue
        if pending:
            if warmup != pending[0][1]:
                yield from infer('resume')
            elif packet.discontinuity or packet.time_discontinuity:
                yield from infer('reset')
            elif packet.image.shape != pending[0][0].image.shape:
                yield from infer('shape')
        pending.append((packet, warmup, read_ns))
        counted += not warmup
        if len(pending) == DEPTH:
            yield from infer('full')
        if max_frames is not None and counted >= max_frames:
            yield from infer('limit')
            return


def run(cfg, *, preview=False, detection_only=False, output=None, show=False,
        max_frames=None, start_frame=0, on_progress=None, onnx_audit_dir=None, onnx_cache_root=None,
        onnx_cache_guard=None, on_first_frame=None, profile=None, yolo_batch=1, read_ahead=False, read_ahead_start='early'):
    cfg.validate()
    read_ahead = archive_read_ahead(read_ahead, yolo_batch, cfg.VIDEO_DECODE_BACKEND)
    read_ahead_start = archive_read_ahead_start(read_ahead_start, read_ahead)
    if yolo_batch not in (1, 4) or (yolo_batch == 4 and (
            preview or detection_only or not onnx_cache_guard or not cfg.REID_TENSORRT_FP16
            or not cfg.YOLO_TENSORRT_FP16 or cfg.TRACKING_MODE != 'appearance'
            or cfg.FRAME_STRIDE != 1 or cfg.VIDEO_DECODE_BACKEND != 'nvdec')):
        raise ValueError('YOLO batch 4 requires an archive appearance job with NVDEC, FRAME_STRIDE=1 and verified TensorRT caches')
    measure = profile.call if profile else direct
    if profile:
        profile.count_started = time.perf_counter_ns()
        profile.details['resume_count'] = 0
    if detection_only and not preview:
        raise ValueError("Detection-only mode is available only in the preview module")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max-frames must be positive")
    if start_frame < 0 or (start_frame and not preview):
        raise ValueError("start-frame is available only in preview and must be nonnegative")
    kind = source_kind(cfg.VIDEO_SOURCE, cfg.SOURCE_KIND)
    if not cfg.path(cfg.VIDEO_SOURCE).is_file():
        raise ValueError("Local video file does not exist")
    if cfg.TIME_SOURCE == "pts" and not cfg.VIDEO_START:
        raise ValueError("Set VIDEO_START / --video-start to the recording start time including timezone")
    if output and kind == "file" and cfg.path(cfg.VIDEO_SOURCE).resolve() == cfg.path(output).resolve():
        raise ValueError("Preview output must differ from the input video")
    clock_map = None
    if cfg.TIME_SOURCE == "camera":
        if not cfg.CLOCK_MAP_PATH:
            raise ValueError("Build camera time first with tools.build_clock_map and supply --clock-map")
        clock_map = measure('clock_validate', ClockMap.load, cfg.path(cfg.CLOCK_MAP_PATH), cfg,
                            **({'profile': profile} if profile else {}))
    options = {}
    if yolo_batch == 4:
        options['yolo_batch'] = yolo_batch
    audit_yolo = False
    if cfg.REID_TENSORRT_FP16:
        if onnx_audit_dir is None or detection_only:
            raise ValueError("TensorRT ReID counting requires an ONNX audit directory")
        audit_dir = Path(onnx_audit_dir)
        reid_cache = os.getenv("REID_TENSORRT_CACHE_DIR")
        if (onnx_cache_guard or not reid_cache) and onnx_cache_root is not None:
            reid_cache = str(Path(onnx_cache_root) / "reid")
            Path(reid_cache).mkdir(parents=True, exist_ok=True)
        options["reid_options"] = dict(onnx_backend="tensorrt_fp16", profile_prefix=audit_dir / "reid-ort",
                                       trt_cache=reid_cache)
        audit_yolo = bool(cfg.YOLO_TENSORRT_FP16)
        if audit_yolo:
            options["onnx_profile_prefix"] = audit_dir / "yolo-ort"
            if (onnx_cache_guard or not os.getenv("YOLO_TENSORRT_CACHE_DIR")) and onnx_cache_root is not None:
                yolo_cache = Path(onnx_cache_root) / "yolo"
                yolo_cache.mkdir(parents=True, exist_ok=True)
                options["yolo_cache"] = yolo_cache
    detector = measure('model_load', PersonDetector, cfg, detection_only=detection_only, **options)
    if profile:
        detector.archive_profile = profile
        if detector.reid is not None and detector.reid.session is not None:
            profile.reid = detector.reid.enable_onnx_profile()
    if cfg.REID_TENSORRT_FP16:
        write_json_atomic(audit_dir / "reid-audit.json", detector.reid.onnx_audit)
    if not detection_only and cfg.STAFF_MODE == "disabled":
        log.warning("STAFF_MODE=disabled: staff are counted as passengers until the vest model is configured")
    if not detection_only and cfg.CHILD_MODE == "model":
        log.warning("Experimental child filter enabled: visual age is approximate; unknown passengers count")
    engine = None if detection_only else measure('counter_setup', PassengerCounterEngine, cfg)
    store = db = reader = writer = None
    reader_closed = False
    stop = Event()
    previous_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, lambda *_: stop.set())
    processed = 0
    prior_processed = 0
    completed = False
    next_frame = start_frame
    source_key = None
    ready_to_sync = False
    player = None
    preview_packet = None
    segment_start = start_frame
    frame_times = deque(maxlen=30)
    buffered_events = []
    last_media_seconds = resume_media_seconds = None
    align_resume_cursor = False
    record_totals = RecordingTotals()
    try:
        start = parse_start(cfg.VIDEO_START) if cfg.TIME_SOURCE == "pts" else None
        if not preview:
            source_key = measure('configuration_key', configuration_key, cfg)
            store = measure('checkpoint_lookup', LocalStore, cfg.path(cfg.STATE_PATH))
            db = DatabaseClient(cfg.DB_HOST, cfg.DB_PORT, cfg.DB_NAME, cfg.DB_USER, cfg.DB_PASS, cfg.DB_SSLMODE)
            saved = measure('checkpoint_lookup', store.load)
            if saved and saved["source_key"] != source_key:
                raise ValueError("Configuration/source changed; use a separate STATE_PATH or restore the matching configuration")
            # Without local state, check the remote checkpoint before counting anything.
            try:
                remote = measure('checkpoint_lookup', db.load_checkpoint, source_key)
            except TRANSIENT_DB_ERRORS:
                if saved is None:
                    raise
                remote = None
                log.warning("PostgreSQL unavailable at startup; using durable local state")
            if remote and (saved is None or remote["revision"] > saved["revision"]):
                if store.pending_count():
                    raise RuntimeError("Remote checkpoint is newer than local state with pending events; restore a consistent backup")
                measure('store_save', store.save, source_key, remote["payload"], revision=remote["revision"])
                saved = measure('checkpoint_lookup', store.load)
            ready_to_sync = True
            if saved:
                if cfg.REID_TENSORRT_FP16:
                    prior_processed = saved["payload"]["processed_source_frames"]
                measure('restore', record_totals.restore, saved['payload'], cfg, clock_map)
                engine = measure('restore', PassengerCounterEngine, cfg, saved["payload"]["engine"])
                next_frame = saved["payload"]["next_frame"] if kind == "file" else 0
                if profile:
                    profile.details['resume_count'] = saved["payload"].get("processed_source_frames", next_frame)
                if saved["payload"].get("completed"):
                    measure('synchronize', synchronize, store, db)
                    if on_progress:
                        on_progress(dict(processed_frame=next_frame, total_frames=next_frame,
                                         counted_in=record_totals.incoming, counted_out=record_totals.outgoing,
                                         totals_complete=record_totals.complete, processing_fps=0))
                    log.info("Recording already completed; pending events delivered")
                    return {"frames": 0, "in": engine.total_in, "out": engine.total_out}
                resume_media_seconds = saved['payload'].get('last_media_seconds')
                if resume_media_seconds is None and engine.last_timestamp is not None:
                    if cfg.TIME_SOURCE == 'pts':
                        resume_media_seconds = engine.last_timestamp - start.timestamp()
                    else:
                        for i, segment in enumerate(clock_map.segments):
                            media = engine.last_timestamp - segment['offset']
                            lo = clock_map.pts_starts[i]
                            hi = clock_map.pts_starts[i + 1] if i + 1 < len(clock_map.segments) else float('inf')
                            if lo <= media < hi:
                                resume_media_seconds = media
                                break
                if resume_media_seconds is not None:
                    if not isinstance(resume_media_seconds, (int, float)) or not math.isfinite(resume_media_seconds) or resume_media_seconds < 0:
                        raise ValueError('Invalid saved media cursor; restore a consistent checkpoint')
                    last_media_seconds = resume_media_seconds
                    align_resume_cursor = True
                log.info("Restored checkpoint revision %s; queued events %s", saved["revision"], store.pending_count())
        resume_at = max(0, next_frame - cfg.REPLAY_FRAMES) if kind == "file" and not preview else next_frame
        if read_ahead:
            if profile:
                profile.switch('count')
            reader = ReadAhead(lambda: VideoSource(cfg, start=start, resume_frame=resume_at, stop=stop, clock_map=clock_map),
                               stop, next_frame, resume_media_seconds, align_resume_cursor, profiling=profile is not None)
            if profile:
                profile.read_ahead = reader
        else:
            reader = VideoSource(cfg, start=start, resume_frame=resume_at, stop=stop, clock_map=clock_map)
            if profile:
                reader.archive_profile = profile
                profile.switch('count')
        packets = (batched_packets(reader, detector, stop, measure, profile, next_frame,
                                   resume_media_seconds, align_resume_cursor, max_frames,
                                   read_ahead=read_ahead, read_ahead_start=read_ahead_start) if yolo_batch == 4 else None)
        last_sync = -float("inf")
        last_checkpoint = -float("inf")
        loop_started = time.monotonic()
        last_progress = loop_started
        while not stop.is_set():
            if player:
                while player.paused and player.seek_request is None and not stop.is_set():
                    if player.poll():
                        stop.set()
                if stop.is_set():
                    break
                target = player.take_seek()
                if target is not None:
                    segment_start = reader.seek(target)
                    detector.reset()
                    if engine is not None:
                        engine = PassengerCounterEngine(cfg)
                    frame_times.clear()
                    log.info("Preview seek to frame %s; preview counts and tracking reset", segment_start)
            frame_started = time.perf_counter()
            frame_ns = time.perf_counter_ns() if profile else None
            if store is not None and time.monotonic() - last_sync >= cfg.SYNC_INTERVAL_SEC:
                try:
                    measure('synchronize', synchronize, store, db)
                except TRANSIENT_DB_ERRORS:
                    log.warning("PostgreSQL unavailable; durable queued events: %s", store.pending_count())
                last_sync = time.monotonic()
            if packets is None:
                packet = measure('reader_read', reader.read) if profile else reader.read()
            else:
                packet = prepared = result = None
                prepared = next(packets, None)
                packet = prepared[0] if prepared else None
                if stop.is_set():
                    break
            if packet is None:
                if reader.eof:
                    if preview and engine:
                        engine.observe_children(getattr(detector, 'finish_children', lambda: [])())
                        final_events = engine.finish()
                        for event in final_events:
                            log.info("%s track=%s counted=%s reason=%s (preview EOF)",
                                     event.event_type, event.track_id, event.counted, event.reason)
                        if player and preview_packet is not None:
                            image = draw_preview(preview_packet.image, detections, cfg, engine,
                                                 final_events, metrics=metrics)
                            player.present(image, preview_packet.index)
                    if player and kind == "file":
                        player.mark_end()
                        continue
                    completed = True
                    break
                continue
            if packets is not None:
                _, warmup, result, yolo_ns, read_ns, end_batch = prepared
                if profile:
                    frame_ns = time.perf_counter_ns()
            else:
                warmup = not preview and (packet.media_seconds <= resume_media_seconds + 1e-7
                                          if resume_media_seconds is not None else packet.index < next_frame)
            if packets is None and align_resume_cursor and not warmup:
                # MP4 random seeks may report a frame index a few frames off.
                # Decode through the saved PTS, then restore the logical cursor.
                packet.index = next_frame + (-next_frame % cfg.FRAME_STRIDE)
                reader.index = packet.index + 1
                align_resume_cursor = False
            reset_events = []
            if packet.discontinuity or packet.time_discontinuity:
                detector.reset()
                if engine and not warmup and (preview or packet.time_discontinuity):
                    reset_events = engine.reset_tracking()
            if packets is None:
                detections = measure('detector', detector.detect, packet.image) if profile else detector.detect(packet.image)
            else:
                detections = measure('detector', detector.apply_appearance, packet.image, result, yolo_ns, shared=True)
            if audit_yolo:
                evidence = (detector.tensorrt_audit((detector.expected_batch,)) if packets is not None
                            else detector.tensorrt_audit())
                write_json_atomic(audit_dir / "yolo-audit.json", evidence)
                if onnx_cache_guard:
                    measure('cache_verify', onnx_cache_guard)
                audit_yolo = False
            if warmup:
                if profile:
                    profile.frame(packet.index, None, frame_ns, **({'flush': end_batch} if packets is not None else {}))
                continue
            children = getattr(detector, 'child_observations', ())
            if engine and profile:
                events = reset_events + measure('engine_update', engine.update, packet.image, detections, packet.timestamp,
                                                child_observations=children)
            else:
                events = reset_events + (engine.update(packet.image, detections, packet.timestamp,
                                                        child_observations=children) if engine else [])
            record_totals.add(events)
            if profile and processed in (0, 999):
                milestone = 'first_frame_ns' if processed == 0 else 'first_1000_frames_ns'
                profile.details[milestone] = time.perf_counter_ns() - profile.count_started
            if on_first_frame is not None and processed == 0:
                on_first_frame(packet.index)
            next_frame = packet.index + 1
            last_media_seconds = packet.media_seconds
            if store:
                buffered_events.extend(events)
            if store and (time.monotonic() - last_checkpoint >= cfg.CHECKPOINT_INTERVAL_SEC or len(buffered_events) >= 500):
                counters = {"processed_source_frames": prior_processed + processed + 1} if cfg.REID_TENSORRT_FP16 else {}
                measure('store_save', store.save, source_key, {"bus_id": cfg.BUS_ID, "camera_id": cfg.CAMERA_ID,
                                        "engine": measure('snapshot', engine.snapshot), "next_frame": next_frame,
                                        "completed": False, "last_media_seconds": last_media_seconds,
                                        "record_totals": record_totals.snapshot(), **counters}, buffered_events)
                buffered_events.clear()
                last_checkpoint = time.monotonic()
            for event in events:
                log.info("%s track=%s counted=%s reason=%s", event.event_type, event.track_id,
                         event.counted, event.reason)
            if preview:
                preview_packet = packet
                elapsed = sum(frame_times)
                metrics = {"processing_fps": len(frame_times) / elapsed if elapsed else None,
                           "source_fps": reader.fps, "frame_index": packet.index,
                           "media_seconds": packet.media_seconds,
                           "segment_start": segment_start}
                image = draw_preview(packet.image, detections, cfg, engine, events, metrics=metrics)
                if output:
                    if writer is None:
                        height, width = image.shape[:2]
                        writer = PreviewWriter(cfg.path(output), reader.fps / cfg.FRAME_STRIDE, (width, height))
                    writer.write(image)
                if show:
                    if player is None:
                        player = PreviewPlayer(reader.fps, reader.total_frames, seekable=kind == "file")
                    player.present(image, packet.index)
            frame_times.append(max(1e-9, time.perf_counter() - frame_started))
            if player and player.poll():
                stop.set()
            processed += 1
            if profile:
                scene = detector.frame_profile or (None, None)
                estimate = dict(extra_ns=read_ns + yolo_ns, flush=end_batch) if packets is not None else {}
                profile.frame(packet.index, profile.details['resume_count'] + processed - 1, frame_ns, *scene, **estimate)
            if on_progress and time.monotonic() - last_progress >= 5:
                on_progress(dict(processed_frame=next_frame, total_frames=reader.total_frames,
                                 counted_in=record_totals.incoming, counted_out=record_totals.outgoing,
                                 totals_complete=record_totals.complete,
                                 processing_fps=processed / max(1e-9, time.monotonic() - loop_started)))
                last_progress = time.monotonic()
            if processed % 1000 == 0:
                log.info("Processed %s frames; IN=%s OUT=%s; %.2f FPS; source_frame=%s time=%s (%s)", processed,
                         engine.total_in if engine else "disabled", engine.total_out if engine else "disabled",
                         processed / max(1e-9, time.monotonic() - loop_started), packet.index,
                         packet.timestamp.isoformat(), cfg.TIME_SOURCE)
            if max_frames is not None and processed >= max_frames:
                break
        if read_ahead:
            reader_closed = True
            measure('cleanup', reader.close)
        if profile:
            profile.switch('finalize')
        if engine:
            engine.observe_children(getattr(detector, 'finish_children', lambda: [])())
        if store:
            if onnx_cache_guard and not audit_yolo:
                measure('cache_verify', onnx_cache_guard)
            unresolved = measure('finalize', engine.finish) if completed else []
            record_totals.add(unresolved)
            counters = {"processed_source_frames": prior_processed + processed} if cfg.REID_TENSORRT_FP16 else {}
            measure('store_save', store.save, source_key, {"bus_id": cfg.BUS_ID, "camera_id": cfg.CAMERA_ID,
                                    "engine": measure('snapshot', engine.snapshot), "next_frame": next_frame,
                                    "completed": completed, "last_media_seconds": last_media_seconds,
                                    "record_totals": record_totals.snapshot(), **counters}, buffered_events + unresolved)
        elif preview and engine:
            # A preview stopped by max-frames/Q has no persistent checkpoint.
            # Resolve ready delayed crossings before returning its final totals.
            for event in engine.finish():
                log.info("%s track=%s counted=%s reason=%s (preview end)",
                         event.event_type, event.track_id, event.counted, event.reason)
        if on_progress:
            on_progress(dict(processed_frame=next_frame, total_frames=reader.total_frames,
                             counted_in=record_totals.incoming, counted_out=record_totals.outgoing,
                             totals_complete=record_totals.complete,
                             processing_fps=processed / max(1e-9, time.monotonic() - loop_started)))
        return {"frames": processed, "in": engine.total_in if engine else None,
                "out": engine.total_out if engine else None}
    finally:
        # Never persist mutated in-memory state here: an earlier failed local commit
        # must leave the last consistent checkpoint + events intact.
        try:
            measure('cleanup', getattr(detector, 'close', lambda: None))
            if reader and not reader_closed:
                measure('cleanup', reader.close)
            if writer:
                writer.close()
            if show:
                cv2.destroyAllWindows()
            if store and db and ready_to_sync:
                try:
                    measure('synchronize', synchronize, store, db)
                except TRANSIENT_DB_ERRORS:
                    log.warning("Shutdown with %s durable queued events; replay on next start", store.pending_count())
        finally:
            if db:
                db.close()
            if store:
                store.close()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
