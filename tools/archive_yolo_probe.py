"""Short, read-only comparison on the same uploaded frames and TensorRT engine."""
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import time


FRAMES = 32
IOU_THRESHOLD = .5
CONF_THRESHOLD = .01
METRICS = (
    'detections_1', 'detections_4', 'matched', 'unmatched_1', 'unmatched_4',
    'class_mismatches', 'confidence_mismatches', 'frames_with_mismatch',
    'iou_sum', 'iou_min', 'confidence_abs_sum', 'confidence_abs_max',
)


def iou(first, second):
    a, b, c, d = first[:4]
    x, y, z, w = second[:4]
    overlap = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
    union = max(0, c-a) * max(0, d-b) + max(0, z-x) * max(0, w-y) - overlap
    return overlap / union if union else 0


def compare_boxes(first, second, stats):
    candidates = sorted(((-iou(left, right), i, j) for i, left in enumerate(first)
                         for j, right in enumerate(second)))
    left_ids, right_ids = set(), set()
    mismatch = False
    for negative, i, j in candidates:
        score = -negative
        if score < IOU_THRESHOLD:
            break
        if i in left_ids or j in right_ids:
            continue
        left_ids.add(i)
        right_ids.add(j)
        delta = abs(first[i][4] - second[j][4])
        different_class = first[i][5] != second[j][5]
        stats['class_mismatches'] += different_class
        stats['confidence_mismatches'] += delta > CONF_THRESHOLD
        stats['iou_sum'] += score
        stats['iou_min'] = min(stats['iou_min'], score)
        stats['confidence_abs_sum'] += delta
        stats['confidence_abs_max'] = max(stats['confidence_abs_max'], delta)
        mismatch |= different_class or delta > CONF_THRESHOLD
    stats['detections_1'] += len(first)
    stats['detections_4'] += len(second)
    stats['matched'] += len(left_ids)
    stats['unmatched_1'] += len(first) - len(left_ids)
    stats['unmatched_4'] += len(second) - len(right_ids)
    stats['frames_with_mismatch'] += mismatch or len(first) != len(left_ids) or len(second) != len(right_ids)


def run_probe(path, start_frame, state):
    import cv2
    from core.detector import PersonDetector
    from core.video_source import open_capture
    from tools.archive_engines import archive_gpu_settings, copy_for_attempt, verify_attempt

    started_at = time.time()
    started = time.perf_counter_ns()
    root, cfg, batch = archive_gpu_settings()
    if batch != 4 or start_frame < 0:
        raise ValueError('The YOLO probe requires ARCHIVE_YOLO_BATCH=4 and a nonnegative start frame')
    stats = dict.fromkeys(METRICS, 0)
    stats['iou_min'] = 1.0
    timing = [0, 0]
    frames = 0
    requested_start = start_frame
    scouted = 0
    with TemporaryDirectory(prefix='.archive-yolo-probe-', dir=Path(state).parent) as scratch:
        scratch = Path(scratch)
        cache = scratch / 'cache'
        generation, before = copy_for_attempt(root, cfg, cache, yolo_batch=4)
        detector = PersonDetector(cfg, detection_only=True, onnx_profile_prefix=scratch / 'yolo-ort',
                                  yolo_cache=cache / 'yolo', yolo_batch=4)
        cap = None
        try:
            cap = open_capture(path, 'nvdec')
            end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for candidate in range(start_frame, start_frame + 8_000, 1_000):
                if end and candidate + FRAMES > end:
                    break
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, candidate):
                    break
                ok, image = cap.read()
                if not ok:
                    break
                scouted += 1
                rows, _ = detector.predict_appearance(image)
                if len(rows[0].boxes):
                    start_frame = candidate
                    break
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                raise ValueError('Probe start frame lies outside the recording')
            for group in range(FRAMES // 4):
                images = []
                for _ in range(4):
                    ok, image = cap.read()
                    if not ok:
                        break
                    images.append(image.copy())
                if len(images) != 4:
                    break
                if len({image.shape for image in images}) != 1:
                    raise ValueError('Probe crossed a change in image dimensions. Choose a different start frame.')

                def single():
                    rows = []
                    for image in images:
                        result, elapsed = detector.predict_appearance(image)
                        rows.extend(result)
                        if group:
                            timing[0] += elapsed
                    return rows

                def grouped():
                    rows, elapsed = detector.predict_appearance(images)
                    if group:
                        timing[1] += elapsed
                    return rows

                if group % 2:
                    together, separately = grouped(), single()
                else:
                    separately, together = single(), grouped()
                for first, second in zip(separately, together):
                    compare_boxes(first.boxes.cpu().numpy().data.tolist(),
                                  second.boxes.cpu().numpy().data.tolist(), stats)
                frames += len(images)
            if frames < 8:
                raise ValueError('Probe needs two complete groups of four frames. Choose an earlier start frame.')
            audit = detector.tensorrt_audit((1, 4))
            verify_attempt(cache, before)
        finally:
            if cap is not None:
                cap.release()
            detector.close()
    return dict(generation=generation['key'], started_at=started_at, finished_at=time.time(),
                duration_ns=time.perf_counter_ns()-started, first_frame=start_frame,
                last_frame=start_frame+frames-1, frames=frames, timed_frames=frames-4,
                requested_start=requested_start, scout_frames=scouted,
                predict_1_ns=timing[0], predict_4_ns=timing[1], detections=stats,
                verified_input_shapes=audit['verified_input_shapes'])


def export_probe(raw):
    numbers = ('job', 'started_at', 'finished_at', 'duration_ns', 'first_frame', 'last_frame',
               'frames', 'timed_frames', 'predict_1_ns', 'predict_4_ns', 'requested_start', 'scout_frames')
    probe = {key: raw[key] for key in numbers}
    stats = {key: raw['detections'][key] for key in METRICS}
    if not all(type(value) in (int, float) and isfinite(value) and value >= 0
               for value in (*probe.values(), *stats.values())):
        raise ValueError('Invalid numeric YOLO probe data')
    shapes = raw['verified_input_shapes']
    if not all(len(shape) == 4 and all(type(value) is int and value > 0 for value in shape) for shape in shapes):
        raise ValueError('Invalid YOLO probe input shape')
    if (probe['frames'] < 8 or probe['timed_frames'] != probe['frames']-4
            or probe['last_frame'] - probe['first_frame'] + 1 != probe['frames']
            or {shape[0] for shape in shapes} != {1, 4}):
        raise ValueError('Incomplete YOLO probe')
    probe.update(generation=raw['generation'], verified_input_shapes=shapes, detections=stats,
                 match_method='greedy one-to-one descending IoU after NMS',
                 iou_threshold=IOU_THRESHOLD, confidence_abs_threshold=CONF_THRESHOLD,
                 first_group_excluded_from_timing=True, alternating_order=True,
                 predict_1_ns_per_frame=probe['predict_1_ns']/probe['timed_frames'],
                 predict_4_ns_per_frame=probe['predict_4_ns']/probe['timed_frames'])
    if not stats['detections_1'] and not stats['detections_4']:
        probe['limitation'] = 'No people detected in the probe; box agreement could not be evaluated.'
    if not stats['matched']:
        stats['iou_min'] = None
    else:
        stats['iou_mean'] = stats['iou_sum']/stats['matched']
        stats['confidence_abs_mean'] = stats['confidence_abs_sum']/stats['matched']
    return probe
