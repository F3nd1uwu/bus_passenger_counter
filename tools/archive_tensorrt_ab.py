"""Run paired archive benchmarks in one GPU container."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import mkdtemp
import time


IMAGE = "bus-passenger-counter-archive:a2000-tensorrt-fp16"
PAIR_ORDER = (("cuda", "trt"), ("trt", "cuda"), ("cuda", "trt"))
PROVIDERS = {"cuda": "CUDAExecutionProvider", "trt": "TensorrtExecutionProvider"}
SHIFT_FRAMES = 25
SHIFT_SECONDS = 2
REID_CAMERAS = {"CAM_DOOR_02", "CAM_DOOR_03"}
COMBINED_BACKENDS = {"a": ("cuda", "cuda"), "b": ("trt", "tensorrt_fp16")}
SCALING_CAMERAS = tuple(f"CAM_DOOR_{number:02}" for number in range(1, 5))
SCALING_FRAMES = 5000
SCALING_ORDERS = ((1, 2, 3, 4), (4, 3, 2, 1))
BUSY_ORDERS = ((2, 3, 4), (4, 3, 2))
BUSY_CAMERAS = ("CAM_DOOR_02", "CAM_DOOR_03", "CAM_DOOR_01", "CAM_DOOR_04")
CPU_SAMPLE_SECONDS = 0.5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_manifest(path):
    rows = read_json(path)
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("Manifest must contain four recordings")
    required = {"camera", "video", "clock", "start", "end", "scene"}
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys() <= required | {"source_sha256", "clock_sha256"}:
            raise ValueError("Each recording needs camera, video, clock, start, end and scene")
        for field in ("source_sha256", "clock_sha256"):
            if field in row and not re.fullmatch(r"[a-f0-9]{64}", str(row[field])):
                raise ValueError(f"Invalid {field}")
        for field in ("camera", "video", "clock", "scene"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"{field} must be a non-empty string")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["camera"]):
            raise ValueError(f"Invalid camera label: {row['camera']}")
        if not all(PurePosixPath(row[field]).is_absolute() for field in ("video", "clock")):
            raise ValueError("Video and clock need absolute paths inside the container")
        if any(type(row[key]) is not int for key in ("start", "end")) or not 0 <= row["start"] < row["end"]:
            raise ValueError("Each interval needs integer bounds with 0 <= start < end")
    for field in ("camera", "video", "clock"):
        if len({row[field] for row in rows}) != 4:
            raise ValueError(f"Expected four distinct values for {field}")
    return rows


def normalized_events(events):
    return [json.dumps({k: v for k, v in event.items() if k not in ("event_id", "identity_id")},
                       sort_keys=True) for event in events]


def compare_events(cuda, trt, *, separate_tracks=False):
    def anchor(event):
        return event["frame"] if event["crossing_frame"] is None else event["crossing_frame"]

    def nearest(event, candidates):
        distances = []
        for index, other in enumerate(candidates):
            distance = abs(anchor(other) - anchor(event))
            if other["event_type"] != event["event_type"] or distance > SHIFT_FRAMES:
                continue
            if separate_tracks and event.get("detected_at") and other.get("detected_at"):
                delta = datetime.fromisoformat(other["detected_at"]) - datetime.fromisoformat(event["detected_at"])
                if abs(delta.total_seconds()) > SHIFT_SECONDS:
                    continue
            distances.append((distance, index))
        if distances:
            distance, index = min(distances)
            if sum(d == distance for d, _ in distances) == 1:
                return index
        return None

    left, right = normalized_events(cuda), normalized_events(trt)
    unmatched_cuda = list(map(json.loads, (Counter(left) - Counter(right)).elements()))
    unmatched_trt = list(map(json.loads, (Counter(right) - Counter(left)).elements()))
    track_only = []
    if separate_tracks:
        def without_track(event):
            return json.dumps({key: value for key, value in event.items() if key != "track_id"}, sort_keys=True)

        candidates = defaultdict(deque)
        for index, event in enumerate(unmatched_trt):
            candidates[without_track(event)].append(index)
        paired = set()
        remaining_cuda = []
        for old in unmatched_cuda:
            matches = candidates[without_track(old)]
            if matches:
                index = matches.popleft()
                paired.add(index)
                track_only.append({"cuda": old, "trt": unmatched_trt[index]})
            else:
                remaining_cuda.append(old)
        unmatched_cuda = remaining_cuda
        unmatched_trt = [event for index, event in enumerate(unmatched_trt) if index not in paired]
    matched_cuda, matched_trt = set(), set()
    shifted, changed = [], []
    for i, old in enumerate(unmatched_cuda):
        j = nearest(old, unmatched_trt)
        if j is None or nearest(unmatched_trt[j], unmatched_cuda) != i:
            continue
        new = unmatched_trt[j]
        matched_cuda.add(i)
        matched_trt.add(j)
        delta = anchor(new) - anchor(old)
        emission_delta = new["frame"] - old["frame"]
        differences = {k: [old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys())
                       if old.get(k) != new.get(k)}
        change = {"crossing_or_emission_delta_frames": delta, "emission_delta_frames": emission_delta,
                  "changed_fields": differences, "cuda": old, "trt": new}
        time_shift = separate_tracks and "detected_at" in differences
        if time_shift and old.get("detected_at") and new.get("detected_at"):
            change["crossing_time_delta_ms"] = (
                datetime.fromisoformat(new["detected_at"]) - datetime.fromisoformat(old["detected_at"])
            ).total_seconds() * 1000
        (shifted if delta or emission_delta or time_shift else changed).append(change)
    comparison = {"exact": left == right, "order_only": left != right and Counter(left) == Counter(right),
                  "cuda_count": len(left), "trt_count": len(right), "shifted": shifted, "changed": changed,
                  "missing_from_trt": [event for i, event in enumerate(unmatched_cuda) if i not in matched_cuda],
                  "added_by_trt": [event for i, event in enumerate(unmatched_trt) if i not in matched_trt]}
    if separate_tracks:
        comparison["track_only"] = track_only
    return comparison


def validate_report(path, row, variant, warm, *, profile_reid=False, reid_provider=None, compare_reid=False,
                    warm_pts=False):
    data = read_json(path)
    end = row["start"] if warm else row["end"]
    expected = {"source": row["video"], "clock_map": row["clock"], "start_frame": row["start"],
                "end_frame": end, "last_frame": end, "frames": end - row["start"] + 1,
                "frame_stride": 1, "cpu_threads": 1, "image_size": 640, "confidence": 0.30,
                "model": "models/candidates/person_test2_v2.onnx", "timestamp_basis": "pts" if warm_pts else "camera"}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"{path.name}: expected {key}={value!r}, got {data.get(key)!r}")
    audit = data["yolo_audit"]
    if (audit["provider"] != PROVIDERS[variant] or audit["fp16_enabled"] != (variant == "trt")
            or audit["verified_compute_nodes"] <= 0):
        raise ValueError(f"{path.name}: provider execution was not verified")
    profiles = list(path.parent.glob(f"{path.stem}.ort_*.json"))
    if len(profiles) != 1 or not profiles[0].stat().st_size:
        raise ValueError(f"{path.name}: expected one non-empty ORT profile")
    times = {key: data["mean_ms"][key] for key in ("yolo", "reid", "read")}
    metrics = dict(frames=data["frames"], elapsed_sec=data["elapsed_sec"], steady_fps=audit["steady_fps"],
                   first_prediction_ms=audit["first_prediction_ms"], mean_ms=times,
                   profile=profiles[0].name, provider=audit["provider"], verified_compute_nodes=audit["verified_compute_nodes"])
    if not warm:
        metrics["steady_mean_ms_yolo"] = audit["steady_mean_ms_yolo"]
    if ("reid_profile" in data) != profile_reid:
        raise ValueError(f"{path.name}: unexpected ReID profiling mode")
    if profile_reid:
        metrics["reid_profile"] = data["reid_profile"]
    if reid_provider:
        audit_reid = data["reid_audit"]
        expected_reid = PROVIDERS["trt" if reid_provider == "tensorrt_fp16" else "cuda"]
        profiles_reid = list(path.parent.glob(f"{path.stem}.reid-ort_*.json"))
        if (audit_reid["provider"] != expected_reid or audit_reid["verified_compute_nodes"] <= 0
                or len(profiles_reid) != 1 or not profiles_reid[0].stat().st_size):
            raise ValueError(f"{path.name}: ReID execution was not verified on {expected_reid}")
        metrics["reid_audit"] = dict(audit_reid, profile=profiles_reid[0].name)
    if compare_reid:
        metrics["reid_cosine"] = data["reid_cosine"]
    values = [metrics[key] for key in ("elapsed_sec", "steady_fps", "first_prediction_ms")] + list(times.values())
    if not warm:
        values.append(metrics["steady_mean_ms_yolo"])
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"{path.name}: invalid timing")
    events = data["events"]
    if not isinstance(events, list) or any(
            event.get("camera_id") != row["camera"]
            or type(event.get("frame")) is not int or not row["start"] <= event["frame"] <= end
            or "event_type" not in event or "crossing_frame" not in event for event in events):
        raise ValueError(f"{path.name}: invalid event list")
    return metrics, events


def cpu_stat():
    path = Path("/sys/fs/cgroup/cpu.stat")
    try:
        return {key: int(value) for key, value in (line.split() for line in path.read_text().splitlines())}
    except OSError:
        return {}


def cache_state(path):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.iterdir() if p.is_file()}


def run_workers(rows, limit, launch, records, *, sample=None):
    cameras = [row["camera"] for row in rows]
    if limit < 1 or len(cameras) != len(set(cameras)):
        raise ValueError("Worker limit must be positive and camera jobs must be unique")
    pending = deque(rows)
    active = {}
    peak = 0
    next_sample = 0
    try:
        while pending or active:
            while pending and len(active) < limit:
                row = pending.popleft()
                camera = row["camera"]
                records[camera] = {"started_utc": datetime.now(timezone.utc).isoformat(),
                                   "started_monotonic": time.monotonic()}
                active[camera] = launch(row)
                pid = active[camera].pid
                if type(pid) is int:
                    records[camera]["pid"] = pid
                peak = max(peak, len(active))
            for camera, process in list(active.items()):
                code = process.poll()
                if code is not None:
                    records[camera].update(exit_code=code, finished_monotonic=time.monotonic(),
                                           finished_utc=datetime.now(timezone.utc).isoformat())
                    del active[camera]
            if sample and active and time.monotonic() >= next_sample:
                sample(active)
                next_sample = time.monotonic() + CPU_SAMPLE_SECONDS
            if active and (not pending or len(active) == limit):
                time.sleep(0.01)
    finally:
        for process in active.values():
            if process.poll() is None:
                process.terminate()
        for process in active.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if list(records) != cameras or peak != min(limit, len(rows)):
        raise RuntimeError("Unexpected launch order or peak worker count")
    return peak


def thread_cpu(pid, proc=Path("/proc")):
    threads = {}
    for path in (proc / str(pid) / "task").glob("*/stat"):
        try:
            name, _, tail = path.read_text(errors="replace").rpartition(")")
            fields = tail.split()
            ticks = [int(fields[index]) for index in (11, 12, 19)]
        except (OSError, ValueError, IndexError):
            continue
        threads[f"{path.parent.name}:{ticks[2]}"] = dict(
            name=name.split("(", 1)[1], user_ticks=ticks[0], system_ticks=ticks[1])
    return threads


def interval_cpu(interval, samples, ticks_per_second):
    observed = [sample for sample in samples
                if interval["start_monotonic"] <= sample["monotonic"] <= interval["end_monotonic"]]
    if len(observed) < 2:
        return dict(samples=len(observed), sampled_seconds=0, cpu_stat_delta={}, top_threads={})
    before, after = observed[0], observed[-1]
    deltas = {key: after["cgroup"][key] - before["cgroup"][key]
              for key in before["cgroup"].keys() & after["cgroup"].keys()}
    top = {}
    for camera in interval["frames"]:
        totals = defaultdict(lambda: [0, 0])
        names = {}
        for old, new in zip(observed, observed[1:]):
            left = old["threads"].get(camera, {})
            right = new["threads"].get(camera, {})
            for key in left.keys() & right.keys():
                names[key] = right[key]["name"]
                totals[key][0] += right[key]["user_ticks"] - left[key]["user_ticks"]
                totals[key][1] += right[key]["system_ticks"] - left[key]["system_ticks"]
        top[camera] = [dict(tid=int(key.split(":")[0]), name=names[key], user_seconds=user / ticks_per_second,
                            system_seconds=system / ticks_per_second, cpu_seconds=(user + system) / ticks_per_second)
                       for key, (user, system) in sorted(totals.items(), key=lambda item: (-sum(item[1]), item[0]))[:10]
                       if user + system > 0]
    return dict(samples=len(observed), sampled_seconds=after["monotonic"] - before["monotonic"],
                start_monotonic=before["monotonic"], end_monotonic=after["monotonic"],
                cpu_stat_delta=deltas, top_threads=top)


def full_worker_intervals(frame_times, limit):
    boundaries = sorted({point for frames in frame_times.values() for point in (frames[0], frames[-1])})
    intervals = []
    for start, end in zip(boundaries, boundaries[1:]):
        active = {camera: frames for camera, frames in frame_times.items() if frames[0] <= start < end <= frames[-1]}
        if len(active) == limit:
            counts = {camera: bisect_right(frames, end) - bisect_right(frames, start)
                      for camera, frames in active.items()}
            intervals.append(dict(start_monotonic=start, end_monotonic=end, seconds=end - start,
                                  frames=counts, group_fps=sum(counts.values()) / (end - start)))
    return intervals


def run_group(rows, variant, output, cache, *, warm=False, profile_reid=False, reid_provider=None, compare_reid=False,
              warm_pts=False, worker_limit=None, cache_camera=None, sample_cpu=False):
    output.mkdir()
    print(f"Starting {output.name}", flush=True)
    group_path = output / "group.json"
    group = {"started_utc": datetime.now(timezone.utc).isoformat(), "completed": False,
             "variant": variant, "expected_frames": sum(1 if warm else row["end"] - row["start"] + 1 for row in rows)}
    if reid_provider:
        group["requested_reid_backend"] = reid_provider
    if worker_limit is not None:
        group.update(worker_limit=worker_limit, launch_order=[row["camera"] for row in rows])
    write_json(group_path, group)
    monitor = None
    if reid_provider:
        vram_log = output / "vram-mib.txt"
        with vram_log.open("wb") as stream:
            try:
                monitor = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=250"],
                    stdout=stream, stderr=subprocess.STDOUT)
            except OSError as error:
                stream.write(f"VRAM sampling unavailable: {error}\n".encode())
    before_cpu = cpu_stat()
    group["started_utc"] = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    records = {}
    cpu_samples = []
    ticks_per_second = os.sysconf("SC_CLK_TCK") if sample_cpu else None

    def sample(active):
        cpu_samples.append(dict(monotonic=time.monotonic(), cgroup=cpu_stat(),
                                threads={camera: thread_cpu(process.pid) for camera, process in active.items()}))

    def launch(row):
        camera = row["camera"]
        cache_name = cache_camera or camera
        env = dict(os.environ, CAMERA_ID=camera, YOLO_TENSORRT_FP16=str(int(variant == "trt")),
                   YOLO_TENSORRT_CACHE_DIR=str(cache / cache_name) if variant == "trt" else "")
        command = [sys.executable, "-m", "tools.evaluate_clip", "--profile", "test2",
                   "--source", row["video"], "--clock-map", row["clock"], "--time-source", "pts" if warm_pts else "camera",
                   "--start", str(row["start"]), "--end", str(row["start"] if warm else row["end"]),
                   "--cpu-threads", "1", "--frame-stride", "1", "--compact", "--verify-yolo",
                   "--output", str(output / f"{camera}.json")]
        if warm_pts:
            command.extend(["--video-start", "2026-01-01T00:00:00Z"])
        if profile_reid:
            command.append("--profile-reid")
        if reid_provider:
            command.extend(["--reid-provider", reid_provider])
            env["REID_TENSORRT_CACHE_DIR"] = str(cache / f"reid-{cache_name}")
        if compare_reid:
            command.append("--compare-reid")
        if worker_limit is not None:
            command.append("--frame-timing")
        with (output / f"{camera}.log").open("wb") as log:
            return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)

    try:
        group["peak_worker_count"] = run_workers(
            rows, worker_limit or len(rows), launch, records, sample=sample if sample_cpu else None)
    finally:
        statuses = {camera: record["exit_code"] for camera, record in records.items() if "exit_code" in record}
        seconds = max((record["finished_monotonic"] for record in records.values() if "finished_monotonic" in record),
                      default=time.monotonic()) - next(iter(records.values()), {}).get("started_monotonic", started)
        after_cpu = cpu_stat()
        group.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=seconds, exit_codes=statuses,
                     cpu_stat_before=before_cpu, cpu_stat_after=after_cpu,
                     cpu_stat_delta={k: after_cpu[k] - before_cpu[k] for k in before_cpu.keys() & after_cpu.keys()},
                     workers=records)
        if reid_provider:
            if monitor is not None and monitor.poll() is None:
                monitor.terminate()
                monitor.wait()
            vram_samples = [int(line.strip()) for line in vram_log.read_text().splitlines() if line.strip().isdigit()]
            group["sampled_peak_gpu_memory_mib"] = max(vram_samples, default=None)
            group["gpu_memory_samples"] = len(vram_samples)
        write_json(group_path, group)
        if sample_cpu:
            write_json(output / "cpu-samples.json", dict(ticks_per_second=ticks_per_second, samples=cpu_samples))
    if any(statuses.values()):
        raise RuntimeError(f"{output.name}: failed workers {statuses}. See the camera logs.")
    metrics, events, frame_times = {}, {}, {}
    for row in rows:
        camera = row["camera"]
        metrics[camera], events[camera] = validate_report(
            output / f"{camera}.json", row, variant, warm, profile_reid=profile_reid,
            reid_provider=reid_provider, compare_reid=compare_reid, warm_pts=warm_pts)
        if worker_limit is not None:
            data = read_json(output / f"{camera}.json")
            times = data["frame_finished_monotonic"]
            if (data["frame_index_mismatches"] or len(times) != metrics[camera]["frames"]
                    or any(not math.isfinite(value) for value in times)
                    or any(b < a for a, b in zip(times, times[1:]))):
                raise ValueError(f"{camera}: invalid frame sequence or frame timings")
            frame_times[camera] = times
            metrics[camera]["mean_ms"]["counter"] = data["mean_ms"]["counter"]
            if sample_cpu:
                metrics[camera].update(first_frame_read_seconds=data["first_frame_read_seconds"],
                                       steady_mean_ms=data["steady_mean_ms"])
    if worker_limit is not None:
        group["full_worker_intervals"] = full_worker_intervals(frame_times, worker_limit)
        if sample_cpu:
            for interval in group["full_worker_intervals"]:
                interval["cpu"] = interval_cpu(interval, cpu_samples, ticks_per_second)
    group["cameras"] = metrics
    group["frames"] = sum(row["frames"] for row in metrics.values())
    group["group_fps"] = group["frames"] / seconds
    group["completed"] = True
    write_json(group_path, group)
    print(f"{output.name}: {group['frames']} frames, {seconds:.3f} s", flush=True)
    return group, events


def verify_clocks(rows):
    for row in rows:
        if hashlib.sha256(Path(row["clock"]).read_bytes()).hexdigest() != row["clock_sha256"]:
            raise RuntimeError(f"{row['camera']}: clock map changed during the experiment")


def cache_hashes(cache):
    hashes = {}
    for path in sorted(cache.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.relative_to(cache).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def scaling_events(reference, candidate):
    left, right = normalized_events(reference), normalized_events(candidate)
    return dict(exact=left == right, reference_count=len(left), candidate_count=len(right),
                order_only=left != right and Counter(left) == Counter(right),
                reference_only=[json.loads(event) for event in (Counter(left) - Counter(right)).elements()],
                candidate_only=[json.loads(event) for event in (Counter(right) - Counter(left)).elements()])


def scaling_winner(series, limits=SCALING_ORDERS[0]):
    if len(series) != 2 or any(set(row) != set(limits) for row in series):
        return None
    fastest = min(series[0], key=series[0].get)
    spread = {n: abs(series[0][n] - series[1][n]) for n in series[0]}
    if all(min(row[n] - row[fastest] for row in series) > max(spread[n], spread[fastest])
           for n in spread if n != fastest):
        return fastest
    return None


def measure_scaling(rows, output, cache, *, busy=False):
    warm_model_caches([dict(rows[0], start=0)] if busy else rows[:1], output, cache)
    verify_clocks(rows)
    initial = cache_hashes(cache)
    write_json(output / "warm-cache-sha256.json", initial)
    series = []
    orders = BUSY_ORDERS if busy else SCALING_ORDERS
    baseline_limit = orders[0][0]
    summary = dict(orders=orders, runs=[], winner=None, complete=False, baseline_workers=baseline_limit,
                   frames_per_camera={row["camera"]: row["end"] - row["start"] + 1 for row in rows}
                   if busy else SCALING_FRAMES)
    summary_path = output / "scaling.json"
    events = {}
    for number, order in enumerate(orders, 1):
        timings = {}
        series.append(timings)
        for limit in order:
            name = f"scaling-{number}-n{limit}"
            folder = output / name
            entry = dict(series=number, workers=limit, directory=name, completed=False)
            summary["runs"].append(entry)
            try:
                group, events[number, limit] = run_group(
                    rows, "trt", folder, cache, reid_provider="tensorrt_fp16",
                    worker_limit=limit, cache_camera=rows[0]["camera"], **({"sample_cpu": True} if busy else {}))
                entry.update(wall_seconds=group["wall_seconds"], group_fps=group["group_fps"])
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                entry["error"] = str(error)
                print(f"{name}: {error}", flush=True)
            try:
                current = cache_hashes(cache)
                entry["cache_changes"] = {key: [initial.get(key), current.get(key)]
                                          for key in sorted(initial.keys() | current.keys())
                                          if initial.get(key) != current.get(key)}
                if entry["cache_changes"]:
                    raise RuntimeError(f"{name}: warmed cache changed")
                verify_clocks(rows)
            except (OSError, RuntimeError) as error:
                entry["error"] = str(error)
                if (folder / "group.json").exists():
                    group = read_json(folder / "group.json")
                    group.update(completed=False, error=str(error))
                    write_json(folder / "group.json", group)
                write_json(summary_path, summary)
                raise
            if "error" not in entry:
                entry["completed"] = True
                timings[limit] = entry["wall_seconds"]
            write_json(summary_path, summary)
    for entry in summary["runs"]:
        number, limit = entry["series"], entry["workers"]
        baseline = (number if limit != baseline_limit else 1, baseline_limit)
        candidate = (number, limit)
        if candidate in events and baseline in events:
            entry["baseline_series"] = baseline[0]
            entry["events"] = {camera: scaling_events(reference, events[candidate][camera])
                               for camera, reference in events[baseline].items()}
    summary["complete"] = all(entry["completed"] for entry in summary["runs"])
    summary["all_events_exact"] = (summary["complete"] and
                                   all(event["exact"] for entry in summary["runs"] for event in entry["events"].values()))
    summary["winner"] = scaling_winner(series, orders[0])
    summary["repeat_spread_seconds"] = {limit: abs(series[0][limit] - series[1][limit])
                                        for limit in series[0].keys() & series[1].keys()}
    write_json(summary_path, summary)
    if not summary["complete"]:
        raise RuntimeError("Some scaling groups failed; see scaling.json and per-camera logs")


def measure_reid(rows, output, cache):
    pairs = []
    for number, order in enumerate((("off", "on"), ("on", "off")), 1):
        groups, events = {}, {}
        for mode in order:
            groups[mode], events[mode] = run_group(rows, "cuda", output / f"reid-{number}-{mode}", cache,
                                                   profile_reid=mode == "on")
            verify_clocks(rows)
        comparison = {}
        for row in rows:
            camera = row["camera"]
            off, on = (groups[mode]["cameras"][camera] for mode in ("off", "on"))
            comparison[camera] = {
                "events_exact": normalized_events(events["off"][camera]) == normalized_events(events["on"][camera]),
                "event_counts": {mode: len(events[mode][camera]) for mode in ("off", "on")},
                "steady_time_overhead_pct": (off["steady_fps"] / on["steady_fps"] - 1) * 100,
                "reid_ms_per_frame_delta": on["mean_ms"]["reid"] - off["mean_ms"]["reid"],
            }
        off_seconds, on_seconds = (groups[mode]["wall_seconds"] for mode in ("off", "on"))
        pairs.append({"pair": number, "order": order, "off_seconds": off_seconds, "on_seconds": on_seconds,
                      "wall_overhead_pct": (on_seconds / off_seconds - 1) * 100, "cameras": comparison})
        write_json(output / "reid_comparison.json", {
            "pairs": pairs, "all_events_exact": all(camera["events_exact"] for pair in pairs
                                                   for camera in pair["cameras"].values()),
        })


def warm_model_caches(rows, output, cache, *, warm_pts=False):
    for row in rows:
        camera = row["camera"]
        paths = (cache / camera, cache / f"reid-{camera}")
        for path in paths:
            path.mkdir()
        options = {"warm_pts": True} if warm_pts else {}
        run_group([row], "trt", output / f"warm-{camera}", cache, warm=True, reid_provider="tensorrt_fp16", **options)
        for path in paths:
            if not any(path.glob("*.engine")):
                raise RuntimeError(f"No TensorRT engine cache for {path.name}")
    return {path: cache_state(path) for path in cache.iterdir()}


def compare_reid_providers(rows, output, cache, *, combined=False):
    cached = warm_model_caches(rows, output, cache)
    pairs = []
    backends = COMBINED_BACKENDS if combined else {"a": ("trt", "cuda"), "b": ("trt", "tensorrt_fp16")}
    prefix = "combined" if combined else "osnet"
    if combined:
        baseline, candidate = (dict(zip(("yolo", "reid"), backends[variant])) for variant in ("a", "b"))
    else:
        baseline, candidate = (backends[variant][1] for variant in ("a", "b"))
    for number, order in enumerate((("a", "b"), ("b", "a")), 1):
        groups, events = {}, {}
        for variant in order:
            folder = output / f"{prefix}-{number}-{variant}"
            yolo, reid_provider = backends[variant]
            groups[variant], events[variant] = run_group(
                rows, yolo, folder, cache, profile_reid=True, reid_provider=reid_provider)
            try:
                verify_clocks(rows)
                if any(cache_state(path) != state for path, state in cached.items()):
                    raise RuntimeError(f"{folder.name}: TensorRT cache changed during measurement")
            except (OSError, RuntimeError) as error:
                groups[variant].update(completed=False, error=str(error))
                write_json(folder / "group.json", groups[variant])
                raise
        a, b = (groups[variant]["wall_seconds"] for variant in ("a", "b"))
        pairs.append({"pair": number, "order": order, "a_seconds": a, "b_seconds": b, "speedup_a_over_b": a / b,
                      "events": {row["camera"]: compare_events(events["a"][row["camera"]], events["b"][row["camera"]],
                                                               separate_tracks=combined)
                                 for row in rows}})
        report = {"pairs": pairs, "baseline": baseline, "candidate": candidate, "shift_window_frames": SHIFT_FRAMES}
        if combined:
            report["shift_window_seconds"] = SHIFT_SECONDS
        write_json(output / f"{prefix}_comparison.json", report)
        if not combined and number == 1:
            sample_rows = []
            for row in rows:
                camera_events = events["a"][row["camera"]]
                center = camera_events[0]["frame"] if camera_events else (row["start"] + row["end"]) // 2
                sample_rows.append(dict(row, start=max(row["start"], center - 200),
                                        end=min(row["end"], center + 200)))
            if b >= a:
                break
    if combined:
        return
    similarities = {}
    for row in sample_rows:
        camera = row["camera"]
        cosine, _ = run_group([row], "trt", output / f"cosine-{camera}", cache,
                              reid_provider="tensorrt_fp16", compare_reid=True)
        verify_clocks(rows)
        similarities[camera] = dict(cosine["cameras"][camera]["reid_cosine"], start=row["start"], end=row["end"])
        write_json(output / "cosine.json", similarities)


def run_inside(manifest, output, cache, *, reid=False, reid_fp16=False, combined=False, scaling=False, busy=False):
    rows = load_manifest(manifest)
    if scaling or busy:
        if {row["camera"] for row in rows} != set(SCALING_CAMERAS):
            raise ValueError("Scaling requires CAM_DOOR_01 through CAM_DOOR_04")
        by_camera = {row["camera"]: row for row in rows}
        rows = [by_camera[camera] for camera in (BUSY_CAMERAS if busy else SCALING_CAMERAS)]
        if not busy:
            rows = [dict(row, start=0, end=SCALING_FRAMES - 1) for row in rows]
    if reid or reid_fp16:
        rows = [row for row in rows if row["camera"] in REID_CAMERAS]
        if len(rows) != len(REID_CAMERAS):
            raise ValueError("ReID mode needs CAM_DOOR_02 and CAM_DOOR_03 in the original manifest")
    hashes = set()
    for row in rows:
        raw_clock = Path(row["clock"]).read_bytes()
        clock = json.loads(raw_clock)
        if not Path(row["video"]).is_file() or row["end"] >= clock["end_frame"]:
            raise ValueError(f"{row['camera']}: video missing or interval ends outside the clock map")
        if row.get("source_sha256", clock["source_sha256"]) != clock["source_sha256"]:
            raise ValueError(f"{row['camera']}: clock map belongs to a different source")
        clock_hash = hashlib.sha256(raw_clock).hexdigest()
        if busy:
            if row["clock_sha256"] != clock_hash:
                raise ValueError(f"{row['camera']}: current clock map differs from the web archive")
            with Path(row["video"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["source_sha256"]:
                    raise ValueError(f"{row['camera']}: current video differs from the reference")
        hashes.add(clock["source_sha256"])
        row["source_sha256"] = clock["source_sha256"]
        row["clock_sha256"] = clock_hash
    if len(hashes) != len(rows):
        raise ValueError("The camera clock maps must refer to different video content")
    write_json(output / "inputs.json", rows)
    if busy:
        measure_scaling(rows, output, cache, busy=True)
        return
    if scaling:
        measure_scaling(rows, output, cache)
        return
    if reid_fp16 or combined:
        compare_reid_providers(rows, output, cache, combined=combined)
        return
    if reid:
        measure_reid(rows, output, cache)
        return
    for row in rows:
        camera = row["camera"]
        (cache / camera).mkdir()
        run_group([row], "trt", output / f"warm-{camera}", cache, warm=True)
        if not any((cache / camera).glob("*.engine")):
            raise RuntimeError(f"{camera}: warmup produced no TensorRT engine cache")
    warm_cache = {row["camera"]: cache_state(cache / row["camera"]) for row in rows}

    pairs = []
    for number, order in enumerate(PAIR_ORDER, 1):
        groups, events = {}, {}
        for variant in order:
            folder = output / f"pair-{number}-{variant}"
            groups[variant], events[variant] = run_group(rows, variant, folder, cache)
            verify_clocks(rows)
            if variant == "trt":
                changed = [camera for camera, state in warm_cache.items() if cache_state(cache / camera) != state]
                if changed:
                    raise RuntimeError(f"{folder.name}: TensorRT cache changed during measurement for {changed}")
        comparison = {camera: compare_events(events["cuda"][camera], events["trt"][camera])
                      for camera in events["cuda"]}
        cuda_seconds, trt_seconds = (groups[variant]["wall_seconds"] for variant in ("cuda", "trt"))
        pairs.append({"pair": number, "order": order, "cuda_seconds": cuda_seconds, "trt_seconds": trt_seconds,
                      "speedup_cuda_over_trt": cuda_seconds / trt_seconds, "events": comparison})
        write_json(output / "comparison.json", {"pairs": pairs, "shift_window_frames": SHIFT_FRAMES,
                   "median_speedup": median(pair["speedup_cuda_over_trt"] for pair in pairs),
                   "all_events_exact": all(result["exact"] for pair in pairs for result in pair["events"].values())})


def scaling_manifest(archive):
    with tarfile.open(archive) as bundle, bundle.extractfile("result/inputs.json") as stream:
        reference = {row["camera"]: row["source_sha256"] for row in json.load(stream)}
    if (set(reference) != set(SCALING_CAMERAS) or len(set(reference.values())) != 4
            or any(not re.fullmatch(r"[a-f0-9]{64}", str(value)) for value in reference.values())):
        raise ValueError("Reference archive must identify the four original recordings by hash")
    jobs = json.loads(subprocess.check_output(
        ["docker", "compose", "exec", "-T", "web", "python", "manage_web.py", "shell", "-v", "0", "-c",
         "import json; from web.portal.models import ProcessingJob; print(json.dumps(list("
         "ProcessingJob.objects.filter(status='succeeded').values_list('pk','upload_id',"
         "'camera_id_snapshot','archive_sha256')),default=str))"], text=True))
    rows = []
    for camera in SCALING_CAMERAS:
        matches = [(job, upload) for job, upload, label, digest in jobs
                   if label == camera and digest == reference[camera]]
        if len(matches) != 1:
            raise ValueError(f"{camera}: expected one completed portal recording with SHA-256 {reference[camera]}")
        job, upload = matches[0]
        rows.append(dict(camera=camera, video=f"/app/uploads/{upload}.mp4", clock=f"/app/state/jobs/{job}/clock.json",
                         start=0, end=SCALING_FRAMES - 1, scene="first 5000 source frames",
                         source_sha256=reference[camera]))
    return rows


def busy_manifest(combined_archive, web_archive):
    with tarfile.open(combined_archive) as bundle, bundle.extractfile("result/inputs.json") as stream:
        original = json.load(stream)
    by_camera = {row["camera"]: row for row in original}
    if len(original) != 4 or set(by_camera) != set(BUSY_CAMERAS):
        raise ValueError("Combined archive must contain four distinct camera intervals")
    with tarfile.open(web_archive) as bundle:
        names = {name.removeprefix("./"): name for name in bundle.getnames()}
        with bundle.extractfile(names["jobs.json"]) as stream:
            # Django shell may precede the JSON with its import summary.
            raw = stream.read().decode("utf-8-sig").splitlines()
            start = next((index for index, line in enumerate(raw) if line.lstrip().startswith("[")), None)
            if start is None:
                raise ValueError("No jobs JSON in the web archive")
            jobs = json.loads("\n".join(raw[start:]))
        rows = []
        job_paths = {}
        for camera in BUSY_CAMERAS:
            row = by_camera[camera].copy()
            matches = [job for job in jobs if job["status"] == "succeeded" and job["camera_id_snapshot"] == camera
                       and job["archive_sha256"] == row["source_sha256"]]
            if len(matches) != 1:
                raise ValueError(f"{camera}: expected one completed recording in the web archive")
            job = matches[0]
            job_id, upload = job["id"], job["upload_id"]
            if type(job_id) is not int or job_id < 1 or not re.fullmatch(r"[a-f0-9-]{36}", upload):
                raise ValueError(f"{camera}: invalid web job or upload ID")
            key = f"{job_id}/clock.json"
            row.update(video=f"/app/uploads/{upload}.mp4", clock=f"/app/state/jobs/{key}")
            row.pop("clock_sha256", None)
            job_paths[key] = row
            rows.append(row)
        with bundle.extractfile(names["attempts.tar.gz"]) as stream, tarfile.open(fileobj=stream, mode="r|gz") as attempts:
            for member in attempts:
                key = member.name.removeprefix("./")
                if key in job_paths and member.isfile():
                    row = job_paths[key]
                    raw_clock = attempts.extractfile(member).read()
                    if "clock_sha256" in row or json.loads(raw_clock)["source_sha256"] != row["source_sha256"]:
                        raise ValueError(f"{row['camera']}: inconsistent clock map in the web archive")
                    row["clock_sha256"] = hashlib.sha256(raw_clock).hexdigest()
        if any("clock_sha256" not in row for row in rows):
            raise ValueError("The web archive must contain a clock map for every selected job")
    return rows


def run_host(manifest, cdi, *, reid=False, reid_fp16=False, combined=False, scaling=False, web_archive=None):
    busy = web_archive is not None
    if busy:
        rows = busy_manifest(manifest, web_archive)
    else:
        rows = scaling_manifest(manifest) if scaling and manifest.suffix != ".json" else load_manifest(manifest)
    cid = subprocess.check_output(["docker", "compose", "ps", "-q", "archive_scheduler"], text=True).strip()
    if not cid or "\n" in cid:
        raise ValueError("Run from the Compose directory with one archive_scheduler running")
    dispatcher = json.loads(subprocess.check_output(
        ["docker", "exec", cid, "cat", "/app/webstate/dispatcher.json"], text=True))
    if dispatcher.get("active") != 0 or dispatcher.get("capacity") != 4 or not 0 <= time.time() - dispatcher.get("updated", 0) < 30:
        raise ValueError("Expected a fresh dispatcher status with active=0 and capacity=4")
    prefix = "a2000-osnet-" if reid_fp16 else "a2000-reid-" if reid else "a2000-tensorrt-four-"
    if combined:
        prefix = "a2000-combined-"
    if scaling or busy:
        prefix = "a2000-scaling-busy-" if busy else "a2000-scaling-"
    out = Path(mkdtemp(prefix=prefix, dir=Path.home()))
    result, cache = out / "result", out / "cache"
    for path in (result, cache):
        path.mkdir(mode=0o700)
        os.chown(path, 10001, 10001)
    input_path = out / "manifest.json"
    write_json(input_path, rows)
    input_path.chmod(0o644)
    runner_path = out / "runner.py"
    shutil.copyfile(Path(__file__), runner_path)
    runner_path.chmod(0o644)
    write_json(result / "manifest.json", rows)
    print(f"Output directory: {result}", flush=True)

    gpu = ["--device", "nvidia.com/gpu=0"] if cdi else ["--gpus", "all"]
    settings = ["NVIDIA_DRIVER_CAPABILITIES=compute,utility,video", "ONNX_INFERENCE_BACKEND=cuda",
                "VIDEO_DECODE_BACKEND=nvdec", "DEVICE=cpu", "CPU_DETECTOR_BACKEND=onnx",
                "DETECTOR_CPU_THREADS=1", "SOURCE_KIND=file", "VIDEO_START=",
                "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1"]
    command = ["docker", "run", "--rm", "--init", *gpu, "--network", "none", "--read-only",
               "--tmpfs", "/tmp:rw,exec,size=512m,mode=1777", "--cpus", "6", "--memory", "24g",
               "--volumes-from", f"{cid}:ro", "-v", f"{result}:/result", "-v", f"{cache}:/cache",
               "-v", f"{input_path}:/ab-manifest.json:ro",
               "-v", f"{runner_path}:/ab-runner.py:ro"]
    env_file = out / "settings.env"
    monitor = None
    archive = out.with_suffix(".tar.gz")
    try:
        if reid or reid_fp16 or combined or scaling or busy:
            source = Path(__file__).resolve().parents[1]
            paths = ["core/reid.py", "tools/evaluate_clip.py"]
            if reid_fp16 or combined or scaling or busy:
                paths.extend(["core/detector.py", "core/onnx_runtime.py"])
            for name in paths:
                staged = out / Path(name).name
                shutil.copyfile(source / name, staged)
                staged.chmod(0o644)
                command.extend(["-v", f"{staged}:/app/{name}:ro"])
                if scaling or busy:
                    shutil.copyfile(staged, result / staged.name)
        env_file.write_text(subprocess.check_output(
            ["docker", "exec", cid, "python", "-c",
             'import os; from config.settings import Settings; print("\\n".join(f"{key}={os.environ[key]}" '
             'for key in Settings.__dataclass_fields__ if key in os.environ and not key.startswith("DB_")))'],
            text=True), encoding="utf-8")
        command.extend(["--env-file", str(env_file)])
        for setting in settings:
            command.extend(["-e", setting])
        image_id = subprocess.check_output(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], text=True).strip()
        write_json(result / "environment.json", {"image": IMAGE, "image_id": image_id, "dispatcher": dispatcher,
                   "cpu_limit": 6, "memory_limit": "24g", "worker_threads": 1, "gpu_args": gpu})
        shutil.copyfile(runner_path, result / "runner.py")
        with (result / "gpu-dmon.txt").open("wb") as log:
            try:
                monitor = subprocess.Popen(["nvidia-smi", "dmon", "-s", "um", "-d", "2", "-o", "DT"],
                                           stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, TZ="UTC"))
            except OSError as error:
                log.write(f"dmon unavailable: {error}\n".encode())
        with (result / "docker.log").open("wb") as log:
            command.extend([image_id, "python", "/ab-runner.py", "/ab-manifest.json", "--inside"])
            if reid:
                command.append("--reid")
            if reid_fp16:
                command.append("--reid-fp16")
            if combined:
                command.append("--combined")
            if scaling:
                command.append("--scaling")
            if busy:
                command.append("--scaling-busy")
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    finally:
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            monitor.wait()
        with tarfile.open(archive, "x:gz") as bundle:
            bundle.add(result, arcname="result")
        print(f"Archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Four-camera JSON manifest or reference A/B .tar.gz for scaling")
    parser.add_argument("--cdi", action="store_true", help="Use NVIDIA CDI device nvidia.com/gpu=0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reid", action="store_true", help="Measure the overhead of ONNX ReID profiling on CUDA")
    mode.add_argument("--reid-fp16", action="store_true", help="Compare OSNet CUDA and TensorRT while YOLO uses TensorRT")
    mode.add_argument("--combined", action="store_true", help="Compare both models on CUDA and TensorRT on four cameras")
    mode.add_argument("--scaling", action="store_true", help="Compare 1–4 warmed TensorRT workers on identical first 5000 frames")
    mode.add_argument("--scaling-busy", action="store_true", help="Compare 2–4 warmed TensorRT workers on the combined A/B intervals")
    parser.add_argument("--web-archive", type=Path, help="Web results archive with current uploads and clock maps for --scaling-busy")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.inside and args.scaling_busy != (args.web_archive is not None):
        parser.error("--scaling-busy and --web-archive must be used together")
    if args.inside:
        run_inside(args.manifest, Path("/result"), Path("/cache"), reid=args.reid, reid_fp16=args.reid_fp16,
                   combined=args.combined, scaling=args.scaling, busy=args.scaling_busy)
    else:
        os.umask(0o077)
        run_host(args.manifest, args.cdi, reid=args.reid, reid_fp16=args.reid_fp16, combined=args.combined,
                 scaling=args.scaling, web_archive=args.web_archive)


if __name__ == "__main__":
    main()
