"""Isolated full archive benchmark for the original A2000 recordings."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
from tempfile import mkdtemp
import time


EXPECTED = dict(zip(("CAM_DOOR_01", "CAM_DOOR_02", "CAM_DOOR_03", "CAM_DOOR_04"),
                    (904103, 320718, 359763, 385427)))
TARGET_SECONDS = 3890
IMAGE = "bus-passenger-counter-archive:a2000-tensorrt-fp16"
MAX_ATTEMPTS = 3
OVERLAYS = ("config/settings.py", "core/archive_profile.py", "core/archive_read_ahead.py", "core/yolo_batch.py",
            "core/service.py", "core/detector.py", "core/onnx_runtime.py",
            "core/reid.py", "tools/archive_worker.py", "tools/evaluate_clip.py",
            "tools/archive_tensorrt_ab.py", "tools/archive_full_benchmark.py")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original_inputs(archive):
    with tarfile.open(archive) as bundle, bundle.extractfile("result/inputs.json") as stream:
        rows = json.load(stream)
    if len(rows) != len(EXPECTED) or {row["camera"] for row in rows} != EXPECTED.keys():
        raise ValueError("Expected the four original camera entries in result/inputs.json")
    if (len({row["video"] for row in rows}) != len(EXPECTED)
            or len({row["source_sha256"] for row in rows}) != len(EXPECTED)
            or any(not re.fullmatch(r"/app/uploads/[a-f0-9-]{36}\.mp4", row["video"])
                   or not re.fullmatch(r"[a-f0-9]{64}", row["source_sha256"]) for row in rows)):
        raise ValueError("Invalid source paths or video hashes in the reference archive")
    return rows


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def readonly_mounts(container):
    mounts = json.loads(docker("inspect", "-f", "{{json .Mounts}}", container))
    result = []
    for destination in ("/app/models", "/app/uploads"):
        mount, = [mount for mount in mounts if mount["Destination"] == destination]
        if mount["Type"] not in ("bind", "volume"):
            raise ValueError(f"Unsupported source mount for {destination}")
        source = mount["Name"] if mount["Type"] == "volume" else mount["Source"]
        result.extend(["--mount", f"type={mount['Type']},src={source},dst={destination},readonly"])
    return result


def run_host(archive, cdi):
    rows = original_inputs(archive)
    scheduler = docker("compose", "ps", "-q", "archive_scheduler")
    dispatcher = json.loads(docker("exec", scheduler, "cat", "/app/webstate/dispatcher.json"))
    if (dispatcher["active"] != 0 or dispatcher["capacity"] != 4
            or not 0 <= time.time() - dispatcher["updated"] < 30):
        raise RuntimeError("Wait for a fresh dispatcher status with active=0 and capacity=4")
    mounts = readonly_mounts(scheduler)
    image = docker("image", "inspect", "-f", "{{.Id}}", IMAGE)
    pg_image = docker("image", "inspect", "-f", "{{.Id}}", "postgres:16-alpine")
    out = Path(mkdtemp(prefix="a2000-full-", dir=Path.home()))
    name = out.name
    result, state, cache = (out / item for item in ("result", "state", "cache"))
    for path in (result, state, cache):
        path.mkdir()
        os.chown(path, 10001, 10001)
    print(f"Output directory: {result}", flush=True)
    password = secrets.token_urlsafe(24)
    pg_env = out / "postgres.env"
    pg_env.write_text(f"POSTGRES_USER=benchmark\nPOSTGRES_DB=benchmark\nPOSTGRES_PASSWORD={password}\n")
    worker_env = out / "worker.env"
    volume = f"{name}-postgres"
    pg = f"{name}-db"
    try:
        source = Path(__file__).resolve().parents[1]
        hashes = {}
        for relative in OVERLAYS:
            path = out / Path(relative).name
            shutil.copyfile(source / relative, path)
            path.chmod(0o644)
            hashes[relative] = sha256(path)
            mounts.extend(["--mount", f"type=bind,src={path},dst=/app/{relative},readonly"])
        manifest = out / "inputs.json"
        manifest.write_text(json.dumps(rows, indent=2))
        manifest.chmod(0o644)
        shutil.copyfile(manifest, result / "inputs.json")
        for path in (result, state, cache):
            mounts.extend(["--mount", f"type=bind,src={path},dst=/{path.name}"])
        production = docker("exec", scheduler, "python", "-c",
                            'import os; from config.settings import Settings; print("\\n".join(f"{key}={os.environ[key]}" '
                            'for key in Settings.__dataclass_fields__ if key in os.environ and not key.startswith("DB_")))')
        settings = dict(line.split("=", 1) for line in production.splitlines() if "=" in line)
        settings.update(DB_HOST="postgres", DB_PORT="5432", DB_USER="benchmark", DB_NAME="benchmark", DB_PASS=password,
                        DB_SSLMODE="disable", SOURCE_KIND="file", FRAME_STRIDE="1", VIDEO_START="",
                        VIDEO_DECODE_BACKEND="nvdec", ONNX_INFERENCE_BACKEND="cuda", DEVICE="cpu",
                        CPU_DETECTOR_BACKEND="onnx", DETECTOR_CPU_THREADS="1", YOLO_TENSORRT_FP16="1",
                        REID_TENSORRT_FP16="1", NVIDIA_DRIVER_CAPABILITIES="compute,utility,video",
                        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        worker_env.write_text("".join(f"{key}={value}\n" for key, value in settings.items()), encoding="utf-8")
        (result / "environment.json").write_text(json.dumps(
            dict(image=image, postgres_image=pg_image, postgres_volume=volume, code_sha256=hashes,
                 cpu_limit=6, memory_limit="24g", dispatcher=dispatcher), indent=2))
        with ExitStack() as cleanup:
            docker("network", "create", "--internal", name)
            cleanup.callback(subprocess.run, ["docker", "network", "rm", name], check=False)
            docker("volume", "create", volume)
            docker("run", "-d", "--name", pg, "--network", name, "--network-alias", "postgres",
                   "--env-file", str(pg_env), "--mount", f"type=volume,src={volume},dst=/var/lib/postgresql/data",
                   pg_image)
            cleanup.callback(subprocess.run, ["docker", "rm", "-f", pg], check=False)
            cleanup.callback(save_pg_log, pg, result)
            gpu = ["--device", "nvidia.com/gpu=0"] if cdi else ["--gpus", "all"]
            command = ["docker", "run", "--rm", "--init", "--read-only", "--network", name,
                       "--tmpfs", "/tmp:rw,exec,size=512m,mode=1777", "--cpus", "6", "--memory", "24g", *gpu,
                       "--env-file", str(worker_env), *mounts,
                       "--mount", f"type=bind,src={manifest},dst=/inputs.json,readonly",
                       image, "python", "-m", "tools.archive_full_benchmark", "--inside"]
            with (result / "docker.log").open("wb") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    finally:
        pg_env.unlink(missing_ok=True)
        worker_env.unlink(missing_ok=True)
        bundle = out.with_suffix(".tar.gz")
        with tarfile.open(bundle, "x:gz") as archive_file:
            archive_file.add(result, arcname="result")
        print(f"Archive: {bundle}", flush=True)


def save_pg_log(container, result):
    with (result / "postgres.log").open("wb") as stream:
        subprocess.run(["docker", "logs", container], stdout=stream, stderr=subprocess.STDOUT, check=False)


def start_attempt(row, root, attempt, cache):
    from tools import archive_protocol as protocol

    token = secrets.token_hex(16)
    spec = dict(root=str(root), attempt_dir=str(attempt), token=token, source=row["video"],
                bus=f"BENCH_{row['camera']}", camera=row["camera"], threads=1, profile="test2",
                backend="onnx", inference_backend="cuda", video_decode_backend="nvdec",
                expected_source_sha256=row["source_sha256"], expected_frames=EXPECTED[row["camera"]])
    protocol.write(attempt / "spec.json", spec)
    protocol.write(root / "lease.json", dict(token=token, expires=time.monotonic() + 90))
    env = dict(os.environ, YOLO_TENSORRT_CACHE_DIR=str(cache / row["camera"]),
               REID_TENSORRT_CACHE_DIR=str(cache / f"reid-{row['camera']}"))
    with (attempt / "worker.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, "-m", "tools.archive_worker", "--spec", str(attempt / "spec.json")],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
    return process, token


def run_workers(rows, result, state, cache):
    from tools import archive_protocol as protocol

    work = {row["camera"]: dict(row=row, root=state / row["camera"], number=0) for row in rows}

    def launch(job):
        job["number"] += 1
        job["attempt"] = result / "attempts" / job["row"]["camera"] / str(job["number"])
        job["process"], job["token"] = start_attempt(job["row"], job["root"], job["attempt"], cache)

    started = time.monotonic()
    ends, previous = {}, None
    next_sample = started
    with (result / "progress.jsonl").open("w", encoding="utf-8") as stream:
        try:
            for job in work.values():
                launch(job)
            while True:
                for camera, job in work.items():
                    if camera in ends:
                        continue
                    status = job["process"].poll()
                    if status is None:
                        protocol.write(job["root"] / "lease.json",
                                       dict(token=job["token"], expires=time.monotonic() + 90))
                        continue
                    report = protocol.read(job["attempt"] / "result.json")
                    outcome = report.get("outcome") if status == 0 and report.get("token") == job["token"] else "failed"
                    protocol.write(job["attempt"] / "exit.json", dict(exit_code=status, outcome=outcome))
                    if outcome in ("succeeded", "review") or job["number"] == MAX_ATTEMPTS:
                        ends[camera] = dict(exit_code=status, **dict(report, outcome=outcome), attempts=job["number"])
                    else:
                        launch(job)
                now = time.monotonic()
                if now >= next_sample or len(ends) == len(work):
                    progress = {camera: protocol.read(job["attempt"] / "progress.json")
                                for camera, job in work.items()}
                    active = len(work) - len(ends)
                    counting = sum(camera not in ends and item.get("phase") == "processing"
                                   for camera, item in progress.items())
                    sample = dict(utc=datetime.now(timezone.utc).isoformat(), seconds=now - started,
                                  active_workers=active, counting_workers=counting, cameras=progress)
                    camera = "CAM_DOOR_01"
                    item = progress[camera]
                    if previous and active in (1, 4) and active == previous["active_workers"] and camera not in ends:
                        before = previous["cameras"][camera]
                        if (item.get("phase") == before.get("phase") == "processing"
                                and item.get("token") == before.get("token")
                                and "processed_frame" in item and "processed_frame" in before):
                            interval_seconds = sample["seconds"] - previous["seconds"]
                            frame_delta = item["processed_frame"] - before["processed_frame"]
                            sample["cam01_interval"] = dict(
                                workers=active, from_frame=before["processed_frame"], to_frame=item["processed_frame"],
                                seconds=interval_seconds, fps=frame_delta / interval_seconds)
                    stream.write(json.dumps(sample) + "\n")
                    stream.flush()
                    print(f"{sample['seconds']:.0f}s active={active} counting={counting} CAM_DOOR_01={item.get('processed_frame', 0)}",
                          flush=True)
                    previous = sample
                    next_sample = now + 30
                if len(ends) == len(work):
                    return started, ends
                time.sleep(2)
        finally:
            for job in work.values():
                child = job.get("process")
                if child is not None and child.poll() is None:
                    child.terminate()
                    child.wait()


def verify_delivery(db, state, result, rows, ends):
    from database.local_store import LocalStore

    with db.get_cursor() as cur, (result / "events.csv").open("w", encoding="utf-8", newline="") as stream:
        cur.execute("""SELECT camera_id,bus_id,detected_at,traffic_date,event_type,counted,reason,track_id,
                             identity_id,event_id FROM raw_passenger_events ORDER BY camera_id,detected_at,id""")
        writer = csv.writer(stream)
        writer.writerow([column.name for column in cur.description])
        totals = Counter()
        for event in cur:
            writer.writerow(event)
            if event[5]:
                totals[event[0], event[4]] += 1
    verified = {}
    for row in rows:
        camera = row["camera"]
        root = state / camera
        path = root / "counter.sqlite3"
        if not path.is_file():
            verified[camera] = {"ok": False, "reason": "Checkpoint absent"}
            continue
        store = LocalStore(path)
        try:
            checkpoint, pending = store.load(), store.pending_count()
        finally:
            store.close()
        remote = db.load_checkpoint(checkpoint["source_key"]) if checkpoint else None
        clock = root / "clock.json"
        payload = remote["payload"] if remote else {}
        counts = payload.get("record_totals", {})
        audits = {}
        for attempt in (result / "attempts" / camera).iterdir():
            for model in ("yolo", "reid"):
                audit = attempt / f"{model}-audit.json"
                if audit.exists():
                    audits[model] = json.loads(audit.read_text())
        recipe = root / "recipe.json"
        if recipe.exists():
            shutil.copyfile(recipe, result / f"{camera}-recipe.json")
        clock_data = json.loads(clock.read_text()) if clock.exists() else {}
        ok = (ends[camera]["outcome"] == "succeeded" and remote is not None and pending == 0
              and remote["revision"] == checkpoint["revision"] and payload.get("completed") is True
              and payload.get("next_frame") == payload.get("processed_source_frames") == EXPECTED[camera]
              and clock_data.get("end_frame") == clock_data.get("total_frames") == EXPECTED[camera]
              and clock_data.get("source_sha256") == row["source_sha256"]
              and counts == {"in": totals[camera, "IN"], "out": totals[camera, "OUT"], "complete": True}
              and audits.keys() == {"yolo", "reid"}
              and all(item.get("provider") == "TensorrtExecutionProvider" and item["verified_compute_nodes"] > 0
                      for item in audits.values()))
        verified[camera] = dict(ok=ok, frames=payload.get("processed_source_frames"), cursor=payload.get("next_frame"),
                                source_matches=clock_data.get("source_sha256") == row["source_sha256"],
                                total_frames=clock_data.get("total_frames"), pending=pending,
                                checkpoint_revision=checkpoint["revision"] if checkpoint else None,
                                postgres_revision=remote["revision"] if remote else None,
                                postgres_counts=dict(IN=totals[camera, "IN"], OUT=totals[camera, "OUT"]),
                                clock_sha256=sha256(clock) if clock.exists() else None, providers=audits)
    return verified


def run_inside():
    from importlib.metadata import version
    from config.settings import Settings
    from database.db_client import DatabaseClient
    from tools.archive_protocol import write
    from tools.archive_tensorrt_ab import cache_state, warm_model_caches
    import onnxruntime
    import psycopg2

    rows = json.loads(Path("/inputs.json").read_text())
    result, state, cache = Path("/result"), Path("/state"), Path("/cache")
    cfg = Settings.from_env()
    db = DatabaseClient(cfg.DB_HOST, cfg.DB_PORT, cfg.DB_NAME, cfg.DB_USER, cfg.DB_PASS, cfg.DB_SSLMODE)
    try:
        for attempt in range(60):
            try:
                db.initialize()
                break
            except psycopg2.OperationalError:
                if attempt == 59:
                    raise
                time.sleep(2)
        write(result / "runtime.json", dict(python=sys.version, ort=onnxruntime.__version__,
                                            tensorrt=version("tensorrt-cu13-libs")))
        before = time.monotonic()
        cached = warm_model_caches([dict(row, start=0, clock="") for row in rows], result, cache, warm_pts=True)
        engines = {str(path.relative_to(cache)): sha256(path) for path in sorted(cache.rglob("*.engine"))}
        write(result / "warmup.json", dict(seconds=time.monotonic() - before, engine_sha256=engines))
        vram = result / "vram-mib.txt"
        with vram.open("wb") as log:
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                        "--loop-ms=250"], stdout=log, stderr=subprocess.STDOUT)
        try:
            started, ends = run_workers(rows, result, state, cache)
        finally:
            if monitor.poll() is None:
                monitor.terminate()
                monitor.wait()
        write(result / "outcomes.json", ends)
        verified = verify_delivery(db, state, result, rows, ends)
        final_engines = {str(path.relative_to(cache)): sha256(path) for path in sorted(cache.rglob("*.engine"))}
        samples = [int(line.strip()) for line in vram.read_text().splitlines() if line.strip().isdigit()]
        cache_unchanged = engines == final_engines and all(cache_state(path) == old for path, old in cached.items())
        ok = all(row["ok"] for row in verified.values()) and cache_unchanged
        seconds = max(item.get("confirmed_monotonic", started) for item in ends.values()) - started if ok else None
        write(result / "summary.json", dict(completed=ok, elapsed_seconds=seconds, target_seconds=TARGET_SECONDS,
              target_met=ok and seconds <= TARGET_SECONDS, frames=sum(row.get("frames") or 0 for row in verified.values()),
              cameras=verified, final_engine_sha256=final_engines, engine_cache_unchanged=cache_unchanged,
              sampled_peak_vram_mib=max(samples, default=None), vram_samples=len(samples)))
        if not ok:
            raise RuntimeError("Benchmark verification failed. See summary.json and attempts.")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--cdi", action="store_true")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        run_inside()
    elif args.archive:
        os.umask(0o077)
        run_host(args.archive, args.cdi)
    else:
        parser.error("Provide the original combined A/B archive")


if __name__ == "__main__":
    main()
