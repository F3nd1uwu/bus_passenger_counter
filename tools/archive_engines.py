"""Prepare and verify the shared TensorRT engines used by archive jobs."""
from dataclasses import replace
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from tools import archive_protocol as protocol
from tools.archive_resources import ProcessLock


class EngineCacheError(RuntimeError):
    pass


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def files(root, *, check_writes=False):
    return {path.relative_to(root).as_posix(): [digest(path), path.stat().st_mtime_ns] if check_writes else digest(path)
            for model in ('yolo', 'reid') for path in sorted((root / model).rglob('*')) if path.is_file()}


def fingerprint(cfg):
    from config.settings import ROOT
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'],
        text=True, timeout=10).strip()
    runtime = sorted((distribution.metadata['Name'], distribution.version)
                     for distribution in metadata.distributions()
                     if distribution.metadata['Name'].lower().startswith(('nvidia-', 'onnxruntime', 'tensorrt', 'ultralytics', 'torch')))
    options = {name: os.environ[name] for name in sorted(os.environ) if name.startswith('ORT_TENSORRT_')}
    inputs = dict(gpu=gpu, runtime=runtime, image_size=cfg.IMAGE_SIZE, detector=cfg.TRACKING_MODE,
                  weights=[digest(cfg.path(name)) for name in (cfg.MODEL_PATH, cfg.REID_MODEL_PATH)],
                  adapter=[digest(ROOT / name) for name in ('core/detector.py', 'core/reid.py', 'core/onnx_runtime.py',
                                                             'tools/archive_engines.py')],
                  options=options)
    if not gpu:
        raise EngineCacheError('TensorRT GPU not found')
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def ready_generation(root, cfg):
    key = fingerprint(cfg)
    directory = root / key
    manifest = protocol.read(directory / 'ready.json')
    expected = manifest.get('files', {})
    if (manifest.get('key') != key or not all(any(name.startswith(model + '/') and name.endswith('.engine')
                                                 for name in expected) for model in ('yolo', 'reid'))
            or files(directory) != expected):
        raise EngineCacheError('TensorRT cache missing or invalid; run python -m tools.archive_engines')
    return directory, manifest


def warm_models(cfg, directory):
    import numpy as np
    from core.detector import PersonDetector
    for model in ('yolo', 'reid'):
        (directory / model).mkdir()
    detector = PersonDetector(cfg, onnx_profile_prefix=directory / 'yolo-ort', yolo_cache=directory / 'yolo',
        reid_options=dict(onnx_backend='tensorrt_fp16', profile_prefix=directory / 'reid-ort',
                          trt_cache=str(directory / 'reid')))
    try:
        detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        return {'yolo': detector.tensorrt_audit(), 'reid': detector.reid.onnx_audit}
    finally:
        detector.close()


def prepare(root, cfg):
    root.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(root / 'warm.lock')
    try:
        try:
            return ready_generation(root, cfg)[1], True
        except EngineCacheError:
            pass
        key = fingerprint(cfg)
        destination = root / key
        started = time.time()
        # A termination can leave an unpublished directory. Remove only our own stages under the lock.
        for path in root.glob('.warm-*'):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
        with tempfile.TemporaryDirectory(prefix='.warm-', dir=root) as work:
            stage = Path(work) / 'generation'
            stage.mkdir()
            providers = warm_models(cfg, stage)
            inventory = files(stage)
            if not all(any(name.startswith(model + '/') and name.endswith('.engine') for name in inventory)
                       for model in ('yolo', 'reid')):
                raise EngineCacheError('TensorRT warmup did not create both engine caches')
            manifest = dict(key=key, files=inventory, providers=providers,
                            started_at=started, warmed_at=time.time(), warmup_seconds=time.time() - started)
            for profile in stage.glob('*-ort_*.json'):
                profile.unlink()
            protocol.write(stage / 'ready.json', manifest)
            if destination.exists():
                # Only an invalid generation for this fingerprint reaches this branch.
                destination.rename(Path(work) / 'invalid')
            stage.rename(destination)
        return manifest, False
    finally:
        lock.close()


def copy_for_attempt(root, cfg, target):
    source, manifest = ready_generation(root, cfg)
    target.mkdir()
    for model in ('yolo', 'reid'):
        shutil.copytree(source / model, target / model)
    before = files(target, check_writes=True)
    if {name: value[0] for name, value in before.items()} != manifest['files']:
        raise EngineCacheError('TensorRT cache changed while copying')
    return manifest, before


def verify_attempt(target, before):
    if files(target, check_writes=True) != before:
        raise EngineCacheError('TensorRT changed the prewarmed cache during execution')


def main():
    from config.profiles import apply_profile, archive_vision_profile
    from config.settings import Settings
    defaults = Settings.from_env()
    root = os.environ.get('ARCHIVE_TENSORRT_CACHE_ROOT')
    if not root or not (defaults.YOLO_TENSORRT_FP16 and defaults.REID_TENSORRT_FP16):
        raise SystemExit('Enable the archive TensorRT Compose layer before warming engines')
    threads = int(os.environ.get('ARCHIVE_THREADS_PER_WORKER', '1'))
    cfg = apply_profile(replace(defaults, ONNX_INFERENCE_BACKEND='cuda', DEVICE='cpu'),
                        archive_vision_profile())
    cfg = replace(cfg, CPU_THREADS=threads, DETECTOR_CPU_THREADS=threads)
    manifest, reused = prepare(Path(root), cfg)
    print(json.dumps(dict(manifest, reused=reused), indent=2))


if __name__ == '__main__':
    main()
