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
from core.yolo_batch import archive_yolo_batch, validate_archive_batch


# The batch-1 graph adapter and OSNet session are cache-compatible with d46c51f.
BATCH_ONE_DETECTOR = '334bed7b6945a1bee0ea6906a0e0d4f0a9c60ab03c79b8a7095bb9e946aea05b'
BATCH_ONE_WARMER = 'becd31ea692e60f4531569b30b5a37c445a04f4197038c4e774db9288842ee3e'
# The read-ahead callback changes host scheduling only. Keep the 7845414 engine identity.
BATCH_FOUR_ADAPTER = 'ecfd7fc1555edc541440c6dd3dfc87224fc14256de1821309c48ab7bb8e7f2e7'
BATCH_FOUR_DETECTOR = 'b392b7a68c2bb1f8a3b7ba64f46a6bc28971aafaf43849e012e01d6f90892f6c'


class EngineCacheError(RuntimeError):
    pass


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def files(root, *, check_writes=False):
    return {path.relative_to(root).as_posix(): [digest(path), path.stat().st_mtime_ns] if check_writes else digest(path)
            for model in ('yolo', 'reid') for path in sorted((root / model).rglob('*')) if path.is_file()}


def fingerprint(cfg, yolo_batch=1):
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
                  adapter=[BATCH_ONE_DETECTOR, digest(ROOT / 'core/reid.py'), digest(ROOT / 'core/onnx_runtime.py'),
                           BATCH_ONE_WARMER],
                  options=options)
    if yolo_batch == 4:
        inputs['yolo_batch'] = [yolo_batch, BATCH_FOUR_ADAPTER, BATCH_FOUR_DETECTOR]
    if not gpu:
        raise EngineCacheError('TensorRT GPU not found')
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def ready_generation(root, cfg, yolo_batch=1):
    key = fingerprint(cfg, yolo_batch)
    directory = root / key
    manifest = protocol.read(directory / 'ready.json')
    expected = manifest.get('files', {})
    if (manifest.get('key') != key or not all(any(name.startswith(model + '/') and name.endswith('.engine')
                                                 for name in expected) for model in ('yolo', 'reid'))
            or files(directory) != expected):
        raise EngineCacheError('TensorRT cache missing or invalid; run python -m tools.archive_engines')
    if yolo_batch == 4 and (manifest.get('yolo_batch') != 4 or
            {shape[0] for shape in manifest.get('providers', {}).get('yolo', {}).get('verified_input_shapes', [])}
            != {1, 2, 3, 4}):
        raise EngineCacheError('TensorRT batch 4 cache is missing the 1–4 input audit')
    return directory, manifest


def warm_models(cfg, directory, yolo_batch=1):
    import numpy as np
    from core.detector import PersonDetector
    for model in ('yolo', 'reid'):
        (directory / model).mkdir(exist_ok=True)
    detector = PersonDetector(cfg, onnx_profile_prefix=directory / 'yolo-ort', yolo_cache=directory / 'yolo',
        reid_options=dict(onnx_backend='tensorrt_fp16', profile_prefix=directory / 'reid-ort',
                          trt_cache=str(directory / 'reid')), yolo_batch=yolo_batch)
    try:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        if yolo_batch == 4:
            for size in (1, 2, 3, 4):
                detector.predict_appearance([image] * size)
            audit = detector.tensorrt_audit((1, 2, 3, 4))
        else:
            detector.detect(image)
            audit = detector.tensorrt_audit()
        return {'yolo': audit, 'reid': detector.reid.onnx_audit}
    finally:
        detector.close()


def prepare(root, cfg, yolo_batch=1):
    root.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(root / 'warm.lock')
    try:
        try:
            cached = ready_generation(root, cfg, yolo_batch)
        except EngineCacheError:
            pass
        else:
            return cached[1], True
        key = fingerprint(cfg, yolo_batch)
        destination = root / key
        started = time.time()
        # A termination can leave an unpublished directory. Remove only our own stages under the lock.
        for path in root.glob('.warm-*'):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
        with tempfile.TemporaryDirectory(prefix='.warm-', dir=root) as work:
            stage = Path(work) / 'generation'
            stage.mkdir()
            if yolo_batch == 4:
                try:
                    prior, _ = ready_generation(root, cfg)
                except EngineCacheError:
                    pass
                else:
                    shutil.copytree(prior / 'reid', stage / 'reid')
                providers = warm_models(cfg, stage, yolo_batch)
                before_reload = files(stage, check_writes=True)
                warm_models(cfg, stage, yolo_batch)
                verify_attempt(stage, before_reload)
            else:
                providers = warm_models(cfg, stage)
            inventory = files(stage)
            if not all(any(name.startswith(model + '/') and name.endswith('.engine') for name in inventory)
                       for model in ('yolo', 'reid')):
                raise EngineCacheError('TensorRT warmup did not create both engine caches')
            manifest = dict(key=key, files=inventory, providers=providers,
                            started_at=started, warmed_at=time.time(), warmup_seconds=time.time() - started)
            if yolo_batch == 4:
                manifest['yolo_batch'] = 4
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


def copy_for_attempt(root, cfg, target, *, yolo_batch=1):
    source, manifest = ready_generation(root, cfg, yolo_batch)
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


def archive_gpu_settings():
    from config.profiles import apply_profile, archive_vision_profile
    from config.settings import Settings
    defaults = Settings.from_env()
    root = os.environ.get('ARCHIVE_TENSORRT_CACHE_ROOT')
    if not root or not (defaults.YOLO_TENSORRT_FP16 and defaults.REID_TENSORRT_FP16):
        raise SystemExit('Enable the archive TensorRT Compose layer before warming engines')
    threads = int(os.environ.get('ARCHIVE_THREADS_PER_WORKER', '1'))
    profile = archive_vision_profile()
    yolo_batch = archive_yolo_batch(os.environ.get('ARCHIVE_YOLO_BATCH', '1'))
    validate_archive_batch(yolo_batch, profile, os.environ.get('ARCHIVE_DETECTOR_BACKEND', 'onnx'),
                           os.environ.get('ARCHIVE_INFERENCE_BACKEND', 'cpu'),
                           os.environ.get('ARCHIVE_VIDEO_DECODE_BACKEND', 'opencv'),
                           defaults.FRAME_STRIDE, defaults.YOLO_TENSORRT_FP16, defaults.REID_TENSORRT_FP16)
    cfg = apply_profile(replace(defaults, ONNX_INFERENCE_BACKEND='cuda', DEVICE='cpu'), profile)
    cfg = replace(cfg, CPU_THREADS=threads, DETECTOR_CPU_THREADS=threads)
    return Path(root), cfg, yolo_batch


def main():
    root, cfg, yolo_batch = archive_gpu_settings()
    manifest, reused = prepare(root, cfg, yolo_batch)
    print(json.dumps(dict(manifest, reused=reused), indent=2))


if __name__ == '__main__':
    main()
