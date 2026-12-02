"""Run and profile a synthetic input on each archive CUDA model."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config.profiles import apply_profile
from config.settings import Settings
from core.onnx_runtime import CUDA_PROVIDER, onnx_session
from core.video_source import open_capture, source_kind


HEAVY_OPS = {"Conv", "ConvTranspose", "FusedConv", "NhwcFusedConv", "Gemm",
             "MatMul", "FusedMatMul"}


def check_model(path, threads, prefix, *, image_size=None, video=None):
    session = onnx_session(path, threads, "cuda", profile_prefix=prefix)
    try:
        model_input, = session.get_inputs()
        shape = list(model_input.shape)
        if len(shape) != 4:
            raise ValueError(f"CUDA check expects a four-dimensional image input in {path}")
        if not isinstance(shape[0], int):
            shape[0] = 1
        if image_size is not None:
            shape[2:] = [size if isinstance(size, int) else image_size for size in shape[2:]]
        if model_input.type != "tensor(float)" or any(type(size) is not int or size <= 0 for size in shape):
            raise ValueError(f"CUDA check expects one FP32 input of known non-batch shape in {path}")
        outputs = session.run(None, {model_input.name: np.zeros(shape, dtype=np.float32)})
        if not all(np.isfinite(output).all() for output in outputs):
            raise RuntimeError(f"CUDA model returned non-finite output: {path}")
        if video is not None:
            check_video(video)
    finally:
        profile = Path(session.end_profiling())
    with profile.open(encoding="utf-8") as stream:
        events = json.load(stream)
    nodes = [event.get("args", {}) for event in events
             if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")]
    heavy_nodes = Counter(node.get("provider") for node in nodes if node.get("op_name") in HEAVY_OPS)
    if not heavy_nodes or set(heavy_nodes) != {CUDA_PROVIDER}:
        raise RuntimeError(f"Expected CUDA compute kernels for {path}. Found {dict(heavy_nodes)}")
    return Counter(node["provider"] for node in nodes if "provider" in node)


def check_video(video):
    source_kind(str(video))
    capture = open_capture(video, "nvdec")
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("NVDEC test input did not produce a frame")
        print(f"NVDEC with ONNX CUDA active: {frame.shape[1]}×{frame.shape[0]} BGR")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Also verify NVDEC and download a frame from a local recording")
    args = parser.parse_args()
    cfg = apply_profile(replace(Settings.from_env(), DEVICE="cpu", CPU_DETECTOR_BACKEND="onnx",
                                ONNX_INFERENCE_BACKEND="cuda"), "test2")
    models = ((cfg.MODEL_PATH, cfg.IMAGE_SIZE), (cfg.REID_MODEL_PATH, None),
              (cfg.VEST_MODEL_PATH, None))
    with TemporaryDirectory(prefix="archive-cuda-") as directory:
        for index, (model, image_size) in enumerate(models):
            providers = check_model(cfg.path(model), cfg.CPU_THREADS,
                                    Path(directory) / f"model-{index}", image_size=image_size,
                                    video=args.video if index == 0 else None)
            print(f"{Path(model).name}: {dict(providers)}")


if __name__ == "__main__":
    main()
