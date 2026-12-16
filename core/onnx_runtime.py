"""ONNX session setup for bounded CPU workers and explicit GPU inference."""
import json
import os
from pathlib import Path


CUDA_PROVIDER = "CUDAExecutionProvider"
TENSORRT_PROVIDER = "TensorrtExecutionProvider"


def cpu_options(threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def onnx_session(model_path, threads, backend="cpu", *, profile_prefix=None, tensorrt_options=None):
    import onnxruntime as ort

    options = cpu_options(threads)
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    if backend == "cpu":
        return ort.InferenceSession(str(model_path), sess_options=options,
                                    providers=["CPUExecutionProvider"])
    if backend not in ("cuda", "tensorrt_fp16"):
        raise ValueError(f"Unsupported ONNX inference backend: {backend}")
    expected = TENSORRT_PROVIDER if backend == "tensorrt_fp16" else CUDA_PROVIDER
    available = ort.get_available_providers()
    for provider in dict.fromkeys((expected, CUDA_PROVIDER)):
        if provider not in available:
            raise RuntimeError(f"{provider} unavailable. Check the GPU image and NVIDIA runtime.")
    ort.preload_dlls(directory="")
    providers = [(CUDA_PROVIDER, {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}),
                 "CPUExecutionProvider"]
    if backend == "tensorrt_fp16":
        trt_options = {"trt_fp16_enable": "True"}
        if tensorrt_options is None:
            cache_dir = os.getenv("YOLO_TENSORRT_CACHE_DIR")
            if cache_dir:
                trt_options.update(trt_engine_cache_enable="True", trt_engine_cache_path=cache_dir)
        else:
            trt_options.update(tensorrt_options)
        providers.insert(0, (TENSORRT_PROVIDER, trt_options))
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    active = session.get_providers()
    if not active or active[0] != expected or CUDA_PROVIDER not in active:
        raise RuntimeError(f"{expected.removesuffix('ExecutionProvider')} initialization failed for {model_path}. "
                           f"Active providers: {active}. Check the GPU image and NVIDIA libraries.")
    session.disable_fallback()
    return session


def profiled_nodes(session):
    profile = Path(session.end_profiling())
    with profile.open(encoding="utf-8") as stream:
        events = json.load(stream)
    return [event.get("args", {}) for event in events
            if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")]
