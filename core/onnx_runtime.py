"""ONNX session setup for bounded CPU workers and explicit CUDA inference."""


CUDA_PROVIDER = "CUDAExecutionProvider"


def cpu_options(threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def onnx_session(model_path, threads, backend="cpu", *, profile_prefix=None):
    import onnxruntime as ort

    options = cpu_options(threads)
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    if backend == "cpu":
        return ort.InferenceSession(str(model_path), sess_options=options,
                                    providers=["CPUExecutionProvider"])
    if backend != "cuda":
        raise ValueError(f"Unsupported ONNX inference backend: {backend}")
    if CUDA_PROVIDER not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable. Check the GPU image and NVIDIA runtime.")
    ort.preload_dlls(directory="")
    providers = [(CUDA_PROVIDER, {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}),
                 "CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    active = session.get_providers()
    if not active or active[0] != CUDA_PROVIDER:
        raise RuntimeError(f"CUDA initialization failed for {model_path}. Active providers: {active}")
    session.disable_fallback()
    return session
