"""ONNX/TorchScript person ReID encoder. The model must output [N, D] embeddings.

Contract: RGB, 256x128, float32, ImageNet mean/std; output is L2-normalised
here. Supply an encoder trained for person re-identification, not class logits.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from core.vest_classifier import person_crop

TRT_MAX_BATCH = 12

def normalise_embedding(value):
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 1 or not value.size or not np.isfinite(value).all():
        raise ValueError("ReID embedding must be a finite nonempty vector")
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("ReID encoder returned a zero vector")
    return value / norm


class ReIDEncoder:
    def __init__(self, model_path, device="cpu", threads=4, *, onnx_backend="cpu",
                 profile_prefix=None, trt_cache=None, compare_cuda=False):
        if not Path(model_path).is_file():
            raise ValueError("REID_MODEL_PATH must point to a trained TorchScript or ONNX ReID encoder")
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.session = None
        self.onnx_profile = None
        self.onnx_audit = None
        self.reference_session = None
        trt = onnx_backend == "tensorrt_fp16"
        self.max_batch = TRT_MAX_BATCH if trt else None
        if (trt or profile_prefix is not None or compare_cuda) and Path(model_path).suffix.lower() != ".onnx":
            raise ValueError("ReID experiment requires ONNX weights")
        if trt and (not trt_cache or profile_prefix is None):
            raise ValueError("TensorRT ReID requires a dedicated cache and an ORT profile")
        if compare_cuda and not trt:
            raise ValueError("ReID cosine comparison requires TensorRT ReID")
        if Path(model_path).suffix.lower() == ".onnx":
            from core.onnx_runtime import onnx_session
            if device != "cpu":
                raise ValueError("This ReID ONNX profile runs on CPU; use TorchScript weights for CUDA")
            options = {}
            if profile_prefix is not None:
                options["profile_prefix"] = profile_prefix
            if trt:
                options["tensorrt_options"] = {
                    "trt_engine_cache_enable": "True", "trt_engine_cache_path": str(trt_cache),
                    "trt_profile_min_shapes": "images:1x3x256x128",
                    "trt_profile_opt_shapes": "images:3x3x256x128",
                    "trt_profile_max_shapes": f"images:{TRT_MAX_BATCH}x3x256x128",
                }
            self.session = onnx_session(model_path, threads, onnx_backend, **options)
            self.input_name = self.session.get_inputs()[0].name
            sample = self.session.run(None, {self.input_name: np.zeros((1, 3, 256, 128), np.float32)})[0]
            if profile_prefix is not None:
                from core.onnx_runtime import CUDA_PROVIDER, TENSORRT_PROVIDER, profiled_nodes
                if sample.ndim != 2 or sample.shape[0] != 1 or not np.isfinite(sample).all():
                    raise ValueError("Invalid ReID output for batch size 1")
                for size in (3, TRT_MAX_BATCH):
                    probe = self.session.run(None, {self.input_name: np.zeros((size, 3, 256, 128), np.float32)})[0]
                    if probe.shape != (size, sample.shape[1]) or not np.isfinite(probe).all():
                        raise ValueError(f"Invalid ReID output for batch size {size}")
                provider = TENSORRT_PROVIDER if trt else CUDA_PROVIDER
                nodes = profiled_nodes(self.session)
                ops = [node.get("op_name", "") for node in nodes if node.get("provider") == provider]
                compute = (sum(op.startswith("TRTKernel_") for op in ops) if trt else
                           sum("Conv" in op or op in {"Gemm", "MatMul", "FusedMatMul"} for op in ops))
                if not compute:
                    raise RuntimeError(f"ReID: no verified {provider} compute")
                self.onnx_audit = {"provider": provider, "verified_compute_nodes": compute,
                                   "checked_batch_sizes": [1, 3, TRT_MAX_BATCH],
                                   "max_inference_batch": self.max_batch,
                                   "profile_nodes": dict(Counter(node["provider"] for node in nodes if "provider" in node))}
            if compare_cuda:
                self.reference_session = onnx_session(model_path, threads, "cuda")
                self.cosines = []
        else:
            import torch
            self.torch = torch
            self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
            self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
            with torch.inference_mode():
                sample = self.model(torch.zeros(1, 3, 256, 128, device=self.device))
            if not isinstance(sample, torch.Tensor):
                raise ValueError("ReID encoder must return a Tensor [N, D]")
        if sample.ndim != 2 or sample.shape[0] != 1:
            raise ValueError("ReID encoder must return features [N, D]")
        self.dimension = sample.shape[1]

    def encode(self, frame, bbox):
        return self.encode_many(frame, [bbox])[0]

    def enable_onnx_profile(self):
        if self.session is None:
            raise ValueError("ReID profiling requires an ONNX session")
        self.onnx_profile = {
            "calls": 0, "empty_calls": 0, "valid_crops": 0, "batch_sizes": Counter(),
            "requested_crops": 0, "request_sizes": Counter(), "session_calls": 0, "session_batch_sizes": Counter(),
            "crop_ns": 0, "empty_crop_ns": 0, "input_ns": 0, "session_run_ns": 0, "output_ns": 0,
        }
        return self.onnx_profile

    def _run_onnx(self, batch):
        size = self.max_batch or len(batch)
        if len(batch) <= size:
            return self._session_batch(batch)
        results = []
        for start in range(0, len(batch), size):
            chunk = batch[start:start + size]
            result = self._session_batch(chunk)
            if result.shape != (len(chunk), self.dimension):
                raise ValueError("ReID output shape changed")
            results.append(result)
        return np.concatenate(results)

    def _session_batch(self, batch):
        profile = self.onnx_profile
        if profile is None:
            return self.session.run(None, {self.input_name: batch})[0]
        started = perf_counter_ns()
        try:
            return self.session.run(None, {self.input_name: batch})[0]
        finally:
            profile["session_run_ns"] += perf_counter_ns() - started
            profile["session_calls"] += 1
            profile["session_batch_sizes"][len(batch)] += 1

    def cosine_summary(self):
        if not self.cosines:
            return {"count": 0}
        return {"count": len(self.cosines), "min": float(np.min(self.cosines)),
                "mean": float(np.mean(self.cosines)), "p01": float(np.percentile(self.cosines, 1))}

    def encode_many(self, frame, bboxes):
        profile = self.onnx_profile
        if profile is not None:
            started = perf_counter_ns()
            profile["request_sizes"][len(bboxes)] += 1
            profile["requested_crops"] += len(bboxes)
        outputs = [None] * len(bboxes)
        images, indices = [], []
        for index, bbox in enumerate(bboxes):
            crop = person_crop(frame, bbox)
            if crop is not None:
                rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
                rgb = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
                images.append(rgb.transpose(2, 0, 1))
                indices.append(index)
        if profile is not None:
            crops_ready = perf_counter_ns()
            crop_ns = crops_ready - started
        if not images:
            if profile is not None:
                profile["calls"] += 1
                profile["empty_calls"] += 1
                profile["batch_sizes"][0] += 1
                profile["crop_ns"] += crop_ns
                profile["empty_crop_ns"] += crop_ns
            return outputs
        batch = np.ascontiguousarray(np.stack(images), dtype=np.float32)
        if self.session is not None:
            if profile is not None:
                input_ready = perf_counter_ns()
                prior_session_ns = profile["session_run_ns"]
            result = self._run_onnx(batch)
            if profile is not None:
                inference_done = perf_counter_ns()
        else:
            tensor = self.torch.from_numpy(batch).to(self.device)
            with self.torch.inference_mode():
                result = self.model(tensor).cpu().numpy()
        if result.shape != (len(images), self.dimension):
            raise ValueError("ReID output shape changed")
        for index, feature in zip(indices, result):
            outputs[index] = normalise_embedding(feature)
        if profile is not None:
            output_ns = perf_counter_ns() - inference_done
            profile["calls"] += 1
            profile["valid_crops"] += len(images)
            profile["batch_sizes"][len(images)] += 1
            profile["crop_ns"] += crop_ns
            profile["input_ns"] += input_ready - crops_ready
            profile["output_ns"] += output_ns + inference_done - input_ready - (profile["session_run_ns"] - prior_session_ns)
        if self.reference_session is not None and len(self.cosines) < 256:
            count = min(len(batch), 256 - len(self.cosines))
            reference = self.reference_session.run(None, {self.input_name: batch})[0]
            if reference.shape != (len(batch), self.dimension):
                raise ValueError("Reference ReID output shape changed")
            self.cosines.extend(float(np.clip(np.dot(outputs[index], normalise_embedding(feature)), -1, 1))
                                for index, feature in zip(indices[:count], reference[:count]))
        return outputs
