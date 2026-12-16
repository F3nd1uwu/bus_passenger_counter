from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from config.settings import Settings
from core.onnx_runtime import CUDA_PROVIDER, TENSORRT_PROVIDER, onnx_session
from tools.check_archive_cuda import check_model


class ONNXRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.ort = Mock()
        self.ort.get_available_providers.return_value = [CUDA_PROVIDER, "CPUExecutionProvider"]
        self.session = self.ort.InferenceSession.return_value
        self.session.get_providers.return_value = [CUDA_PROVIDER, "CPUExecutionProvider"]
        modules = patch.dict("sys.modules", onnxruntime=self.ort)
        modules.start()
        self.addCleanup(modules.stop)

    def test_cpu_default_does_not_initialize_cuda(self):
        self.assertIs(onnx_session("model.onnx", 2), self.session)
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"],
                         ["CPUExecutionProvider"])
        self.ort.preload_dlls.assert_not_called()
        self.ort.get_available_providers.assert_not_called()

    def test_cuda_pins_full_precision_and_disables_runtime_fallback(self):
        self.assertIs(onnx_session("model.onnx", 2, "cuda", profile_prefix="profile"), self.session)
        provider, options = self.ort.InferenceSession.call_args.kwargs["providers"][0]
        self.assertEqual(provider, CUDA_PROVIDER)
        self.assertEqual(options["use_tf32"], "0")
        self.assertTrue(self.ort.SessionOptions.return_value.enable_profiling)
        self.session.disable_fallback.assert_called_once_with()

    def test_cuda_provider_must_be_available(self):
        self.ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider unavailable"):
            onnx_session("model.onnx", 2, "cuda")
        self.ort.InferenceSession.assert_not_called()

    def test_cuda_session_must_not_silently_initialize_on_cpu(self):
        self.session.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "CUDA initialization failed"):
            onnx_session("model.onnx", 2, "cuda")

    def test_tensorrt_uses_fp16_and_cuda_for_remaining_nodes(self):
        providers = [TENSORRT_PROVIDER, CUDA_PROVIDER, "CPUExecutionProvider"]
        self.ort.get_available_providers.return_value = providers
        self.session.get_providers.return_value = providers
        with patch("core.onnx_runtime.os.getenv", return_value="/tmp/engines"):
            self.assertIs(onnx_session("model.onnx", 1, "tensorrt_fp16"), self.session)
        trt, cuda, cpu = self.ort.InferenceSession.call_args.kwargs["providers"]
        self.assertEqual(trt, (TENSORRT_PROVIDER, {"trt_fp16_enable": "True", "trt_engine_cache_enable": "True",
                                                   "trt_engine_cache_path": "/tmp/engines"}))
        self.assertEqual((cuda[0], cuda[1]["use_tf32"], cpu), (CUDA_PROVIDER, "0", "CPUExecutionProvider"))
        self.session.disable_fallback.assert_called_once_with()

    def test_tensorrt_missing_or_inactive_fails(self):
        with self.assertRaisesRegex(RuntimeError, "TensorrtExecutionProvider unavailable"):
            onnx_session("model.onnx", 1, "tensorrt_fp16")
        self.ort.InferenceSession.assert_not_called()
        self.ort.get_available_providers.return_value.insert(0, TENSORRT_PROVIDER)
        with self.assertRaisesRegex(RuntimeError, "Tensorrt initialization failed"):
            onnx_session("model.onnx", 1, "tensorrt_fp16")
        self.session.disable_fallback.assert_not_called()

    def test_only_person_detector_opts_into_tensorrt(self):
        from config.profiles import apply_profile
        from core.detector import PersonDetector
        cfg = apply_profile(Settings(ONNX_INFERENCE_BACKEND="cuda", YOLO_TENSORRT_FP16=1), "test2")
        with patch("core.detector.YOLO") as yolo, patch("core.detector.ReIDEncoder") as reid, \
                patch("core.detector.VestClassifier") as vest, patch("core.onnx_runtime.onnx_session") as setup:
            yolo.return_value.configure_mock(names={0: "person"}, task="detect")
            detector = PersonDetector(cfg, onnx_profile_prefix="profile")
            predictor = Mock()
            predictor.model.backend.use_io_binding = False
            detector._configure_onnx(predictor)
        reid.assert_called_once_with(cfg.path(cfg.REID_MODEL_PATH), "cpu", cfg.CPU_THREADS, onnx_backend="cuda")
        vest.assert_called_once_with(cfg.path(cfg.VEST_MODEL_PATH), "cpu", cfg.CPU_THREADS, onnx_backend="cuda")
        setup.assert_called_once_with(cfg.path(cfg.MODEL_PATH), cfg.CPU_THREADS, "tensorrt_fp16", profile_prefix="profile")

    def test_verification_requires_executed_subgraph_and_valid_boxes(self):
        from tools.evaluate_clip import verify_yolo_prediction
        detector, result = Mock(), Mock()
        detector.finish_onnx_profile.return_value = [{"provider": CUDA_PROVIDER, "op_name": "Conv"}]
        result.boxes.data.cpu().numpy.return_value = np.empty((0, 6))
        self.assertEqual(verify_yolo_prediction(detector, [result], False)["provider"], CUDA_PROVIDER)
        with self.assertRaisesRegex(RuntimeError, "No YOLO compute kernels"):
            verify_yolo_prediction(detector, [result], True)
        detector.finish_onnx_profile.return_value.append({"provider": TENSORRT_PROVIDER, "op_name": "TRTKernel_graph"})
        self.assertEqual(verify_yolo_prediction(detector, [result], True)["verified_compute_nodes"], 1)
        result.boxes.data.cpu().numpy.return_value = np.full((1, 6), np.nan)
        with self.assertRaisesRegex(RuntimeError, "invalid boxes"):
            verify_yolo_prediction(detector, [result], True)

    def test_cuda_requires_compatible_device_and_models(self):
        cfg = Settings(ONNX_INFERENCE_BACKEND="cuda")
        cfg.validate()
        for updated in (replace(cfg, DEVICE="cuda"), replace(cfg, CPU_DETECTOR_BACKEND="openvino"),
                        replace(cfg, MODEL_PATH="person.pt")):
            with self.subTest(settings=updated), self.assertRaisesRegex(ValueError, "ONNX CUDA"):
                updated.validate()
        for updated in (Settings(YOLO_TENSORRT_FP16=1), replace(cfg, YOLO_TENSORRT_FP16=2)):
            with self.assertRaisesRegex(ValueError, "YOLO_TENSORRT_FP16"):
                updated.validate()

    def test_cuda_check_resolves_dynamic_image_shape_and_checks_kernel_provider(self):
        model_input = Mock(shape=["batch", 3, "height", "width"], type="tensor(float)")
        model_input.name = "images"
        self.session.get_inputs.return_value = [model_input]
        self.session.run.return_value = [np.zeros(1)]
        event = {"cat": "Node", "name": "conv_kernel_time",
                 "args": {"provider": CUDA_PROVIDER, "op_name": "Conv"}}
        with TemporaryDirectory() as directory, patch("tools.check_archive_cuda.onnx_session",
                                                       return_value=self.session):
            path = Path(directory) / "profile.json"
            self.session.end_profiling.return_value = str(path)
            path.write_text(json.dumps([event]), encoding="utf-8")
            self.assertEqual(check_model("model.onnx", 1, path, image_size=640), {CUDA_PROVIDER: 1})
            self.assertEqual(self.session.run.call_args.args[1]["images"].shape, (1, 3, 640, 640))
            event["args"]["provider"] = "CPUExecutionProvider"
            path.write_text(json.dumps([event]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Expected CUDA compute kernels"):
                check_model("model.onnx", 1, path, image_size=640)
