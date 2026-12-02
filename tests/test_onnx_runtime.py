from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from config.settings import Settings
from core.onnx_runtime import CUDA_PROVIDER, onnx_session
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

    def test_cuda_requires_compatible_device_and_models(self):
        cfg = Settings(ONNX_INFERENCE_BACKEND="cuda")
        cfg.validate()
        for updated in (replace(cfg, DEVICE="cuda"), replace(cfg, CPU_DETECTOR_BACKEND="openvino"),
                        replace(cfg, MODEL_PATH="person.pt")):
            with self.subTest(settings=updated), self.assertRaisesRegex(ValueError, "ONNX CUDA"):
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
