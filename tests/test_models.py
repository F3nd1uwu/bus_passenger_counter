from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from config.settings import ROOT, Settings
from core.detector import PersonDetector
from core.reid import ReIDEncoder
from core.vest_classifier import person_crop


class CropTests(unittest.TestCase):
    def test_boxes_outside_image_do_not_wrap_with_negative_slices(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        for bbox in [(-100, -100, -1, -1), (110, 110, 200, 200), (50, 50, 10, 10)]:
            self.assertIsNone(person_crop(frame, bbox))
        self.assertEqual(person_crop(frame, (-10, -10, 60, 80)).shape, (80, 60, 3))

    def test_reid_profiles_empty_and_multi_person_batches(self):
        session = Mock()
        session.get_inputs.return_value = [Mock(name="input")]
        session.get_inputs.return_value[0].name = "images"
        session.run.side_effect = lambda _, feeds: [np.ones((len(feeds["images"]), 2), dtype=np.float32)]
        with TemporaryDirectory() as folder, patch("core.onnx_runtime.onnx_session", return_value=session):
            model = Path(folder) / "person.onnx"
            model.touch()
            encoder = ReIDEncoder(model)
        frame = np.zeros((256, 256, 3), np.uint8)
        invalid = (-10, -10, -1, -1)
        boxes = [(0, 0, 128, 256), invalid, (128, 0, 256, 256)]
        with patch("core.reid.perf_counter_ns", side_effect=AssertionError("profiling is off")):
            baseline = encoder.encode_many(frame, boxes)
        profile = encoder.enable_onnx_profile()
        session.run.reset_mock()
        self.assertEqual(encoder.encode_many(frame, []), [])
        self.assertEqual(encoder.encode_many(frame, [invalid]), [None])
        session.run.assert_not_called()
        measured = encoder.encode_many(frame, boxes)
        self.assertIsNone(measured[1])
        for index in (0, 2):
            np.testing.assert_array_equal(measured[index], baseline[index])
        self.assertEqual(session.run.call_args.args[1]["images"].shape, (2, 3, 256, 128))
        self.assertEqual((profile["calls"], profile["empty_calls"], profile["valid_crops"]), (3, 2, 2))
        self.assertEqual(profile["batch_sizes"], {0: 2, 2: 1})
        self.assertEqual(profile["request_sizes"], {0: 1, 1: 1, 3: 1})
        self.assertEqual(profile["session_batch_sizes"], {2: 1})
        for stage in ("crop_ns", "empty_crop_ns", "input_ns", "session_run_ns", "output_ns"):
            self.assertGreater(profile[stage], 0)

    def test_tensorrt_reid_preserves_order_for_dynamic_and_large_batches(self):
        session = Mock()
        session.get_inputs.return_value = [Mock()]
        session.get_inputs.return_value[0].name = "images"
        def features(_, feeds):
            batch = feeds["images"]
            return [np.stack((batch[:, 0, 0, 0], np.ones(len(batch))), axis=1)]

        session.run.side_effect = features
        nodes = [{"provider": "TensorrtExecutionProvider", "op_name": "TRTKernel_test"}]
        with TemporaryDirectory() as folder, patch("core.onnx_runtime.onnx_session", return_value=session) as create, \
                patch("core.onnx_runtime.profiled_nodes", return_value=nodes) as trace:
            model = Path(folder) / "person.onnx"
            model.touch()
            candidate = ReIDEncoder(model, onnx_backend="tensorrt_fp16", profile_prefix="reid", trt_cache="reid-cache",
                                    compare_cuda=True)
            self.assertEqual(create.call_args_list[0].kwargs["tensorrt_options"]["trt_profile_max_shapes"],
                             "images:12x3x256x128")
            self.assertEqual(candidate.onnx_audit["verified_compute_nodes"], 1)
            baseline = ReIDEncoder(model)
            trace.return_value = [{"provider": "CUDAExecutionProvider", "op_name": "Conv"}]
            with self.assertRaisesRegex(RuntimeError, "no verified TensorrtExecutionProvider"):
                ReIDEncoder(model, onnx_backend="tensorrt_fp16", profile_prefix="reid", trt_cache="reid-cache")
        # Give every crop its own value so that changing its position changes the embedding.
        frame = np.repeat(np.arange(25, dtype=np.uint8), 16)[None, :, None]
        frame = np.tile(frame, (32, 1, 3))
        boxes = [(i * 16, 0, (i + 1) * 16, 32) for i in range(25)]
        for size in (0, 1, 3, 12, 25):
            with self.subTest(size=size):
                expected = baseline.encode_many(frame, boxes[:size])
                session.run.reset_mock()
                actual = candidate.encode_many(frame, boxes[:size])
                calls = [len(call.args[1]["images"]) for call in session.run.call_args_list]
                chunks = [min(12, size - start) for start in range(0, size, 12)]
                self.assertEqual(calls, chunks + ([size] if size else []))
                np.testing.assert_array_equal(actual, expected)
        measured = candidate.enable_onnx_profile()
        np.testing.assert_array_equal(candidate.encode_many(frame, boxes), baseline.encode_many(frame, boxes))
        self.assertEqual(measured["request_sizes"], {25: 1})
        self.assertEqual(measured["session_batch_sizes"], {12: 2, 1: 1})
        similarity = candidate.cosine_summary()
        self.assertEqual(similarity["count"], 66)
        self.assertAlmostEqual(similarity["min"], 1, places=6)


@unittest.skipUnless((ROOT / "models/person_reid.torchscript").is_file(), "Run python -m tools.prepare_reid")
class ModelTests(unittest.TestCase):
    def test_real_reid_encoder_returns_stable_unit_features(self):
        encoder = ReIDEncoder(ROOT / "models/person_reid.torchscript")
        frame = np.random.default_rng(5).integers(0, 256, (256, 128, 3), dtype=np.uint8)
        first = encoder.encode(frame, (0, 0, 128, 256))
        second = encoder.encode(frame, (0, 0, 128, 256))
        self.assertEqual(first.shape, (512,))
        self.assertTrue(np.isfinite(first).all())
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1, places=5)
        np.testing.assert_allclose(first, second)

    def test_full_detector_starts_with_disabled_vest_filter(self):
        detector = PersonDetector(Settings(STAFF_MODE="disabled"))
        self.assertIsNotNone(detector.reid)
        self.assertIsNone(detector.vest)
        detector.reset()

    def test_enabled_staff_filter_requires_weights(self):
        with self.assertRaisesRegex(ValueError, "VEST_MODEL_PATH"):
            PersonDetector(Settings(STAFF_MODE="model", VEST_MODEL_PATH=""))

    @unittest.skipUnless((ROOT / "models/person_reid.onnx").is_file(), "Prepare CPU ONNX models")
    def test_onnx_batch_keeps_crop_order_and_matches_torchscript(self):
        encoder = ReIDEncoder(ROOT / "models/person_reid.onnx", threads=2)
        reference = ReIDEncoder(ROOT / "models/person_reid.torchscript")
        frame = np.random.default_rng(21).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        boxes = [(0, 0, 128, 256), (-100, -100, -1, -1), (128, 0, 256, 256)]
        batch = encoder.encode_many(frame, boxes)
        self.assertIsNone(batch[1])
        for index in (0, 2):
            expected = reference.encode(frame, boxes[index])
            self.assertEqual(batch[index].shape, (512,))
            self.assertGreater(float(np.dot(batch[index], expected)), .99999)

    def test_detection_only_appearance_mode_handles_empty_frames(self):
        detector = PersonDetector(Settings(STAFF_MODE="disabled"), detection_only=True)
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertEqual(detector.detect(frame), [])
        self.assertEqual(detector.detect(frame), [])
