from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2

from core.nvdec import NvdecCapture, NvdecError


class NvdecTests(unittest.TestCase):
    def setUp(self):
        self.rate = Fraction(1, 1000)
        self.stream = SimpleNamespace(
            time_base=self.rate, start_time=100, average_rate=25, guessed_rate=None,
            frames=3, duration=140,
            codec_context=SimpleNamespace(is_hwaccel=True, name="h264"),
        )
        self.container = Mock(streams=SimpleNamespace(video=[self.stream]))
        self.container.decode.side_effect = lambda stream: iter(self.frames)
        self.frames = [
            SimpleNamespace(format=SimpleNamespace(name="cuda"), time_base=self.rate, pts=pts, rotation=0)
            for pts in (100, 140, 200)
        ]
        self.reformatter = Mock()
        self.hwaccel = Mock()
        self.av = SimpleNamespace(open=Mock(return_value=self.container), FFmpegError=OSError)
        modules = {
            "av": self.av,
            "av.codec.hwaccel": SimpleNamespace(HWAccel=self.hwaccel),
            "av.video.reformatter": SimpleNamespace(VideoReformatter=lambda: self.reformatter),
        }
        self.enterContext(patch.dict("sys.modules", modules))

    def test_seek_preserves_frame_number_and_variable_pts_without_downloading_skips(self):
        capture = NvdecCapture("recording.mp4")
        self.addCleanup(capture.release)
        self.hwaccel.assert_called_once_with(
            "cuda", allow_software_fallback=False, is_hw_owned=True, options={"primary_ctx": "0"},
        )
        self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, 2))
        self.reformatter.reformat.assert_not_called()
        self.assertTrue(capture.read()[0])
        self.assertEqual(capture.get(cv2.CAP_PROP_POS_MSEC), 100.0)
        self.reformatter.reformat.assert_called_once_with(self.frames[2], format="bgr24", threads=1)
        self.assertFalse(capture.read()[0])
        self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, 1))
        self.assertTrue(capture.read()[0])
        self.assertEqual(capture.get(cv2.CAP_PROP_POS_MSEC), 40.0)

    def test_software_frame_is_rejected(self):
        self.frames[0].format.name = "yuv420p"
        capture = NvdecCapture("recording.mp4")
        self.addCleanup(capture.release)
        with self.assertRaisesRegex(NvdecError, "did not return an NVDEC frame"):
            capture.read()
        self.reformatter.reformat.assert_not_called()

    def test_prefetch_can_cancel_a_resume_seek_between_frames(self):
        capture = NvdecCapture("recording.mp4")
        self.addCleanup(capture.release)
        capture.cancel_read = lambda: capture.next_index == 1
        with self.assertRaisesRegex(InterruptedError, "NVDEC read cancelled"):
            capture.set(cv2.CAP_PROP_POS_FRAMES, 3)
        self.assertEqual(capture.next_index, 1)
        self.reformatter.reformat.assert_not_called()

    def test_incompatible_primary_stream_releases_container(self):
        self.stream.codec_context.is_hwaccel = False
        with self.assertRaisesRegex(NvdecError, "primary video stream"):
            NvdecCapture("recording.mp4")
        self.container.close.assert_called_once()
