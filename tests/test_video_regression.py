"""Explicit slow regression on the supplied recording: RUN_VIDEO_REGRESSION=1."""
import os
from pathlib import Path
import tempfile
import unittest

from config.settings import ROOT, Settings
from tools.evaluate_clip import evaluate
from tools.replay_trace import replay


@unittest.skipUnless(os.getenv("RUN_VIDEO_REGRESSION") == "1", "Set RUN_VIDEO_REGRESSION=1 for real-video model checks")
class VideoRegressionTests(unittest.TestCase):
    def check_interval(self, first, last):
        with tempfile.TemporaryDirectory(prefix="video-regression-", dir=ROOT / "data") as folder:
            report_path = Path(folder) / "report.json"
            report = evaluate(Settings(TIME_SOURCE="pts"), first, last, report_path)
            return report, replay(report_path, Settings(TIME_SOURCE="pts"))

    def test_six_boardings_and_no_exits(self):
        report, repetitions = self.check_interval(225350, 226350)
        self.assertEqual((report["in"], report["out"]), (6, 0))
        self.assertEqual((repetitions[1]["new_in"], repetitions[1]["new_out"]), (0, 0))
        self.assertGreaterEqual(repetitions[1]["suppressed"], 6)

    def test_exit_and_hourly_repeat(self):
        report, repetitions = self.check_interval(323700, 324299)
        self.assertEqual((report["in"], report["out"]), (0, 1))
        self.assertEqual(repetitions[1]["new_out"], 0)

    def test_empty_door(self):
        report, _ = self.check_interval(35950, 36099)
        self.assertEqual((report["in"], report["out"]), (0, 0))

    def test_frame_stride_stops_at_interval_end(self):
        with tempfile.TemporaryDirectory(prefix="video-regression-", dir=ROOT / "data") as folder:
            report = evaluate(Settings(TIME_SOURCE="pts", FRAME_STRIDE=2), 35951, 35953,
                              Path(folder) / "report.json", compact=True)
        self.assertEqual((report["frames"], report["last_frame"]), (1, 35952))
