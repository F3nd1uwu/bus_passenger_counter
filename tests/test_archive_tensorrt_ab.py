import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

from tools import archive_tensorrt_ab as ab


def event(frame, direction="IN", **fields):
    return dict({"frame": frame, "crossing_frame": frame - 1, "event_type": direction,
                 "camera_id": "CAM1", "counted": True, "reason": "COUNTED",
                 "track_id": 1, "event_id": "event", "identity_id": "identity"}, **fields)


class ArchiveTensorRTTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rows = [dict(camera=f"CAM{i}", video=f"/videos/{i}.mp4", clock=f"/clocks/{i}.json",
                          start=0, end=9999, scene="test scene") for i in range(1, 5)]

    def test_compare_events_preserves_duplicates_order_and_event_fields(self):
        old = [event(10), event(30), event(60), event(90, "OUT"), event(90, "OUT")]
        new = [event(10, event_id="other", identity_id="new"), event(33), event(60, counted=False),
               event(90, "OUT"), event(150)]
        result = ab.compare_events(old, new)
        self.assertFalse(result["exact"])
        self.assertEqual([x["crossing_or_emission_delta_frames"] for x in result["shifted"]], [3])
        self.assertEqual(result["changed"][0]["changed_fields"], {"counted": [True, False]})
        self.assertEqual([x["frame"] for x in result["missing_from_trt"]], [90])
        self.assertEqual([x["frame"] for x in result["added_by_trt"]], [150])
        self.assertTrue(ab.compare_events(old, old[::-1])["order_only"])
        self.assertTrue(ab.compare_events(old[:1], new[:1])["exact"])
        ties = ab.compare_events([event(50)], [event(48), event(52)])
        self.assertEqual((len(ties["missing_from_trt"]), len(ties["added_by_trt"])), (1, 2))
        self.assertEqual(ties["shifted"], [])

    def test_combined_diff_separates_track_only_crossing_time_and_reason(self):
        first = "2026-11-20T04:12:53+00:00"
        later = "2026-11-20T04:12:53.040+00:00"
        old = [event(10), event(80, detected_at=first), event(120), event(160, "OUT")]
        new = [event(10, track_id=2), event(80, detected_at=later), event(120, counted=False, reason="STAFF"),
               event(250)]
        result = ab.compare_events(old, new, separate_tracks=True)
        self.assertEqual([x["trt"]["track_id"] for x in result["track_only"]], [2])
        self.assertEqual(result["shifted"][0]["crossing_time_delta_ms"], 40)
        self.assertEqual(result["changed"][0]["changed_fields"]["reason"], ["COUNTED", "STAFF"])
        self.assertEqual([x["frame"] for x in result["missing_from_trt"]], [160])
        self.assertEqual([x["frame"] for x in result["added_by_trt"]], [250])
        self.assertIn("track_id", ab.compare_events(old, new)["changed"][0]["changed_fields"])
        after_cut = ab.compare_events([event(50, detected_at=first)],
                                     [event(51, detected_at="2026-11-20T04:15:53+00:00")], separate_tracks=True)
        self.assertEqual(after_cut["shifted"], [])
        self.assertEqual((len(after_cut["missing_from_trt"]), len(after_cut["added_by_trt"])), (1, 1))

    def test_manifest_and_report_fail_on_duplicate_video_or_missing_frames(self):
        manifest = self.root / "manifest.json"
        ab.write_json(manifest, self.rows)
        self.assertEqual(ab.load_manifest(manifest), self.rows)
        ab.write_json(manifest, self.rows[:3] + [dict(self.rows[3], video=self.rows[0]["video"])])
        with self.assertRaisesRegex(ValueError, "distinct values for video"):
            ab.load_manifest(manifest)
        path = self.root / "CAM1.json"
        ab.write_json(path, dict(source="/videos/1.mp4", clock_map="/clocks/1.json", start_frame=0,
                                 end_frame=9999, last_frame=9999, frames=9999))
        with self.assertRaisesRegex(ValueError, "expected frames=10000"):
            ab.validate_report(path, self.rows[0], "trt", warm=False)

    def test_warms_four_caches_and_runs_three_alternating_pairs(self):
        output, cache = self.root / "result", self.root / "cache"
        output.mkdir()
        cache.mkdir()
        for i, row in enumerate(self.rows):
            video, clock = self.root / f"{i}.mp4", self.root / f"{i}.json"
            video.touch()
            ab.write_json(clock, dict(source_sha256=str(i), end_frame=10000))
            row.update(video=str(video), clock=str(clock))
        calls = []

        def fake_group(rows, variant, folder, cache, *, warm=False):
            calls.append((variant, len(rows), warm))
            if warm:
                (cache / rows[0]["camera"] / "one.engine").touch()
            return {"wall_seconds": 4 if variant == "cuda" else 2}, {row["camera"]: [] for row in rows}

        with patch.object(ab, "load_manifest", return_value=self.rows), patch.object(ab, "run_group", fake_group):
            ab.run_inside(self.root / "manifest.json", output, cache)
        self.assertEqual(calls, [("trt", 1, True)] * 4 + [(kind, 4, False) for kind in
                         ("cuda", "trt", "trt", "cuda", "cuda", "trt")])
        report = ab.read_json(output / "comparison.json")
        self.assertEqual(report["median_speedup"], 2)
        self.assertTrue(report["all_events_exact"])

    def test_failed_docker_run_still_produces_one_archive(self):
        manifest = self.root / "clips.json"
        ab.write_json(manifest, self.rows)
        preflight = ["scheduler", json.dumps(dict(active=0, capacity=4, updated=time.time())),
                     "TIMEZONE=Europe/Saratov\n", "sha256:image"]
        with patch.object(Path, "home", return_value=self.root), patch("os.chown", create=True), \
                patch.object(ab.subprocess, "check_output", side_effect=preflight), \
                patch.object(ab.subprocess, "Popen", side_effect=FileNotFoundError), \
                patch.object(ab.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "docker")):
            with self.assertRaises(subprocess.CalledProcessError):
                ab.run_host(manifest, cdi=False)
        bundle, = self.root.glob("*.tar.gz")
        with tarfile.open(bundle) as archive:
            self.assertIn("result/docker.log", archive.getnames())
            self.assertIn("result/manifest.json", archive.getnames())
            self.assertFalse(any("cache" in name or "settings.env" in name for name in archive.getnames()))

    def test_failed_worker_leaves_group_incomplete(self):
        output = self.root / "failed"
        worker = Mock()
        worker.poll.return_value = 137
        with patch.object(ab.subprocess, "Popen", return_value=worker):
            with self.assertRaisesRegex(RuntimeError, "failed workers"):
                ab.run_group(self.rows[:1], "cuda", output, self.root)
        group = ab.read_json(output / "group.json")
        self.assertFalse(group["completed"])
        self.assertEqual(group["expected_frames"], 10000)
        self.assertEqual(group["exit_codes"], {"CAM1": 137})

    def test_worker_limit_refills_slots_in_order_instead_of_waiting_for_a_wave(self):
        active = set()
        launches = []
        records = {}

        def launch(row):
            camera = row["camera"]
            launches.append((camera, sorted(active)))
            active.add(camera)
            worker = Mock()
            ticks = iter([None] * (4 if camera == "CAM1" else 0))

            def poll():
                if next(ticks, 0) is None:
                    return None
                active.remove(camera)
                return 0

            worker.poll.side_effect = poll
            return worker

        self.assertEqual(ab.run_workers(self.rows, 2, launch, records), 2)
        self.assertEqual(launches, [
            ("CAM1", []), ("CAM2", ["CAM1"]), ("CAM3", ["CAM1"]), ("CAM4", ["CAM1"])])
        self.assertEqual(list(records), [row["camera"] for row in self.rows])
        self.assertTrue(all(record["exit_code"] == 0 for record in records.values()))
        with self.assertRaisesRegex(ValueError, "unique"):
            ab.run_workers([self.rows[0]] * 2, 1, launch, {})

    def test_scaling_resolves_portal_uploads_by_original_camera_and_content(self):
        reference = [{"camera": camera, "source_sha256": str(i) * 64}
                     for i, camera in enumerate(ab.SCALING_CAMERAS, 1)]
        archive = self.root / "old.tar.gz"
        path = self.root / "inputs.json"
        ab.write_json(path, reference[::-1])
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(path, "result/inputs.json")
        portal = [[i + 10, f"new-{i}", row["camera"], row["source_sha256"]]
                  for i, row in enumerate(reference, 1)]
        with patch.object(ab.subprocess, "check_output", return_value=json.dumps(portal[::-1])):
            rows = ab.scaling_manifest(archive)
        self.assertEqual([row["camera"] for row in rows], list(ab.SCALING_CAMERAS))
        self.assertEqual(rows[0]["video"], "/app/uploads/new-1.mp4")
        self.assertEqual(rows[0]["clock"], "/app/state/jobs/11/clock.json")
        self.assertTrue(all((row["start"], row["end"]) == (0, 4999) for row in rows))
        portal[0][-1] = "different content"
        with patch.object(ab.subprocess, "check_output", return_value=json.dumps(portal)):
            with self.assertRaisesRegex(ValueError, "CAM_DOOR_01"):
                ab.scaling_manifest(archive)

    def test_scaling_runs_both_orders_and_compares_events_to_single_worker(self):
        calls = []

        def fake_group(rows, variant, folder, cache, *, reid_provider, worker_limit, cache_camera):
            calls.append(worker_limit)
            self.assertEqual([row["camera"] for row in rows], list(ab.SCALING_CAMERAS))
            self.assertEqual((variant, reid_provider, cache_camera), ("trt", "tensorrt_fp16", ab.SCALING_CAMERAS[0]))
            return ({"wall_seconds": 10 + abs(worker_limit - 2) * 2, "group_fps": 100},
                    {row["camera"]: [event(10, event_id=str(len(calls)))] for row in rows})

        rows = [dict(camera=camera, start=0, end=4999) for camera in ab.SCALING_CAMERAS]
        with patch.object(ab, "warm_model_caches") as warm, patch.object(ab, "verify_clocks"), \
                patch.object(ab, "run_group", fake_group):
            ab.measure_scaling(rows, self.root, self.root / "cache")
        warm.assert_called_once_with(rows[:1], self.root, self.root / "cache")
        self.assertEqual(calls, [1, 2, 3, 4, 4, 3, 2, 1])
        report = ab.read_json(self.root / "scaling.json")
        self.assertEqual(report["winner"], 2)
        self.assertEqual(report["runs"][-2]["baseline_series"], 2)
        self.assertTrue(all(row["events"]["CAM_DOOR_01"]["exact"] for row in report["runs"]))
        self.assertIsNone(ab.scaling_winner([{1: 10, 2: 9, 3: 14, 4: 15}, {1: 11, 2: 7, 3: 14, 4: 15}]))
        interval, = ab.full_worker_intervals({"one": [1, 2, 3, 5], "two": [2, 3, 4, 6]}, 2)
        self.assertEqual(interval["frames"], {"one": 2, "two": 2})
        self.assertEqual(interval["seconds"], 3)

    def test_reid_pairs_compare_events_and_estimate_overhead_per_camera(self):
        rows = [dict(camera=camera) for camera in sorted(ab.REID_CAMERAS)]
        calls = []

        def fake_group(rows, variant, folder, cache, *, profile_reid=False):
            calls.append((variant, profile_reid))
            return ({"wall_seconds": 11 if profile_reid else 10, "cameras": {
                row["camera"]: {"steady_fps": 50 if profile_reid else 55,
                                "mean_ms": {"reid": 3.5 if profile_reid else 3}}
                for row in rows}},
                {row["camera"]: [event(10, event_id=str(profile_reid))] for row in rows})

        with patch.object(ab, "run_group", fake_group), patch.object(ab, "verify_clocks"):
            ab.measure_reid(rows, self.root, self.root)
        self.assertEqual(calls, [("cuda", False), ("cuda", True), ("cuda", True), ("cuda", False)])
        report = ab.read_json(self.root / "reid_comparison.json")
        self.assertTrue(report["all_events_exact"])
        camera = report["pairs"][1]["cameras"]["CAM_DOOR_03"]
        self.assertAlmostEqual(camera["steady_time_overhead_pct"], 10)
        self.assertEqual(camera["reid_ms_per_frame_delta"], 0.5)

    def test_osnet_reverse_pair_only_if_faster_and_cosine_is_separate(self):
        rows = [dict(camera=camera, start=0, end=999) for camera in sorted(ab.REID_CAMERAS)]
        for faster in (False, True):
            with self.subTest(faster=faster), TemporaryDirectory(dir=self.root) as folder:
                root = Path(folder)
                cache = root / "cache"
                cache.mkdir()
                calls = []

                def fake_group(rows, variant, output, cache, *, warm=False, reid_provider=None,
                               profile_reid=False, compare_reid=False):
                    self.assertEqual(variant, "trt")
                    calls.append((reid_provider, warm, profile_reid, compare_reid))
                    if warm:
                        camera = rows[0]["camera"]
                        for path in (cache / camera, cache / f"reid-{camera}"):
                            (path / "net.engine").touch()
                    wall = 9 if faster and reid_provider == "tensorrt_fp16" else 10
                    return ({"wall_seconds": wall, "cameras": {
                        row["camera"]: {"reid_cosine": {"count": 20, "mean": 1}} for row in rows}},
                        {row["camera"]: [event(500)] for row in rows})

                with patch.object(ab, "run_group", fake_group), patch.object(ab, "verify_clocks"):
                    ab.compare_reid_providers(rows, root, cache)
                measured = [(kind, warm, cosine) for kind, warm, profile, cosine in calls if profile]
                expected = ["cuda", "tensorrt_fp16"] + (["tensorrt_fp16", "cuda"] if faster else [])
                self.assertEqual(measured, [(kind, False, False) for kind in expected])
                self.assertEqual(calls[-2:], [("tensorrt_fp16", False, False, True)] * 2)
                self.assertEqual(ab.read_json(root / "cosine.json")["CAM_DOOR_02"]["count"], 20)

    def test_combined_runs_both_orders_on_all_four_cameras(self):
        output, cache = self.root / "result", self.root / "cache"
        output.mkdir()
        cache.mkdir()
        for i, row in enumerate(self.rows, 1):
            video, clock = self.root / f"{i}.mp4", self.root / f"{i}.json"
            video.touch()
            ab.write_json(clock, dict(source_sha256=str(i), end_frame=10000))
            row.update(camera=f"CAM_DOOR_{i:02}", video=str(video), clock=str(clock))
        calls = []

        def fake_group(rows, variant, folder, cache, *, warm=False, reid_provider=None, profile_reid=False):
            calls.append((variant, reid_provider, [row["camera"] for row in rows], warm))
            if warm:
                camera = rows[0]["camera"]
                for path in (cache / camera, cache / f"reid-{camera}"):
                    (path / "net.engine").touch()
            return {"wall_seconds": 9 if variant == "cuda" else 10}, {row["camera"]: [] for row in rows}

        with patch.object(ab, "load_manifest", return_value=self.rows), patch.object(ab, "run_group", fake_group):
            ab.run_inside(self.root / "manifest.json", output, cache, combined=True)
        cameras = [row["camera"] for row in self.rows]
        self.assertEqual(calls[:4], [("trt", "tensorrt_fp16", [camera], True) for camera in cameras])
        self.assertEqual(calls[4:], [("cuda", "cuda", cameras, False), ("trt", "tensorrt_fp16", cameras, False),
                                     ("trt", "tensorrt_fp16", cameras, False), ("cuda", "cuda", cameras, False)])
        report = ab.read_json(output / "combined_comparison.json")
        self.assertEqual([pair["order"] for pair in report["pairs"]], [["a", "b"], ["b", "a"]])
        self.assertEqual(report["baseline"], {"yolo": "cuda", "reid": "cuda"})
        self.assertFalse((output / "cosine.json").exists())
