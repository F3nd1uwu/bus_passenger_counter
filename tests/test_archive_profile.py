import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from core.archive_profile import ArchiveProfile
from web.portal.archive_profile_export import attempt_profile, profiles_for


class ArchiveProfileTests(unittest.TestCase):
    def test_prefetch_timing_is_parallel_and_windows_reconcile(self):
        samples = iter([
            ({'reader_read': (4, 90), 'video_open_and_seek': (1, 25), 'reader_copy': (4, 30),
              'reader_wait_full': (1, 20), 'reader_wait_data': (1, 15)},
             {'read': 4, 'transferred': 2, 'max_depth': 4}),
            ({'reader_wait_data': (1, 5)}, {'transferred': 2, 'max_depth': 2}),
        ])
        ns = [0]
        with TemporaryDirectory() as work, patch('core.archive_profile.perf_counter_ns', side_effect=lambda: ns[0]):
            path = Path(work) / 'profile-windows.jsonl'
            profile = ArchiveProfile(path)
            profile.phase = 'count'
            profile.read_ahead = SimpleNamespace(take_stats=lambda: next(samples))
            profile.details['resume_count'] = 0
            for i in range(4):
                profile.frame(i, i, 0, 0, {})
                if i == 1:
                    ns[0] = 100
                    profile.flush()
            ns[0] = 200
            path.with_name('profile.json').write_text(json.dumps(profile.finish()))
            attempt, rows, coverage = attempt_profile(path, dict(job=1, attempt=1))
            self.assertEqual(coverage, [(0, 2), (2, 4)])
            self.assertEqual([row['remainder_ns'] for row in rows], [85, 95])
            self.assertEqual(rows[0]['stages']['reader_read'], [4, 90])
            self.assertNotIn('reader_read', rows[0]['exclusive_ns'])
            self.assertEqual(attempt['read_ahead'], {'read': 4, 'transferred': 4, 'applied': 4, 'max_depth': 4})
    def test_nested_windows_and_final_partial_window(self):
        ns = [0]
        with TemporaryDirectory() as work, patch('core.archive_profile.perf_counter_ns', side_effect=lambda: ns[0]):
            path = Path(work) / 'profile-windows.jsonl'
            profile = ArchiveProfile(path, interval_ns=30)

            def clock():
                ns[0] = 5

                def build():
                    ns[0] = 30
                    profile.maybe_flush()
                    ns[0] = 41

                profile.call('clock_build', build)
                ns[0] = 50

            profile.call('clock_prepare', clock)
            ns[0] = 55
            (path.parent / 'profile.json').write_text(json.dumps(profile.finish()))
            result, rows, _ = attempt_profile(path, dict(job=1, attempt=1))
            self.assertEqual(result['stages'], {'clock_prepare': [1, 50], 'clock_build': [1, 36]})
            self.assertEqual([row['end_ns'] - row['start_ns'] for row in rows], [30, 25])
            self.assertEqual([row['exclusive_ns']['clock_prepare'] for row in rows], [5, 9])
            self.assertEqual([row['remainder_ns'] for row in rows], [0, 5])

    def test_retry_coverage_counts_unique_frames_and_requires_each_attempt(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for attempt, start, end in [(1, 0, 4), (2, 2, 5)]:
                directory = root / str(attempt)
                directory.mkdir()
                (directory / 'attempt.json').write_text(json.dumps(dict(run=attempt, settings=dict(profiling=True))))
                profile = ArchiveProfile(directory / 'profile-windows.jsonl')
                profile.details['resume_count'] = start
                profile.switch('count')
                if attempt == 2:
                    profile.frame(1, None, profile.started)
                for index in range(start, end):
                    profile.frame(index, index, profile.started, 0, {})
                (directory / 'profile.json').write_text(json.dumps(profile.finish()))
            report = dict(id=19, processed_frame=5, runs=2, checkpoint={'postgres': {'processed_source_frames': 5}})
            result, rows = profiles_for(root, report)
            self.assertEqual(result['issues'], [])
            self.assertEqual(result['unique_covered_frames'], 5)
            self.assertEqual(sum(row['frames'] for row in rows), 7)
            self.assertEqual(sum(row['warmup_frames'] for row in rows), 1)
            self.assertEqual(sum(row['scenes'].get('0', {}).get('frame', [0])[0] for row in rows), 7)
            (root / '1' / 'profile-windows.jsonl').write_text('{"token":"private"}\n')
            result, rows = profiles_for(root, report)
            self.assertTrue(any('job 19, attempt 1' in issue for issue in result['issues']))
            self.assertTrue(any('coverage' in issue for issue in result['issues']))
            self.assertNotIn('private', json.dumps(rows))
