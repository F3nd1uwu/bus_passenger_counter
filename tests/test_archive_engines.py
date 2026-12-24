from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import archive_engines as engines


class ArchiveEngineTests(unittest.TestCase):
    def test_batch_four_keeps_legacy_engines_and_verifies_a_second_load(self):
        sizes = [[size, 3, 480, 640] for size in (1, 2, 3, 4)]
        calls = []

        def warm(_cfg, stage, batch=1):
            calls.append(batch)
            for model in ('yolo', 'reid'):
                (stage / model).mkdir(exist_ok=True)
                engine = stage / model / 'graph.engine'
                if not engine.exists():
                    engine.write_bytes(bytes((batch,)))
            return {'yolo': {'verified_input_shapes': sizes}} if batch == 4 else {}

        with tempfile.TemporaryDirectory() as work, \
                patch.object(engines, 'fingerprint', side_effect=lambda cfg, batch=1: str(batch)*64), \
                patch.object(engines, 'warm_models', side_effect=warm):
            root = Path(work)
            one, _ = engines.prepare(root, None)
            four, _ = engines.prepare(root, None, 4)
            self.assertEqual(calls, [1, 4, 4])
            self.assertEqual(one['files']['reid/graph.engine'], four['files']['reid/graph.engine'])
            self.assertNotEqual(one['files']['yolo/graph.engine'], four['files']['yolo/graph.engine'])
            self.assertEqual(engines.prepare(root, None, 4)[0], four)
            self.assertEqual(engines.prepare(root, None)[0], one)

    def test_interrupted_warmup_and_three_new_jobs_reuse_one_generation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / 'shared'
            interrupted = root / '.warm-interrupted'
            interrupted.mkdir(parents=True)
            (interrupted / 'yolo.engine').write_bytes(b'incomplete')

            def warm(cfg, stage):
                for model in ('yolo', 'reid'):
                    (stage / model).mkdir()
                    (stage / model / 'graph.engine').write_bytes(model.encode())
                return {}

            with patch.object(engines, 'fingerprint', return_value='a' * 64), \
                    patch.object(engines, 'warm_models', side_effect=warm) as build:
                original, reused = engines.prepare(root, None)
                self.assertFalse(reused)
                self.assertFalse(interrupted.exists())
                self.assertEqual(engines.prepare(root, None), (original, True))
                for job in ('8', '19', '31'):
                    target = Path(work) / job
                    manifest, before = engines.copy_for_attempt(root, None, target)
                    self.assertEqual(manifest, original)
                    engines.verify_attempt(target, before)
                    (target / 'yolo' / 'graph.engine').write_bytes(b'rebuilt')
                    with self.assertRaises(engines.EngineCacheError):
                        engines.verify_attempt(target, before)
                self.assertEqual(build.call_count, 1)
                self.assertEqual(engines.ready_generation(root, None)[1], original)
                generation = root / original['key']
                (generation / 'reid' / 'graph.engine').unlink()
                self.assertFalse(engines.prepare(root, None)[1])
                self.assertEqual(build.call_count, 2)
