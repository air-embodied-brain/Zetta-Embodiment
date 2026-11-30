"""Producer episode lengths must not leak into the runtime chunk size."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "native_converter", Path(__file__).resolve().parents[1] /
    "scripts/deployment/prepare_native_portable_scene.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class RunLimitsTest(unittest.TestCase):
    def test_producer_episode_length_is_not_chunk_length(self):
        task = {"execution_steps": 200, "max_steps": 600}
        provenance = {}
        converter.adapt_run_limits(task, provenance, steps=180, actions_per_chunk=30)
        self.assertEqual(task, {"execution_steps": 30, "max_steps": 180})
        self.assertEqual(provenance, {"producer_execution_steps": 200, "producer_max_steps": 600})

    def test_invalid_limits_are_rejected(self):
        for steps, chunk in [(0, 30), (180, 0), (180, 33)]:
            with self.subTest(steps=steps, chunk=chunk), self.assertRaises(ValueError):
                converter.adapt_run_limits({}, {}, steps=steps, actions_per_chunk=chunk)


if __name__ == "__main__":
    unittest.main()
