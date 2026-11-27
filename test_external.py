import unittest

import numpy as np
import pandas as pd

from evaluate_external import align, beat_windows, choose


class ExternalEvaluationTests(unittest.TestCase):
    def test_matching_is_one_to_one_with_boundary(self):
        result = align(np.array([90, 100, 105, 210]), np.array([100, 200]), 10)
        np.testing.assert_array_equal(result, [-1, 0, -1, 1])

    def test_full_windows_use_seconds_at_native_sampling_rate(self):
        signal = np.arange(2570, dtype=float)
        samples, waves, rr = beat_windows(signal, np.array([20, 257, 514, 2560]), 257)
        np.testing.assert_array_equal(samples, [257, 514])
        self.assertEqual(waves.shape, (2, 64))
        self.assertAlmostEqual(waves[0, 0], 193)
        self.assertAlmostEqual(waves[0, -1], 372)
        self.assertEqual(rr.shape, (2, 6))

    def test_queues_share_budget_and_guarantee_minimum(self):
        ranked = pd.DataFrame({"record": ["A"] * 60 + ["B"] * 60})
        counts = {}
        for rule in ("Per-record", "Shared", "Minimum coverage + shared"):
            queue = choose(ranked, .10, rule)
            self.assertEqual(len(queue), 12)
            self.assertTrue(queue.index.is_unique)
            counts[rule] = int(queue.record.eq("B").sum())
        self.assertEqual(list(counts.values()), [6, 0, 3])


if __name__ == "__main__":
    unittest.main()
