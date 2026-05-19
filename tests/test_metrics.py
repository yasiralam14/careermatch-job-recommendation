from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careermatch.metrics import map_at_k, mrr_at_k, ndcg_at_k, recall_at_k


class MetricsTests(unittest.TestCase):
    def test_ranking_metrics(self) -> None:
        ranked = ["a", "b", "c", "d"]
        relevant = {"a": 3, "c": 1, "x": 2}
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 3), 2 / 3)
        self.assertAlmostEqual(mrr_at_k(ranked, relevant, 3), 1.0)
        self.assertGreater(ndcg_at_k(ranked, relevant, 3), 0.0)
        self.assertGreater(map_at_k(ranked, relevant, 3), 0.0)


if __name__ == "__main__":
    unittest.main()

