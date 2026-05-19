from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careermatch.tracking import _flatten, _numeric_metrics, log_run


class TrackingTests(unittest.TestCase):
    def test_flatten_nested_config(self) -> None:
        self.assertEqual(
            _flatten("", {"ranker": {"epochs": 10}, "tags": ["a", "b"]}),
            {"ranker.epochs": 10, "tags": "[\"a\", \"b\"]"},
        )

    def test_numeric_metrics_filters_non_numeric(self) -> None:
        self.assertEqual(_numeric_metrics({"a": 1, "b": 2.5, "c": "x", "d": True}), {"a": 1.0, "b": 2.5})

    def test_log_run_writes_local_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_run(Path(tmpdir), "unit", {"metric": 1.0}, {"param": "value"}, {"local": True})
            self.assertTrue((Path(tmpdir) / "runs.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
