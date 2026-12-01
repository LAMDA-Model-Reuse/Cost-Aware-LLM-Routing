"""Eight real router fits on offline schema fixtures, with P/B/G enabled."""
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
from scripts.checks.smoke_all_methods import _prepare, _run


class EightRouterObjectiveSmokeTest(unittest.TestCase):
    def test_eight_routers_train_predict_and_evaluate_all_objectives(self):
        previous = Path.cwd()
        threads = torch.get_num_threads()
        logger = logging.getLogger()
        level = logger.level
        try:
            torch.set_num_threads(1)
            logger.setLevel(logging.INFO)
            with tempfile.TemporaryDirectory(prefix="orbit-eight-objectives-") as tmp:
                directory = Path(tmp)
                os.chdir(ROOT)
                base = _prepare(directory, real=False, benchmarks=["XRouteBench"])["XRouteBench"]
                base["evaluation"] = {
                    "objectives": True, "modes": ["P", "B", "G"],
                    "lambdas": [0, 1], "budgets": [0, 0.01, 1],
                    # Keep objective dicts separate from the native curve scanner.
                    "output_dir": str(directory / "objective_reports"),
                }
                os.chdir(directory)
                for method in ["CarrotRouter", "mlp", "knn", "GraphRouter", "SaveRouter", "UniRoute", "EmbedLLM", "MIRT"]:
                    with self.subTest(method=method):
                        result = _run(base, method, directory, directory / "unused", None, False)
                        self.assertEqual(result["status"], "PASS")
                paths = list((directory / "objective_reports").rglob("*.json"))
                self.assertEqual(len(paths), 8)
                reports = [json.loads(p.read_text()) for p in paths]
                self.assertEqual(len({r["test_fingerprint"] for r in reports}), 1)
                for report in reports:
                    self.assertEqual({r["mode"] for r in report["results"]}, {"P", "B", "G"})
                    self.assertEqual({r["variant"] for r in report["results"]},
                                     {"predicted", "oracle", "quality_error_only", "cost_error_only"})
        finally:
            os.chdir(previous)
            torch.set_num_threads(threads)
            logger.setLevel(level)


if __name__ == "__main__":
    unittest.main()
