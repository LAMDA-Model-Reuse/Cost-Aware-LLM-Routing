"""Exercise shared and native-override evaluation paths without downloading data."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from methods.mlp import MLPRouter
from methods.CarrotRouter import CarrotRouter


class ObjectiveIntegrationTest(unittest.TestCase):
    def test_shared_and_carrot_paths_export_same_predictions(self):
        for cls in (MLPRouter, CarrotRouter):
            with self.subTest(router=cls.__name__), tempfile.TemporaryDirectory() as directory:
                router = cls.__new__(cls)
                router.args = {
                    "method": cls.__name__, "dataset": {"name": "fixture"},
                    "evaluation": {"objectives": True, "lambdas": [0, 1],
                                   "budgets": [0, 0.5, 1], "output_dir": directory},
                }
                router.seed = 42
                router.model_list = ["a", "b"]
                router._training_cost_bounds = None
                router.mu_steps = 3
                router.test_df = pd.DataFrame({
                    "prompt": ["first", "second"],
                    "model_0_performance": [0, 0], "model_1_performance": [1, 1],
                    "model_0_cost": [0, 0], "model_1_cost": [1, 1],
                })
                native_points = []
                router.cal_metrics = lambda points: native_points.extend(points)
                q, c = np.array([[0, 1], [0, 1]]), np.array([[0, 1], [0, 1]])
                router._evaluate_predictions(q, c)
                paths = list(Path(directory).rglob("*.json"))
                self.assertEqual(len(paths), 1)
                report = json.loads(paths[0].read_text())
                self.assertEqual({r["mode"] for r in report["results"]}, {"P", "B", "G"})
                self.assertEqual(len(report["test_fingerprint"]), 64)
                self.assertTrue(native_points)
                with np.load(paths[0].with_suffix(".npz"), allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["perf_pred"], q)
                    self.assertEqual(saved["model_list"].tolist(), ["a", "b"])
                    self.assertEqual(len(saved["sample_ids"]), 2)


if __name__ == "__main__":
    unittest.main()
