"""Exercise current timing grids and seed aggregation through the public runner."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import sha256
from orbit_routing.datasets.io import save_run
from orbit_routing.experiments.timing import benchmark_study
from orbit_routing.schemas import GroundTruth, Predictions


def timing_fixture(root):
    source, evaluation = root / 'source', root / 'evaluation'
    (source / 'predictions').mkdir(parents=True)
    evaluation.mkdir()
    ids = dict(query_ids=('q',), model_ids=('cheap', 'quality'))
    q = np.array([[0., 1.]])
    truth = GroundTruth(q, [[.1, .2]], **ids, cost_unit='USD')
    runs = []
    for seed in range(42, 47):
        folder = evaluation / f'seed{seed}'
        folder.mkdir()
        pd.DataFrame({'parameter': np.linspace(0, 1, 101)}).to_csv(folder / 'shared_budget_grid.csv', index=False)
        for method, costs in [('A', [[.1, .2]]), ('B', [[.4, .8]])]:
            relative = f'predictions/{method}_seed{seed}.npz'
            save_run(source / relative, Predictions(q, costs, **ids), truth, dict(method=method, seed=seed))
            runs.append(dict(method=method, seed=seed, path=relative, sha256=sha256(source / relative)))
    manifest = dict(schema_version=1, methods=['A', 'B'], seeds=list(range(42, 47)),
                    models=list(ids['model_ids']), runs=runs, data_files={}, lambdas=[.01, 10.])
    (source / 'manifest.json').write_text(json.dumps(manifest))
    (evaluation / 'manifest.json').write_text(json.dumps(dict(
        status='complete', source_manifest_sha256=sha256(source / 'manifest.json'))))
    return source, evaluation


class TimingTests(unittest.TestCase):
    def test_disjoint_active_ranges_keep_feasible_budgets_and_seed_sd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, evaluation = timing_fixture(root)
            calls = itertools.count()

            def clock():
                call = next(calls)
                measurement, end = divmod(call, 2)
                seed_index = measurement // (2 * 7 * 3)
                repeat = (measurement % (7 * 3)) // 3
                return measurement * 1_000_000_000 + end * ((seed_index + 1) * 1_000_000 + repeat * 100_000)

            with patch('orbit_routing.experiments.timing.perf_counter_ns', side_effect=clock):
                result = benchmark_study(source, evaluation, root / 'timing', points=5)
            self.assertEqual(result['formal_repeats'], 5 * 2 * 6 * 3)
            coverage = pd.read_csv(root / 'timing/budget_coverage.csv')
            self.assertTrue(coverage.loc[coverage.method.eq('A'), 'saturated_points'].eq(5).all())
            saved = json.loads((root / 'timing/manifest.json').read_text())
            for grid in saved['parameter_grids'].values():
                self.assertEqual(grid['B'], grid['G'])
                self.assertEqual(len(set(grid['B'])), 5)
                self.assertGreaterEqual(min(grid['B']), .4)
                self.assertLessEqual(max(grid['B']), .8)
            summary = pd.read_csv(root / 'timing/timing_mean_std.csv')
            seed_means = np.arange(1, 6) / 5 + .07
            np.testing.assert_allclose(summary.ms_per_point_mean, seed_means.mean())
            np.testing.assert_allclose(summary.ms_per_point_std, seed_means.std(ddof=1))
            self.assertTrue(summary.ms_per_point_count.eq(5).all())

    def test_empty_active_intersection_fails_without_completed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, evaluation = timing_fixture(root)
            with self.assertRaisesRegex(ValueError, 'common_active'):
                benchmark_study(source, evaluation, root / 'timing', points=5, budget_domain='common_active')
            self.assertFalse((root / 'timing').exists())


if __name__ == '__main__':
    unittest.main()
