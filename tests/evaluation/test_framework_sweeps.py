"""Lossless allocation recipes, true-outcome independence and dense equivalence."""
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from orbit_routing.decision import BudgetDecision, PreferenceDecision
from orbit_routing.decision.fractional import GlobalAllocator
from orbit_routing.decision.sweeps import (AllocationSweep, budget_sweep, preference_sweep,
    global_sweep, budget_prediction_means, pooled_budget_grid)
from orbit_routing.metrics.dense import budget_protocol
from orbit_routing.metrics.oracles import ExactScoreOracle
from orbit_routing.metrics.sweeps import realized_means
from orbit_routing.schemas import Predictions


def prediction(q, c):
    return Predictions(q, c, tuple(f'q{i}' for i in range(len(q))), tuple(f'm{j}' for j in range(q.shape[1])))


class SweepTest(unittest.TestCase):
    def test_budget_and_preference_decode_every_point_and_slice(self):
        rng = np.random.default_rng(42)
        q, c = rng.integers(0, 3, (21, 5))*.5, rng.integers(0, 15, (21, 5))*.1
        p = prediction(q, c)
        grid = np.unique(np.r_[0., c.ravel(), 3.])
        for mode, sweep, maker in [('P', preference_sweep, PreferenceDecision()), ('B', budget_sweep, BudgetDecision())]:
            plan = sweep(p, grid)
            expected = np.stack([maker.solve(p, value).choices for value in grid])
            np.testing.assert_array_equal(plan.choices(), expected)
            for start in range(0, len(grid), 3):
                np.testing.assert_array_equal(plan.choices(start, min(start+3, len(grid))), expected[start:start+3])
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory)/'plan.npz'
                plan.save(target)
                restored = AllocationSweep.load(target)
                np.testing.assert_array_equal(restored.choices(), expected)
                np.testing.assert_array_equal(restored.weights(0), maker.solve(p, grid[0]).weights)

    def test_witness_statistics_preserve_legacy_float_order(self):
        rng = np.random.default_rng(46)
        q, c = rng.random((19, 6)), rng.random((19, 6))
        grid = np.unique(c)
        actual = budget_prediction_means(q, c, grid)
        legacy = budget_protocol(grid, q, c, q, c, full_batch=True)
        for key in ['mean_predicted_cost', 'mean_predicted_quality']:
            np.testing.assert_array_equal(actual[key], legacy[key])
        pooled, info = pooled_budget_grid([prediction(q,c)])
        b, g = np.unique(c), np.unique(legacy.mean_predicted_cost)
        union = np.union1d(b,g)
        expected = union[np.rint(np.linspace(0,len(union)-1,min(len(b),len(g)))).astype(int)]
        np.testing.assert_array_equal(pooled, expected)

    def test_global_recipes_and_certificates_against_exhaustive_search(self):
        rng = np.random.default_rng(192)
        for _ in range(10):
            q, c = rng.random((3,3)), rng.uniform(.1,3,(3,3))
            p = prediction(q,c)
            grid = np.r_[0., np.linspace(c.min(1).mean()+1e-6,c.max(1).mean()+.1,13)]
            plan, cert = global_sweep(p,grid,tolerance=1e-10)
            self.assertFalse(plan.assigned[0]); self.assertIsNone(plan.weights(0))
            chosen = plan.choices()
            for index in range(1,len(grid)):
                choices = chosen[index]
                quality = q[np.arange(len(q)), choices].mean()
                cost = c[np.arange(len(q)), choices].mean()
                best = max(q[np.arange(3), candidate].mean() for candidate in product(range(3),repeat=3)
                           if c[np.arange(3), candidate].mean() <= grid[index])
                self.assertAlmostEqual(quality,best,places=10)
                self.assertLessEqual(cost,grid[index]+1e-12)
                self.assertAlmostEqual(quality,cert.mean_predicted_quality.iloc[index],places=12)
                self.assertAlmostEqual(cost,cert.mean_predicted_cost.iloc[index],places=12)
            for start in range(0,len(grid),4):
                np.testing.assert_array_equal(plan.choices(start,min(start+4,len(grid))),chosen[start:start+4])
            with tempfile.TemporaryDirectory() as directory:
                plan.save(Path(directory)/'g.npz')
                np.testing.assert_array_equal(AllocationSweep.load(Path(directory)/'g.npz').choices(),chosen)

    def test_all_infeasible_and_no_hull_upgrades(self):
        p = prediction(np.ones((3,2)),np.ones((3,2)))
        plan, cert = global_sweep(p,[0.,.1])
        np.testing.assert_array_equal(plan.choices(),-np.ones((2,3),dtype=int))
        plan, cert = global_sweep(p,[0.,1.,2.])
        np.testing.assert_array_equal(plan.choices()[1:],np.zeros((2,3),dtype=int))

    def test_fresh_global_budget_uses_affordable_integer_assignment(self):
        q = np.array([[0., 1.], [0., .75]])
        c = np.array([[0., 2.], [0., 2.]])
        plan, certificate = global_sweep(prediction(q, c), [1.], tolerance=1e-8)
        weights = plan.weights(0)
        self.assertEqual(float((weights * c).sum() / 2), 1.)
        self.assertEqual(float((weights * q).sum() / 2), .5)
        self.assertEqual(certificate.parameter.iloc[0], 1.)

    def test_oracle_dynamic_program_records_every_chosen_model(self):
        rng=np.random.default_rng(731)
        for _ in range(8):
            q,c=rng.integers(0,3,(4,3))*.5,rng.uniform(.1,2,(4,3))
            p=prediction(q,c)
            oracle=ExactScoreOracle(q,c,retain_assignments=True)
            grid=np.unique(np.r_[0.,oracle.cost,3.])
            plan=oracle.allocations(grid,p.query_ids,p.model_ids)
            points=oracle.points(grid)
            np.testing.assert_allclose(realized_means(plan,q),points.mean_quality,atol=1e-12,rtol=0)
            np.testing.assert_allclose(realized_means(plan,c),points.mean_cost,atol=1e-12,rtol=0)
            for index in np.flatnonzero(plan.assigned):
                best=max(q[np.arange(4),candidate].mean() for candidate in product(range(3),repeat=4)
                         if c[np.arange(4),candidate].mean()<=grid[index]+1e-14)
                self.assertAlmostEqual(points.mean_quality.iloc[index],best,places=12)
            with tempfile.TemporaryDirectory() as folder:
                plan.save(Path(folder)/'oracle.npz')
                np.testing.assert_array_equal(AllocationSweep.load(Path(folder)/'oracle.npz').choices(),plan.choices())


if __name__ == '__main__':unittest.main()
