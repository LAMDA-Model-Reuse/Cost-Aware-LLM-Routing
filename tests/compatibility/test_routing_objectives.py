import unittest
import numpy as np
from scipy.optimize import linprog

from utils.routing_objectives import (
    GlobalAllocator, budget_policy, evaluate_objectives, preference_policy,
)


class RoutingObjectivesTest(unittest.TestCase):
    def test_preference_and_budget_have_different_optima(self):
        q, c = [[0, 0.4, 1]], [[0, 0.6, 1]]
        policy, rate = budget_policy(q, c, 0.6)
        self.assertEqual(policy.argmax(axis=1).tolist(), [1])
        self.assertEqual(rate, 0)
        # The middle model is unsupported by any linear preference.
        for lam in np.linspace(0, 3, 100):
            self.assertNotEqual(preference_policy(q, c, lam).argmax(), 1)

    def test_global_can_reallocate_budget_between_queries(self):
        q, c = np.array([[0, 1], [0, 0.1]]), np.array([[0, 1], [0, 1]])
        weights = GlobalAllocator(q, c).policy(0.5)
        self.assertAlmostEqual((weights*q).sum()/2, 0.5)
        self.assertAlmostEqual((weights*c).sum()/2, 0.5)
        b, _ = budget_policy(q, c, 0.5)
        self.assertEqual(float((b*q).sum()), 0)

    def test_randomized_boundary_and_equal_cost_ties(self):
        q, c = np.array([[0, 1, 0.5]]), np.array([[0, 2, 0]])
        allocator = GlobalAllocator(q, c)
        np.testing.assert_allclose(allocator.policy(1), [[0, 0.5, 0.5]])
        np.testing.assert_allclose(allocator.policy(0), [[0, 0, 1]])
        np.testing.assert_allclose(allocator.policy(3), [[0, 1, 0]])

    def test_infeasibility_is_not_hidden_by_fallback(self):
        self.assertIsNone(GlobalAllocator([[1, 2]], [[1, 2]]).policy(0.5))
        policy, rate = budget_policy([[1, 2]], [[1, 2]], 0.5)
        self.assertIsNone(policy)
        self.assertEqual(rate, 1)

    def test_global_matches_independent_linear_program(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            n, m = 5, 4
            q = rng.normal(size=(n, m))
            c = rng.integers(0, 8, size=(n, m)).astype(float)
            budget = c.min(axis=1).mean() + rng.random()*3
            weights = GlobalAllocator(q, c).policy(budget)
            lp = linprog(-q.ravel(), A_ub=c.reshape(1, -1), b_ub=[n*budget],
                         A_eq=np.kron(np.eye(n), np.ones((1, m))), b_eq=np.ones(n),
                         bounds=(0, 1), method="highs")
            self.assertTrue(lp.success)
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-9)
            self.assertGreaterEqual(weights.min(), -1e-9)
            self.assertLessEqual((weights*c).sum(), n*budget + 1e-8)
            self.assertAlmostEqual((weights*q).sum(), -lp.fun, places=8)

    def test_oracle_and_cost_error_violations(self):
        q, c = np.array([[0, 1], [0, 1]]), np.array([[0, 1], [0, 1]])
        config = {"lambdas": [0, 1], "budgets": [0.5], "ablations": True}
        report = evaluate_objectives(q, c/10, q, c, config)
        for r in report["results"]:
            if r["variant"] == "oracle" and r["status"] == "ok":
                self.assertAlmostEqual(r["oracle_gap"], 0)
            if r["variant"] == "predicted" and r["mode"] == "B":
                self.assertEqual(r["budget_violation_rate"], 1)
                self.assertFalse(r["realized_feasible"])
            if r["variant"] == "predicted" and r["mode"] == "G":
                self.assertAlmostEqual(r["budget_excess"], 0.5)

    def test_invalid_inputs(self):
        for q, c in [([], []), ([[1]], [[-1]]), ([[float('nan')]], [[0]])]:
            with self.assertRaises(ValueError):
                GlobalAllocator(q, c)


if __name__ == "__main__":
    unittest.main()
