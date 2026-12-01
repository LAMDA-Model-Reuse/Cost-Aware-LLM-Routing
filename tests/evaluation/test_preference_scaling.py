import unittest

import numpy as np

from orbit_routing.metrics.preference import normalized_pir
from orbit_routing.metrics.preference_curves import full_preference_curve, sampled_curve
from orbit_routing.metrics.union import union_areas

SCALES = (.25, .5, 1., 2., 4.)


def frontier_nauc(curve, lower, upper):
    return union_areas(curve, lower, upper, duplicate='max')['nAUC']


class CostScalingTest(unittest.TestCase):
    def test_full_curve_matches_direct_routing_with_negative_costs_and_ties(self):
        rng = np.random.default_rng(142)
        qp = rng.integers(0, 8, (15, 5)).astype(float)
        cp = rng.integers(-5, 7, qp.shape).astype(float)
        qp[:, 1], cp[:, 1] = qp[:, 0], cp[:, 0]  # Identical lines.
        q, c = rng.random(qp.shape), rng.random(qp.shape)
        curve = full_preference_curve(qp, cp, q, c)
        switches = curve["lambda"].to_numpy()
        interior = np.r_[(switches[:-1] + switches[1:]) / 2, switches[-1] + 1]
        direct = sampled_curve(qp, cp, q, c, interior)
        np.testing.assert_allclose(curve[["mean_cost", "mean_quality"]],
                                   direct[["mean_cost", "mean_quality"]], atol=1e-14)
        for scale in SCALES:
            scaled = full_preference_curve(qp, cp * scale, q, c)
            np.testing.assert_allclose(scaled["lambda"] * scale, switches)
            np.testing.assert_array_equal(scaled[["mean_cost", "mean_quality"]],
                                          curve[["mean_cost", "mean_quality"]])

    def test_oracle_pir_analytic_and_nauc_invariant(self):
        q = np.array([[0., 1.], [0., 1.]])
        c = np.array([[2., 4.], [2., 3.]])
        baseline = full_preference_curve(q, c, q, c)
        self.assertAlmostEqual(frontier_nauc(baseline, 2., 3.5), 1 / 3)
        # Oracle's final policy remains feasible when learned-router cost caps
        # extend beyond its own maximum realized cost (3.5 here).
        self.assertAlmostEqual(frontier_nauc(baseline, 2., 4.), .5)
        for scale in SCALES:
            curve = full_preference_curve(q, c * scale, q, c)
            self.assertAlmostEqual(frontier_nauc(curve, 2., 3.5),
                                   frontier_nauc(baseline, 2., 3.5))
        # With one request the regret is exactly the area of a triangle
        # between the true switch alpha=1/2 and the predicted 1/(1+s).
        for scale in SCALES:
            expected = ((scale - 1) / (2 * (scale + 1))) ** 2
            self.assertAlmostEqual(normalized_pir(q[:1], c[:1] * scale, q[:1], c[:1]), expected)


if __name__ == "__main__":
    unittest.main()
