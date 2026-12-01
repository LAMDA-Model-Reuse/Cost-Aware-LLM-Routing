"""Exact uniform-alpha PIR; separate from discrete-lambda PIR."""
import numpy as np


def integrated_true_utility(qp, cp, q, c):
    """Integrate the true utility of the predicted maximizer, per request.

    All costs are already on the shared scale. For each candidate, intersect
    the intervals on which its predicted line beats each competing line.
    Identical lines are resolved by model order. Isolated ties have zero area.
    """
    n, m = q.shape
    integral = np.zeros(n)
    coverage = np.zeros(n)
    for j in range(m):
        left = np.zeros(n)
        right = np.ones(n)
        for k in range(m):
            if k == j:
                continue
            # Predicted utility advantage of j over k at alpha=0 and alpha=1.
            d0 = qp[:, j] - qp[:, k]
            d1 = cp[:, k] - cp[:, j]
            dominated = (d0 <= 0) & (d1 <= 0) & ((d0 < 0) | (d1 < 0) | (k < j))
            right[dominated] = 0
            enters = (d0 < 0) & (d1 > 0)
            leaves = (d0 > 0) & (d1 < 0)
            left[enters] = np.maximum(left[enters], d0[enters] / (d0[enters] - d1[enters]))
            right[leaves] = np.minimum(right[leaves], d0[leaves] / (d0[leaves] - d1[leaves]))
        width = np.maximum(right - left, 0)
        midpoint = (right + left) / 2
        integral += width * ((1 - midpoint) * q[:, j] - midpoint * c[:, j])
        coverage += width
    np.testing.assert_allclose(coverage, 1., atol=1e-12, rtol=0)
    return integral


def normalized_pir(qp, raw_cp, q, raw_c):
    """Mean oracle utility loss for a uniform preference on [0, 1]."""
    qp, raw_cp, q, raw_c = [np.asarray(a, dtype=float) for a in (qp, raw_cp, q, raw_c)]
    if q.ndim != 2 or not q.size or not all(a.shape == q.shape for a in (qp, raw_cp, raw_c)):
        raise ValueError('Expected matching nonempty request-by-model matrices.')
    c_min, c_max = raw_c.min(), raw_c.max()
    if not c_max > c_min or not np.all((0 <= q) & (q <= 1)):
        raise ValueError("Expected positive cost range and unit-interval quality")
    if not all(np.isfinite(a).all() for a in (raw_c, qp, raw_cp)):
        raise ValueError("Nonfinite costs or predictions")
    c = (raw_c - c_min) / (c_max - c_min)
    cp = (raw_cp - c_min) / (c_max - c_min)
    regret = integrated_true_utility(q, c, q, c) - integrated_true_utility(qp, cp, q, c)
    if regret.min() < -1e-12 or regret.max() > 1 + 1e-12:
        raise ValueError("Invalid normalized regret")
    return regret.mean()
