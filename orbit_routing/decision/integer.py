"""Integer batch routing from predicted qualities and costs."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, kron, vstack

from .._validation import one_hot
from .fractional import GlobalAllocator


def integer_policy(allocator: GlobalAllocator, budget, time_limit, *, quality_tolerance=0.0):
    """Return an integer incumbent and a certified mean-quality upper bound."""
    q, c = allocator.q, allocator.c
    fractional = allocator.policy(budget)
    if fractional is None or allocator.minimum_total > len(q) * budget:
        return None, None, "infeasible"
    upper = float((fractional * q).sum() / len(q))
    choices = np.argmin(np.where(fractional > 0, c, np.inf), axis=1)
    incumbent = one_hot(choices, q.shape[1])
    if (incumbent * c).sum() > len(q) * budget:
        incumbent = one_hot(allocator.starts, q.shape[1])
    lower = float((incumbent * q).sum() / len(q))
    if lower >= upper - 1e-12:
        return incumbent, upper, "optimal"
    if upper - lower <= quality_tolerance:
        return incumbent, upper, "bounded"
    n, m = q.shape
    rows = kron(eye(n, format="csr"), np.ones((1, m)), format="csr")
    constraints = LinearConstraint(
        vstack([rows, csr_matrix(c.ravel()[None, :])], format="csc"),
        np.r_[np.ones(n), -np.inf], np.r_[np.ones(n), n * budget],
    )
    result = milp(-q.ravel(), integrality=np.ones(q.size), bounds=Bounds(0, 1),
                  constraints=constraints, options={"time_limit": time_limit, "mip_rel_gap": 0})
    dual = getattr(result, "mip_dual_bound", None)
    if dual is not None and np.isfinite(dual):
        upper = min(upper, -dual / n)
    if result.x is not None:
        candidate = one_hot(result.x.reshape(q.shape).argmax(axis=1), m)
        if (candidate * c).sum() <= n * budget and (candidate * q).sum() >= lower * n:
            incumbent = candidate
            lower = float((incumbent * q).sum() / n)
    upper = max(upper, lower)
    return incumbent, upper, "optimal" if upper - lower <= 1e-12 else "bounded"
