"""Exact fractional allocation and deterministic scalarization kernels."""
import numpy as np
from .._validation import matrices, one_hot


def preference_choices(q, c, lam):
    """Choose the cheapest utility maximizer from validated prediction matrices."""
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lambda must be finite and nonnegative.")
    utility = q - lam * c
    # Cheapest maximizer: deterministic, cost-efficient tie-breaking.
    return np.argmin(np.where(utility == utility.max(axis=1, keepdims=True), c, np.inf), axis=1)


def preference_policy(quality, cost, lam):
    q, c = matrices(quality, cost)
    return one_hot(preference_choices(q, c, lam), q.shape[1])


def budget_policy(quality, cost, budget):
    """Strict B policy; return None if any query has no feasible candidate."""
    q, c = matrices(quality, cost)
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative.")
    eligible = c <= budget
    feasible_rows = eligible.any(axis=1)
    if not feasible_rows.all():
        return None, float(1 - feasible_rows.mean())
    utility = np.where(eligible, q, -np.inf)
    choices = np.argmin(np.where(utility == utility.max(axis=1, keepdims=True), c, np.inf), axis=1)
    return one_hot(choices, q.shape[1]), 0.0


class GlobalAllocator:
    """Exact fractional multiple-choice knapsack via per-row concave hulls.

Randomization is per query. The budget bounds expected batch-average cost,
not every sampled realization. No assumptions on calibrated quality are made.
"""
    def __init__(self, quality, cost):
        self.q, self.c = matrices(quality, cost)
        self.starts, segments = [], []
        for row, (q, c) in enumerate(zip(self.q, self.c)):
            # Ascending cost, descending quality, then stable candidate id.
            order = sorted(range(len(q)), key=lambda j: (c[j], -q[j], j))
            hull = []
            best = -np.inf
            for j in order:
                if hull and c[j] == c[hull[-1]]:
                    continue
                if q[j] <= best:
                    continue
                best = q[j]
                while len(hull) >= 2:
                    a, b = hull[-2:]
                    if (q[b]-q[a])*(c[j]-c[b]) > (q[j]-q[b])*(c[b]-c[a]):
                        break
                    hull.pop()
                hull.append(j)
            self.starts.append(hull[0])
            for a, b in zip(hull, hull[1:]):
                dc = c[b] - c[a]
                segments.append(((q[b]-q[a])/dc, row, a, b, dc))
        self.segments = sorted(segments, key=lambda s: -s[0])
        self.minimum_total = float(self.c[np.arange(len(self.q)), self.starts].sum())

    def policy(self, budget):
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("Budget must be finite and nonnegative.")
        remaining = len(self.q) * budget - self.minimum_total
        if remaining < -1e-10 * max(1, self.minimum_total):
            return None
        remaining = max(0.0, remaining)
        weights = one_hot(self.starts, self.q.shape[1])
        for _, row, a, b, dc in self.segments:
            if remaining <= 0:
                break
            fraction = min(1.0, remaining / dc)
            weights[row, a] -= fraction
            weights[row, b] += fraction
            remaining = max(0.0, remaining - dc * fraction)
            if fraction < 1:
                break
        return weights
