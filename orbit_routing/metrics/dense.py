"""Exact interval-based scoring of dense ICR sweeps; no router or training imports."""
import numpy as np
import pandas as pd
from ..decision.intervals import selection_intervals

def interval_sum(grid, start, stop, values):
    """Sum interval weights at every grid point, including the left boundary."""
    lo = np.searchsorted(grid, start)
    hi = np.searchsorted(grid, stop)
    size = len(grid) + 1
    return np.cumsum((np.bincount(lo, weights=values, minlength=size)
                      - np.bincount(hi, weights=values, minlength=size))[:-1])

def ratio(num, denom):
    return np.divide(num, denom, out=np.full(len(denom), np.nan), where=denom > 0)

def budget_protocol(grid, qp, cp, q, c, *, full_batch=False):
    grid = np.asarray(grid)
    cheapest = c.min(axis=1)
    eligible = np.searchsorted(np.sort(cheapest), grid, side="right")
    row, _, model, start, stop = selection_intervals(qp, cp, cheapest_fallback=full_batch)
    if full_batch:
        # Means and ACR budget witnesses use all requests. Feasibility diagnostics below
        # condition on requests with a truly affordable candidate, as specified for ICR.
        full_means = {
            name: interval_sum(grid, start, stop, matrix[row, model]) / len(q)
            for name, matrix in (("mean_cost", c), ("mean_quality", q), ("mean_predicted_quality", qp))
        }
        # Apply only actual cost increments, so unchanged policies have identical budgets.
        order = np.lexsort((start, row))
        r, selected = row[order], model[order]
        costs = cp[r, selected]
        previous = np.r_[0., costs[:-1]]
        previous[np.r_[True, r[1:] != r[:-1]]] = 0.
        increments = np.bincount(np.searchsorted(grid, start[order]), weights=costs-previous,
                                 minlength=len(grid)+1)
        full_means["mean_predicted_cost"] = np.cumsum(increments[:-1]) / len(q)
    start = np.maximum(start, cheapest[row])
    active = start < stop
    row, model, start, stop = (a[active] for a in (row, model, start, stop))
    quality, cost = q[row, model], c[row, model]
    answered = interval_sum(grid, start, stop, np.ones(len(row)))
    actual_cost = interval_sum(grid, start, stop, cost)
    actual_quality = interval_sum(grid, start, stop, quality)

    over_stop = np.minimum(stop, cost)
    over = start < over_stop
    violations = interval_sum(grid, start[over], over_stop[over], np.ones(over.sum()))
    over_cost = interval_sum(grid, start[over], over_stop[over], cost[over])
    covered = answered - violations

    # An item's feasibility differs on [min(C, C_hat), max(C, C_hat)).
    lo = np.maximum(np.minimum(c, cp), cheapest[:, None])
    hi = np.maximum(c, cp)
    mismatch = lo < hi
    mistakes = interval_sum(grid, lo[mismatch], hi[mismatch], np.ones(mismatch.sum()))

    # Intersect valid routed choices with the true per-request oracle schedule.
    valid_start = np.maximum(start, cost)
    valid = valid_start < stop
    oracle_row, oracle_col, oracle_model, oracle_start, oracle_stop = selection_intervals(q, c)
    # Padding slots represent empty intervals.
    ref_lo, ref_hi, ref_q = np.full(c.shape, np.inf), np.zeros(c.shape), np.zeros_like(q)
    ref_index = (oracle_row, oracle_col)
    ref_lo[ref_index], ref_hi[ref_index] = oracle_start, oracle_stop
    ref_q[ref_index] = q[oracle_row, oracle_model]
    lo = np.maximum(valid_start[valid, None], ref_lo[row[valid]])
    hi = np.minimum(stop[valid, None], ref_hi[row[valid]])
    choices, refs = np.nonzero(lo < hi)
    diff = ref_q[row[valid][choices], refs] - quality[valid][choices]
    regret = interval_sum(grid, lo[choices, refs], hi[choices, refs], diff)
    return pd.DataFrame({
        **(full_means if full_batch else {}),
        "parameter": grid, "eligible_requests": eligible, "routed_requests": answered.astype(int),
        "covered_requests": covered.astype(int), "actual_total_cost": actual_cost,
        "actual_cost": ratio(actual_cost, answered),
        "actual_quality": ratio(actual_quality, answered), "IBVR": ratio(violations, eligible),
        "IBVM": ratio(np.maximum(0, over_cost - grid * violations), eligible),
        "FQR": ratio(np.maximum(0, regret), covered), "FSE": ratio(mistakes, eligible * c.shape[1]),
        "budget_hit_rate": ratio(covered, eligible),
        "abstention_rate": ratio(eligible - answered, eligible),
    })
