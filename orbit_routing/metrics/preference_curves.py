"""Evaluate exact preference intervals separately from their construction."""
import numpy as np
import pandas as pd
from ..decision.preference_curve import preference_intervals


def full_preference_curve(qp, cp, q, c, *, return_schedule=False):
    q, c = np.asarray(q, dtype=float), np.asarray(c, dtype=float)
    payload = preference_intervals(qp, cp)
    if q.shape != np.shape(qp) or c.shape != q.shape or not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('Outcome matrices must match the prediction shape and be finite.')
    n = len(q)
    rows, models, starts, stops = (payload[key] for key in ('event_row','event_model','event_start','event_stop'))
    first = np.r_[True, rows[1:] != rows[:-1]]
    thresholds, ids = np.unique(starts, return_inverse=True)
    result = {"lambda": thresholds}
    for name, truth in (("mean_cost", c), ("mean_quality", q)):
        values = truth[rows, models]
        previous = np.r_[0., values[:-1]]
        previous[first] = 0.
        increments = np.bincount(ids, weights=values - previous, minlength=len(thresholds))
        result[name] = np.cumsum(increments) / n
    frame = pd.DataFrame(result)
    if return_schedule:
        return frame, dict(event_row=rows, event_model=models, event_start=starts, event_stop=stops)
    return frame

def sampled_curve(qp, cp, q, c, grid):
    rows, points = np.arange(len(q)), []
    for lam in grid:
        utility = qp - lam * cp
        chosen = np.argmin(np.where(utility == utility.max(axis=1, keepdims=True), cp, np.inf), axis=1)
        points.append((lam, c[rows, chosen].mean(), q[rows, chosen].mean()))
    return pd.DataFrame(points, columns=["lambda", "mean_cost", "mean_quality"])
