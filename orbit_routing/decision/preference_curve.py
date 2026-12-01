"""Enumerate all preference switches, including signed raw cost predictions."""
import numpy as np

def preference_intervals(qp, cp):
    """Enumerate every open selection interval for lambda in [0, infinity).

    Intersect pairwise line inequalities, allowing negative predicted costs.
    Isolated ties use the right limit (cheapest maximizer); identical lines
    use model order. This stage has no access to actual outcomes.
    """
    qp, cp = [np.asarray(a, dtype=float) for a in (qp, cp)]
    if qp.ndim != 2 or not qp.size or cp.shape != qp.shape or not all(np.isfinite(a).all() for a in (qp, cp)):
        raise ValueError("Expected finite matching matrices")
    n, m = qp.shape
    rows, models, starts, stops = [], [], [], []
    for j in range(m):
        lo, hi = np.zeros(n), np.full(n, np.inf)
        for k in range(m):
            if j == k:
                continue
            dq, dc = qp[:, j] - qp[:, k], cp[:, j] - cp[:, k]
            crossing = np.divide(dq, dc, out=np.zeros(n), where=dc != 0)
            hi = np.where(dc > 0, np.minimum(hi, crossing), hi)
            lo = np.where(dc < 0, np.maximum(lo, crossing), lo)
            impossible = (dc == 0) & ((dq < 0) | ((dq == 0) & (k < j)))
            hi[impossible] = -np.inf
        valid = hi > lo
        rows.extend(np.flatnonzero(valid))
        models.extend([j] * int(valid.sum()))
        starts.extend(lo[valid])
        stops.extend(hi[valid])
    rows, models = np.asarray(rows), np.asarray(models)
    starts, stops = np.asarray(starts), np.asarray(stops)
    order = np.lexsort((starts, rows))
    rows, models, starts, stops = [a[order] for a in (rows, models, starts, stops)]
    first = np.r_[True, rows[1:] != rows[:-1]]
    np.testing.assert_array_equal(rows[first], np.arange(n))
    np.testing.assert_array_equal(starts[first], 0.)
    np.testing.assert_allclose(stops[:-1][~first[1:]], starts[1:][~first[1:]],
                               atol=0., rtol=1e-13)
    assert np.isinf(stops[np.r_[first[1:], True]]).all()
    return dict(event_row=rows, event_model=models, event_start=starts, event_stop=stops)
