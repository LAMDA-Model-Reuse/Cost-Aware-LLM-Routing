"""Prediction-only threshold schedules for per-request budget routing."""
import numpy as np

def selection_intervals(estimate_q, estimate_c, *, cheapest_fallback=False):
    """List [start, stop) thresholds where a request selects a particular model."""
    if cheapest_fallback:
        # ORBIT argmax ties choose the first model. Unique ranks preserve that order.
        model_ids = np.broadcast_to(np.arange(estimate_c.shape[1]), estimate_c.shape)
        estimate_q = np.argsort(np.lexsort((-model_ids, estimate_q), axis=1), axis=1)
    order = np.lexsort((-estimate_q, estimate_c), axis=1)
    sorted_q = np.take_along_axis(estimate_q, order, axis=1)
    best = np.maximum.accumulate(sorted_q, axis=1)
    changes = np.c_[np.ones(len(best), dtype=bool), sorted_q[:, 1:] > best[:, :-1]]
    row, column = np.nonzero(changes)
    model = order[row, column]
    start = estimate_c[row, model]
    stop = np.r_[np.where(row[:-1] == row[1:], start[1:], np.inf), np.inf]
    if cheapest_fallback:
        requests = np.arange(len(order))
        row = np.r_[requests, row]
        column = np.r_[np.full(len(order), -1), column]
        model = np.r_[estimate_c.argmin(axis=1), model]
        start, stop = np.r_[np.zeros(len(order)), start], np.r_[estimate_c.min(axis=1), stop]
    return row, column, model, start, stop
