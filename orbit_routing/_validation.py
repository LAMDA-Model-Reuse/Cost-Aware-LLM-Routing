"""Shared numerical contracts; no dependencies on routers or benchmark loaders."""
import numpy as np


def matrices(quality, cost):
    q, c = np.asarray(quality, dtype=np.float64), np.asarray(cost, dtype=np.float64)
    if q.ndim != 2 or q.shape != c.shape or not all(q.shape):
        raise ValueError('Quality and cost must have the same nonempty (N, M) shape.')
    if not np.isfinite(q).all() or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError('Quality/cost must be finite and costs nonnegative.')
    return q, c


def parameter(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative.')
    return value


def one_hot(choices, model_count):
    choices = np.asarray(choices)
    if choices.ndim != 1 or choices.dtype.kind not in 'iu' or np.any((choices < 0) | (choices >= model_count)):
        raise ValueError('Model choices must be a one-dimensional array of valid integer indices.')
    weights = np.zeros((len(choices), model_count), dtype=np.float64)
    weights[np.arange(len(choices)), choices] = 1.
    return weights
