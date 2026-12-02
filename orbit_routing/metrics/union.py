"""Union-domain AUC with explicit boundary and aggregation rules.

Outside observations: zero on the left, endpoint on the right. The jump at
the first observation has zero area: do not interpolate a fictitious ramp.
"""
import numpy as np
import pandas as pd


def union_areas(points, low, high, *, duplicate='mean'):
    if not np.isfinite([low, high]).all() or not low < high:
        raise ValueError('AUC requires a nonempty finite interval')
    if duplicate not in ['mean', 'max']:
        raise ValueError('Unsupported duplicate-cost rule')
    curve = points[['mean_cost', 'mean_quality']].dropna().groupby('mean_cost').mean_quality.agg(duplicate).sort_index()
    if len(curve) == 0 or not np.isfinite(curve.to_numpy()).all():
        raise ValueError('AUC requires finite observed points')
    x, y = curve.index.to_numpy(), curve.to_numpy()
    left, right = max(low, x[0]), min(high, x[-1])
    line = 0.
    if right > left:
        nodes = np.r_[left, x[(x > left) & (x < right)], right]
        line = float(np.trapezoid(np.interp(nodes, x, y), nodes))
    line += max(0., high-max(low, x[-1]))*y[-1]
    edges = np.unique(np.r_[low, x[(x > low) & (x < high)], high])
    ids = x.searchsorted(edges[:-1], side='right')-1
    heights = np.where(ids >= 0, np.maximum.accumulate(y)[np.maximum(ids, 0)], 0.)
    frontier = float(np.dot(np.diff(edges), heights))
    width = high-low
    left_fraction = np.clip((x[0]-low)/width, 0., 1.)
    right_fraction = np.clip((high-x[-1])/width, 0., 1.)
    return dict(cost_min=float(low), cost_max=float(high), observed_min=float(x[0]), observed_max=float(x[-1]),
                connected_AUC=line, AUC=frontier, connected_nAUC=line/width, nAUC=frontier/width,
                left_zero_fraction=float(left_fraction), right_endpoint_fraction=float(right_fraction),
                observed_fraction=float(max(0., 1-left_fraction-right_fraction)), duplicate_cost=duplicate)


def seed_union_statistics(curves, *, duplicate='mean'):
    rows = []
    group_fields = ['seed'] + (['mode'] if 'mode' in curves else [])
    for key, frame in curves.groupby(group_fields, sort=True):
        if not isinstance(key, tuple): key = (key,)
        low, high = frame.mean_cost.min(), frame.mean_cost.max()
        for method, curve in frame.groupby('method', sort=False):
            rows.append(dict(zip(group_fields, key), method=method,
                             **union_areas(curve, low, high, duplicate=duplicate)))
    return pd.DataFrame(rows)


def summarize_five_seeds(frame, columns, groups=('mode', 'method')):
    if frame.duplicated([*groups, 'seed']).any() or not frame.groupby(list(groups)).size().eq(5).all():
        raise ValueError('Expected five distinct seeds per method and mode.')
    result = frame.groupby(list(groups))[columns].agg(['mean', 'std', 'count'])
    result.columns = ['_'.join(col) for col in result.columns]
    for col in columns:
        result.loc[result[col+'_count'].ne(5), [col+'_mean', col+'_std']] = np.nan
    return result.reset_index()
