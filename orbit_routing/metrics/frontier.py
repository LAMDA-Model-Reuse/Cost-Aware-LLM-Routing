"""Observed step frontiers and connected-curve areas are separate statistics."""
import numpy as np


def frontier_metrics(cost, quality, low, high, *, duplicate_cost='max'):
    x,y = np.asarray(cost,dtype=float),np.asarray(quality,dtype=float)
    if x.ndim!=1 or y.shape!=x.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(x<0):
        raise ValueError('Observed costs and qualities must be aligned finite vectors, with nonnegative costs.')
    if not np.isfinite(low) or not np.isfinite(high) or not 0<=low<high:
        raise ValueError('AUC requires a finite common cost interval with 0 <= low < high.')
    if duplicate_cost not in {'max','mean'}:
        raise ValueError('duplicate_cost must be max (observed frontier) or mean (historical plotting protocol).')
    unique,inverse = np.unique(x,return_inverse=True)
    if duplicate_cost=='mean':
        values = np.bincount(inverse,weights=y)/np.bincount(inverse)
    else:
        values = np.full(len(unique),-np.inf)
        np.maximum.at(values,inverse,y)
    x,y = unique,values
    result = dict(cost_min=float(low),cost_max=float(high),duplicate_cost=duplicate_cost,
                  AUC=None,nAUC=None,connected_AUC=None,connected_nAUC=None,
                  frontier_status='lower_bound_not_covered',connected_status='interval_not_covered')
    if x[0]>low:
        return result
    edges = np.r_[low,x[(x>low)&(x<high)],high]
    best = np.maximum.accumulate(y)
    area = float(np.dot(np.diff(edges),best[x.searchsorted(edges[:-1],side='right')-1]))
    result.update(AUC=area,nAUC=area/(high-low),frontier_status='ok')
    if x[-1]>=high:
        line = float(np.trapezoid(np.interp(edges,x,y),edges))
        result.update(connected_AUC=line,connected_nAUC=line/(high-low),connected_status='ok')
    return result
