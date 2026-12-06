"""Scenario metrics with explicit denominators and undefined-value semantics."""
import numpy as np

from ..decision.fractional import ACRAllocator


def prediction_metrics(predictions, truth):
    truth.check_alignment(predictions)
    result = {}
    for name,pred,true in [('quality',predictions.quality,truth.quality),('cost',predictions.cost,truth.cost)]:
        delta = pred-true
        result[name+'_mae'] = float(np.abs(delta).mean())
        result[name+'_rmse'] = float(np.sqrt(np.square(delta).mean()))
    return result


def score_decision(decision, truth, *, predictions=None, acr_oracle=None):
    truth.check_alignment(decision)
    if predictions is not None:
        truth.check_alignment(predictions)
    result = dict(mode=decision.mode,parameter=decision.parameter,status=decision.status,
                  assigned=decision.weights is not None,mean_quality=None,mean_cost=None)
    keys = {'MCR':['regret','OA'], 'ICR':['IBVR','IBVM','FQR','FSE'], 'ACR':['AOG','ABV','ABU']}
    result.update(dict.fromkeys(keys[decision.mode]))
    if decision.weights is None:
        return result
    q,c,w,z = truth.quality,truth.cost,decision.weights,decision.parameter
    row_q,row_c = (w*q).sum(axis=1),(w*c).sum(axis=1)
    result.update(mean_quality=float(row_q.mean()),mean_cost=float(row_c.mean()))
    if decision.mode=='MCR':
        utility = q-z*c
        best = utility.max(axis=1)
        result['regret'] = float((best-(w*utility).sum(axis=1)).mean())
        result['OA'] = float((w*(utility==best[:,None])).sum(axis=1).mean())
    elif decision.mode=='ICR':
        if not decision.integer:
            raise ValueError('The request-budget protocol requires integer model choices.')
        eligible = (c<=z).any(axis=1)
        covered = eligible & (row_c<=z)
        n = int(eligible.sum());m = int(covered.sum())
        result.update(eligible_requests=n,covered_requests=m)
        if n:
            result['IBVR'] = float((row_c[eligible]>z).mean())
            result['IBVM'] = float(np.maximum(row_c[eligible]-z,0).mean())
            if predictions is not None:
                result['FSE'] = float(((predictions.cost[eligible]<=z)!=(c[eligible]<=z)).mean())
        if m:
            oracle_q = np.where(c<=z,q,-np.inf).max(axis=1)
            result['FQR'] = float((oracle_q[covered]-row_q[covered]).mean())
    else:
        oracle = acr_oracle if acr_oracle is not None else ACRAllocator(q,c)
        # Oracle input must be the same truth; a cached unrelated oracle is invalid.
        if not np.array_equal(oracle.q,q) or not np.array_equal(oracle.c,c):
            raise ValueError('The ACR oracle and scoring outcomes must align.')
        weights = oracle.policy(z)
        optimum = None if weights is None else float((weights*q).sum()/len(q))
        met = bool(row_c.mean()<=z)
        result.update(actual_budget_met=met,oracle_fractional_quality=optimum,
                      AOG=optimum-float(row_q.mean()) if met and optimum is not None else None,
                      ABV=float(max(row_c.mean()-z,0)),ABU=float(row_c.mean()/z) if z>0 else None)
    return result


def integrated_preference_regret(regrets, *, weights=None):
    """E_lambda[R_MCR(lambda)] on an explicitly supplied discrete preference measure."""
    regrets = np.asarray(regrets,dtype=float)
    if regrets.ndim!=1 or not len(regrets) or not np.isfinite(regrets).all() or np.any(regrets < -1e-12):
        raise ValueError('Preference regrets must be a nonempty finite nonnegative vector.')
    if weights is None:
        return float(regrets.mean())
    weights = np.asarray(weights,dtype=float)
    if weights.shape!=regrets.shape or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
        raise ValueError('Preference weights must align, be finite and nonnegative, and have positive total mass.')
    return float(np.average(regrets,weights=weights))
