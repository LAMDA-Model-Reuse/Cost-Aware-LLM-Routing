"""Score recorded allocations without passing true outcomes into decision makers."""
import numpy as np
import pandas as pd

from .dense import budget_protocol, interval_sum
from ..decision.dense import BatchFrontier
from ..decision.fractional import ACRAllocator


def realized_means(plan, matrix):
    """Apply a recorded allocation to one outcome matrix, without rerouting."""
    if matrix.shape != (len(plan.query_ids), len(plan.model_ids)):
        raise ValueError('Outcome shape differs from allocation identity.')
    p, n = plan.payload, len(matrix)
    if plan.mode == 'MCR' and 'choices' in p:
        return matrix[np.arange(n), p['choices']].mean(axis=1)
    if plan.mode == 'ICR' or (plan.mode == 'MCR' and 'event_row' in p):
        values = matrix[p['event_row'], p['event_model']]
        return interval_sum(plan.parameters, p['event_start'], p['event_stop'], values)/n
    if 'oracle_target_score' in p:
        result = np.full(len(plan.parameters),np.nan)
        for start in range(0,len(result),256):
            stop=min(start+256,len(result))
            choices=plan.choices(start,stop)
            active=plan.assigned[start:stop]
            result[start:stop][active]=matrix[np.arange(n),choices[active]].mean(axis=1)
        return result
    result = np.full(len(plan.parameters), np.nan)
    if not plan.assigned.any():
        return result
    initial = matrix[np.arange(n), p['starts']].sum()
    delta = matrix[p['segment_row'], p['segment_new']]-matrix[p['segment_row'], p['segment_old']]
    prefix = (initial+np.r_[0., np.cumsum(delta)])/n
    values = prefix[p['ends']].copy()
    for name, sign in [('omitted', -1), ('extra', 1)]:
        active = p[name] >= 0
        values[active] += sign*delta[p[name][active]]/n
    use = p['use_witness']
    thresholds = p['witness_parameter'][use]
    unique, inverse = np.unique(thresholds[thresholds >= 0], return_inverse=True)
    witnesses = np.full(len(thresholds), initial/n)
    if len(unique):
        means = interval_sum(unique, p['event_start'], p['event_stop'], matrix[p['event_row'], p['event_model']])/n
        witnesses[thresholds >= 0] = means[inverse]
    values[use] = witnesses
    for index, choices in zip(p['override_point'], p['override_choices']):
        values[index] = matrix[np.arange(n), choices].mean()
    result[plan.assigned] = values
    return result


def score_sweep(plan, truth, predictions, *, oracle=None):
    truth.check_alignment(plan)
    truth.check_alignment(predictions)
    q, c, grid = truth.quality, truth.cost, plan.parameters
    means = {key:realized_means(plan, matrix) for key, matrix in [('mean_quality',q), ('mean_cost',c)]}
    result = pd.DataFrame(dict(parameter=grid, assigned=plan.assigned, **means))
    if plan.mode == 'MCR':
        rows = np.arange(len(q))
        regrets, agreements = [], []
        for index, value in enumerate(grid):
            chosen = plan.choices(index,index+1)[0]
            utility = q-value*c
            optimum, selected = utility.max(axis=1), utility[rows, chosen]
            regrets.append((optimum-selected).mean())
            agreements.append((optimum == selected).mean())
        result['regret'], result['OA'] = regrets, agreements
    elif plan.mode == 'ICR':
        scored = budget_protocol(grid, predictions.quality, predictions.cost, q, c, full_batch=True)
        for key in scored:
            if key not in result:
                result[key] = scored[key]
    else:
        oracle = BatchFrontier(ACRAllocator(q,c)) if oracle is None else oracle
        if not np.array_equal(oracle.allocator.q,q) or not np.array_equal(oracle.allocator.c,c):
            raise ValueError('Oracle outcomes differ from the evaluation truth.')
        optimum = oracle.fractional(grid)
        met = plan.assigned & (result.mean_cost <= grid)
        result['oracle_fractional_quality'] = optimum
        result['actual_budget_met'] = np.where(plan.assigned, met.astype(float), np.nan)
        result['AOG'] = np.where(met, optimum-result.mean_quality, np.nan)
        result['ABV'] = (result.mean_cost-grid).clip(lower=0)
        result['ABU'] = result.mean_cost/np.where(grid>0,grid,np.nan)
        if result.AOG.dropna().lt(-1e-10).any():
            raise ValueError('A feasible allocation exceeds the true fractional oracle.')
    return result
