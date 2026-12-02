"""Prediction-only dense sweeps and lossless, compact integer allocations.

An allocation recipe records the actual chosen prefix, omitted/extra upgrade,
feasible witness and any MILP replacement. Decoding copies these recorded choices;
it does not optimize again and does not need either predictions or ground truth.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dense import BatchFrontier
from .fractional import ACRAllocator, mcr_choices
from .intervals import selection_intervals
from .._validation import one_hot
from ..modes import MODES, MODE_SCHEMA_VERSION
from .._compat import read_mode


def _grid(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any() or (np.diff(values) <= 0).any():
        raise ValueError('Expected a strictly increasing, finite, nonnegative parameter grid.')
    return values


def _icr_choices(payload, grid, requests):
    """Decode already recorded request/model threshold events in bounded memory."""
    row, model, start = (payload[key] for key in ('event_row', 'event_model', 'event_start'))
    first = np.searchsorted(grid, start)
    active = first < len(grid)
    event = np.full((len(grid), requests), -1, dtype=np.int32)
    np.maximum.at(event, (first[active], row[active]), np.flatnonzero(active))
    np.maximum.accumulate(event, axis=0, out=event)
    if (event < 0).any():
        raise ValueError('Incomplete budget allocation schedule.')
    return model[event]


def _schedule(q, c):
    row, _, model, start, stop = selection_intervals(q, c, cheapest_fallback=True)
    return dict(event_row=row, event_model=model, event_start=start, event_stop=stop)


def icr_prediction_means(q, c, grid, payload=None):
    """Compute only predicted witness statistics; cost event order is frozen."""
    grid = _grid(grid)
    payload = _schedule(q, c) if payload is None else payload
    row, model, start = (payload[key] for key in ('event_row', 'event_model', 'event_start'))
    order = np.lexsort((start, row))
    r, chosen, starts = row[order], model[order], start[order]
    first = np.r_[True, r[1:] != r[:-1]]
    result = {'parameter': grid}
    for name, matrix in [('mean_predicted_cost', c), ('mean_predicted_quality', q)]:
        if name == 'mean_predicted_quality':
            lo, hi = np.searchsorted(grid, start), np.searchsorted(grid, payload['event_stop'])
            values = matrix[row, model]
            result[name] = np.cumsum((np.bincount(lo, weights=values, minlength=len(grid)+1)
                                     - np.bincount(hi, weights=values, minlength=len(grid)+1))[:-1])/len(q)
            continue
        values = matrix[r, chosen]
        previous = np.r_[0., values[:-1]]
        previous[first] = 0.
        increments = np.bincount(np.searchsorted(grid, starts), weights=values-previous, minlength=len(grid)+1)
        result[name] = np.cumsum(increments[:-1])/len(q)
    return pd.DataFrame(result)


@dataclass
class AllocationSweep:
    mode: str
    parameters: np.ndarray
    query_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    payload: dict

    def __post_init__(self):
        self.parameters = _grid(self.parameters)
        if self.mode not in MODES or not self.query_ids or not self.model_ids:
            raise ValueError('Invalid allocation sweep identity.')

    @property
    def assigned(self):
        return self.payload.get('assigned', np.ones(len(self.parameters), dtype=bool))

    def choices(self, start=0, stop=None):
        stop = len(self.parameters) if stop is None else stop
        if not 0 <= start <= stop <= len(self.parameters):
            raise IndexError('Allocation slice outside parameter grid.')
        n = len(self.query_ids)
        if start == stop:
            return np.empty((0, n), dtype=np.int32)
        if self.mode == 'MCR':
            if 'choices' in self.payload:
                return self.payload['choices'][start:stop].copy()
            return _icr_choices(self.payload, self.parameters[start:stop], n)
        if self.mode == 'ICR':
            return _icr_choices(self.payload, self.parameters[start:stop], n)
        p = self.payload
        result = np.full((stop-start, n), -1, dtype=np.int32)
        if 'oracle_target_score' in p:
            active = np.flatnonzero(p['assigned'][start:stop])
            scores = p['oracle_target_score'][start:stop][active].copy()
            for row in range(n-1,-1,-1):
                model = p['score_parent_model'][p['score_parent_offset'][row]+scores].astype(int)
                if np.any(model>=len(self.model_ids)):
                    raise ValueError('Oracle backtracking encountered an unreachable state.')
                result[active,row] = model
                scores -= p['score_values'][row,model]
            if np.any(scores!=0):
                raise ValueError('Oracle backtracking did not terminate at the empty prefix.')
            return result
        global_ids = np.flatnonzero(p['assigned'])
        local = np.flatnonzero((global_ids >= start) & (global_ids < stop))
        current = p['starts'].copy()
        applied = 0
        for i in local[np.argsort(p['ends'][local], kind='stable')]:
            end = int(p['ends'][i])
            for j in range(applied, end):
                current[p['segment_row'][j]] = p['segment_new'][j]
            applied = end
            choices = current.copy()
            for name, key in [('omitted', 'segment_old'), ('extra', 'segment_new')]:
                j = p[name][i]
                if j >= 0:
                    choices[p['segment_row'][j]] = p[key][j]
            result[global_ids[i]-start] = choices
        witness_local = local[p['use_witness'][local]]
        if len(witness_local):
            thresholds = p['witness_parameter'][witness_local]
            from_budget = thresholds >= 0
            result[global_ids[witness_local[~from_budget]]-start] = p['starts']
            if from_budget.any():
                values, inverse = np.unique(thresholds[from_budget], return_inverse=True)
                decoded = _icr_choices(p, values, n)
                result[global_ids[witness_local[from_budget]]-start] = decoded[inverse]
        for i, choices in zip(p['override_point'], p['override_choices']):
            point = global_ids[i]
            if start <= point < stop:
                result[point-start] = choices
        return result

    def weights(self, index):
        if not self.assigned[index]:
            return None
        return one_hot(self.choices(index, index+1)[0], len(self.model_ids))

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        metadata = dict(schema_version=MODE_SCHEMA_VERSION, mode=self.mode, query_ids=self.query_ids, model_ids=self.model_ids,
                        encoding='integer-choice-recipe-v1')
        np.savez_compressed(path, parameters=self.parameters, metadata_json=np.asarray(json.dumps(metadata)), **self.payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            metadata = json.loads(str(arrays['metadata_json']))
            if metadata['schema_version'] not in (1, MODE_SCHEMA_VERSION) or metadata['encoding'] != 'integer-choice-recipe-v1':
                raise ValueError('Unknown allocation encoding.')
            payload = {key: arrays[key] for key in arrays.files if key not in {'parameters', 'metadata_json'}}
            mode = read_mode(metadata['mode']) if metadata['schema_version'] == 1 else metadata['mode']
            return cls(mode, arrays['parameters'], tuple(metadata['query_ids']), tuple(metadata['model_ids']), payload)


def mcr_sweep(predictions, grid):
    grid = _grid(grid)
    choices = np.stack([mcr_choices(predictions.quality, predictions.cost, value) for value in grid])
    return AllocationSweep('MCR', grid, predictions.query_ids, predictions.model_ids, dict(choices=choices))


def icr_sweep(predictions, grid):
    return AllocationSweep('ICR', _grid(grid), predictions.query_ids, predictions.model_ids,
                           _schedule(predictions.quality, predictions.cost))


def acr_sweep(predictions, grid, *, tolerance=None):
    """Certify all feasible integer budgets using only predicted Q and C."""
    grid = _grid(grid)
    q, c = predictions.quality, predictions.cost
    tolerance = 1/len(q) if tolerance is None else float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Quality tolerance must be finite and nonnegative.')
    schedule = _schedule(q, c)
    allocator = ACRAllocator(q, c)
    minimum = allocator.minimum_total/len(q)
    assigned = grid >= minimum
    if not assigned.any():
        payload = dict(schedule, assigned=assigned, starts=np.asarray(allocator.starts),
                       ends=np.empty(0, dtype=int), use_witness=np.empty(0, dtype=bool),
                       override_point=np.empty(0, dtype=int), override_choices=np.empty((0,len(q)), dtype=int))
        certificate = pd.DataFrame(dict(parameter=grid, assigned=assigned))
        return AllocationSweep('ACR', grid, predictions.query_ids, predictions.model_ids, payload), certificate
    stats = icr_prediction_means(q, c, grid, schedule)
    cheapest = dict(parameter=-1., mean_predicted_cost=minimum,
                    mean_predicted_quality=q[np.arange(len(q)), allocator.starts].mean())
    candidates = pd.concat([stats, pd.DataFrame([cheapest])], ignore_index=True)
    candidates = candidates.sort_values(['mean_predicted_cost', 'mean_predicted_quality'], ascending=[True, False]).drop_duplicates('mean_predicted_cost')
    candidates = candidates.loc[candidates.mean_predicted_quality.cummax().diff().fillna(1)>0]
    indexes = np.searchsorted(candidates.mean_predicted_cost, grid[assigned], side='right')-1
    if (indexes < 0).any():
        raise ValueError('Missing feasible witness.')
    witnesses = candidates.iloc[indexes]
    frontier = BatchFrontier(allocator)
    certificate, recipe = frontier.integer(witnesses, tolerance, budgets=grid[assigned], return_recipe=True)
    if (certificate.integer_gap > tolerance).any():
        raise RuntimeError('Integer solver did not certify every requested budget.')
    recipe.update(schedule, assigned=assigned, witness_parameter=witnesses.parameter.to_numpy())
    certificate = certificate.set_index('parameter').reindex(grid).rename_axis('parameter').reset_index()
    certificate['assigned'] = assigned
    certificate['quality_tolerance'] = tolerance
    return AllocationSweep('ACR', grid, predictions.query_ids, predictions.model_ids, recipe), certificate


def pooled_budget_grid(predictions):
    """Union all methods' native ICR/ACR budgets, then sample min(ICR count,ACR count) ranks."""
    budgets, means = [], []
    for p in predictions:
        native = np.unique(p.cost)
        stats = icr_prediction_means(p.quality, p.cost, native)
        budgets.append(native)
        means.append(np.unique(stats.mean_predicted_cost))
    b, g = (np.unique(np.concatenate(values)) for values in (budgets, means))
    pool = np.union1d(b, g)
    index = np.rint(np.linspace(0, len(pool)-1, min(len(b), len(g)))).astype(int)
    return pool[index], dict(ICR_union=len(b), ACR_union=len(g), ICR_ACR_union=len(pool), sampled=len(index),
                             sampling='Exact unions; mixed ICR/ACR sorted ranks; min(ICR count,ACR count); equal point weights')
