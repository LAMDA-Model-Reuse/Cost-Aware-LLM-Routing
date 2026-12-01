"""Controlled P/B/G runtime from predictions through dense float64 allocations."""
import itertools
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pandas as pd

from .._validation import matrices
from ..decision import integer as routing_global
from ..decision.dense import BatchFrontier
from ..decision.fractional import GlobalAllocator, preference_choices, preference_policy
from ..decision.intervals import selection_intervals
from ..datasets.archive import load_study, sha256
from .._artifacts import transactional_output
from ..datasets.io import load_run
from .study import environment

def budget_choices(q, c, budgets):
    """Group per-request switches by the first grid point at or after the switch."""
    row, _, model, start, _ = selection_intervals(q, c, cheapest_fallback=True)
    first = budgets.searchsorted(start)
    active = first < len(budgets)
    event = np.full((len(budgets), len(q)), -1)
    # The fallback precedes each request's changes, and its changes are ordered.
    np.maximum.at(event, (first[active], row[active]), np.flatnonzero(active))
    np.maximum.accumulate(event, axis=0, out=event)
    return model[event]

def global_choices(q, c, budgets):
    frontier = BatchFrontier(GlobalAllocator(q, c))
    # Compute all starting assignments from scratch for this sweep. The cheapest
    # policy is always available, even when a request-level fallback overspends.
    candidates = np.vstack((frontier.allocator.starts, budget_choices(q, c, budgets)))
    rows = np.arange(len(q))
    costs = c[rows, candidates].mean(axis=1)
    qualities = q[rows, candidates].mean(axis=1)
    best = np.where(costs <= budgets[:, None], qualities, -np.inf).argmax(axis=1)
    witnesses = pd.DataFrame(dict(mean_predicted_cost=costs[best],
                                  mean_predicted_quality=qualities[best]))
    certificate, choices = frontier.integer(witnesses, 1 / len(q),
                                            budgets=budgets, witness_choices=candidates[best])
    return choices, certificate

def sweep(mode, q, c, grid):
    certificate = None
    if mode == "G":
        choices, certificate = global_choices(q, c, grid)
    else:
        q, c = matrices(q, c)
        if mode == "P":
            choices = np.stack([preference_choices(q, c, lam) for lam in grid])
        else:
            choices = budget_choices(q, c, grid)
    # Identical allocation, type, layout and final writes for all three modes.
    weights = np.zeros((len(grid), *q.shape), dtype=np.float64)
    np.put_along_axis(weights, choices[:, :, None], 1., axis=2)
    return weights, certificate

def references(q, c, preferences, budgets):
    p = np.stack([preference_policy(q, c, lam).argmax(axis=1) for lam in preferences])
    b = []
    for budget in budgets:
        allowed = c <= budget
        choices = np.where(allowed, q, -np.inf).argmax(axis=1)
        b.append(np.where(allowed.any(axis=1), choices, c.argmin(axis=1)))
    # Independent fractional-policy evaluation, outside the timed calls.
    alloc = GlobalAllocator(q, c)
    upper = np.array([(alloc.policy(budget) * q).sum() / len(q) for budget in budgets])
    return {"P": p, "B": np.stack(b), "G": upper}

def validate(mode, q, c, budgets, weights, certificate, reference):
    assert weights.shape == (len(budgets), *q.shape)
    assert weights.dtype == np.float64 and weights.flags.c_contiguous
    assert np.all((weights == 0) | (weights == 1)) and np.all(weights.sum(axis=2) == 1)
    choices = weights.argmax(axis=2)
    if mode in ("P", "B"):
        np.testing.assert_array_equal(choices, reference)
        return np.nan
    rows = np.arange(len(q))
    spent, quality = c[rows, choices].mean(axis=1), q[rows, choices].mean(axis=1)
    np.testing.assert_allclose(spent, certificate.mean_predicted_cost, atol=1e-12, rtol=0)
    np.testing.assert_allclose(quality, certificate.mean_predicted_quality, atol=1e-12, rtol=0)
    gap = certificate.quality_upper_bound.to_numpy() - quality
    assert np.all(spent <= budgets + 1e-12) and np.all(gap >= -1e-12)
    assert np.all(gap <= 1 / len(q) + 1e-12)
    assert np.all(certificate.quality_upper_bound <= reference + 1e-12)
    np.testing.assert_allclose(certificate.quality_upper_bound[~certificate.milp_called],
                               reference[~certificate.milp_called], atol=1e-12, rtol=0)
    return gap.max()


@transactional_output
def benchmark_study(source, evaluation, output, *, points=50, budget_domain='common_feasible'):
    from threadpoolctl import threadpool_limits
    if not isinstance(points,int) or points < 2:
        raise ValueError('At least two parameter points are required.')
    if budget_domain not in {'common_feasible','common_active'}:
        raise ValueError('budget_domain must be common_feasible or common_active.')
    source,evaluation,output=Path(source),Path(evaluation),Path(output)
    manifest=load_study(source)
    evaluated=json.loads((evaluation/'manifest.json').read_text())
    if evaluated.get('status')!='complete' or evaluated.get('source_manifest_sha256')!=sha256(source/'manifest.json'):
        raise ValueError('Runtime budgets must come from a completed replay of this same prediction study.')
    output.mkdir(parents=True,exist_ok=False)
    affinity=os.sched_getaffinity(0) if hasattr(os,'sched_getaffinity') else None
    if affinity is not None:os.sched_setaffinity(0,{min(affinity)})
    records,grids,coverage=[],{},[]
    try:
        with threadpool_limits(limits=1):
            for seed in manifest['seeds']:
                runs={method:load_run(source/'predictions'/f'{method}_seed{seed}.npz')[0] for method in manifest['methods']}
                lower=[p.cost.min(1).mean() for p in runs.values()]
                upper=[np.where(p.quality==p.quality.max(1,keepdims=True),p.cost,np.inf).min(1).mean() for p in runs.values()]
                available=pd.read_csv(evaluation/f'seed{seed}/shared_budget_grid.csv',float_precision='round_trip').parameter.to_numpy()
                ceiling=min(upper) if budget_domain=='common_active' else max(upper)
                available=available[(available>=max(lower))&(available<=ceiling)]
                if len(available)<points:
                    raise ValueError(f'Seed {seed}: only {len(available)} budgets in {budget_domain} domain; '
                                     'common_active can be empty when one method saturates below another method\'s minimum feasible cost.')
                budgets=available[np.linspace(0,len(available)-1,points).round().astype(int)]
                lambdas=np.geomspace(min(manifest['lambdas']),max(manifest['lambdas']),points)
                grid={'P':lambdas,'B':budgets,'G':budgets}
                grids[str(seed)]={k:v.tolist() for k,v in grid.items()}
                for method,minimum,saturation in zip(runs,lower,upper):
                    coverage.append(dict(seed=seed,method=method,minimum_feasible_budget=minimum,
                                         quality_saturation_budget=saturation,
                                         active_points=int((budgets<saturation).sum()),saturated_points=int((budgets>=saturation).sum()),
                                         points=points,budget_domain=budget_domain))
                rng=np.random.default_rng(seed);methods=list(runs);rng.shuffle(methods)
                for method in methods:
                    prediction=runs[method]
                    q,c=np.ascontiguousarray(prediction.quality),np.ascontiguousarray(prediction.cost)
                    reference=references(q,c,lambdas,budgets)
                    orders=list(itertools.permutations(('P','B','G')));rng.shuffle(orders)
                    for repeat,order in enumerate([('P','B','G'),*orders]):
                        for position,mode in enumerate(order):
                            with patch.object(routing_global,'milp',wraps=routing_global.milp) as highs:
                                start=perf_counter_ns()
                                weights,certificate=sweep(mode,q,c,grid[mode])
                                duration=perf_counter_ns()-start
                            gap=validate(mode,q,c,budgets,weights,certificate,reference[mode])
                            if repeat:
                                records.append(dict(seed=seed,method=method,mode=mode,repeat=repeat,position=position,
                                                    sweep_ms=duration/1e6,ms_per_point=duration/(points*1e6),
                                                    highs_calls=highs.call_count,max_certificate_gap=gap))
                            del weights,certificate
                    print(f'Timed {method} seed={seed}',flush=True)
            hardware=environment()
    finally:
        if affinity is not None:os.sched_setaffinity(0,affinity)
    data=pd.DataFrame(records)
    data.to_csv(output/'timing_repeats.csv',index=False)
    pd.DataFrame(coverage).to_csv(output/'budget_coverage.csv',index=False)
    # Seed, not the timing repeat, is the unit used for the final mean/sample SD.
    per_seed=data.groupby(['seed','method','mode']).agg(ms_per_point=('ms_per_point','mean'),
                 repeat_std=('ms_per_point','std'),median_ms_per_point=('ms_per_point','median'),
                 highs_calls=('highs_calls','sum'),max_certificate_gap=('max_certificate_gap','max')).reset_index()
    per_seed.to_csv(output/'timing_by_seed.csv',index=False)
    summary=per_seed.groupby(['method','mode'])[['ms_per_point','median_ms_per_point']].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(output/'timing_mean_std.csv')
    config=dict(schema_version=1,status='complete',source_manifest_sha256=sha256(source/'manifest.json'),
                timing_scope='In-memory float64 predictions and fixed grids through fresh preprocessing, scanning, solving and complete dense float64 one-hot matrices',
                excluded='Prediction, grid construction, validation, metrics and file I/O',
                points=points,threads=1,warmup_sweeps=1,balanced_repeats=6,integer_tolerance='1/N',budget_domain=budget_domain,
                budget_rule='Sample sorted ranks from the shared B/G pool, above all minimum feasible costs and through the largest quality-saturation cost' if budget_domain=='common_feasible' else 'Intersection of all methods\' active intervals',
                parameter_grids=grids,environment=hardware,
                artifact_hashes={p.name:sha256(p) for p in output.iterdir() if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(config,indent=2)+'\n')
    return dict(output=str(output),formal_repeats=len(data))
