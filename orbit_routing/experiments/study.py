"""Replay every saved run on pooled P/B/G protocols without a training stack."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from ..datasets.archive import load_study, sha256
from .._artifacts import transactional_output
from ..datasets.io import load_run
from ..decision.dense import BatchFrontier
from ..metrics.oracles import ExactScoreOracle
from ..decision.fractional import GlobalAllocator
from ..decision.sweeps import preference_sweep, budget_sweep, global_sweep, pooled_budget_grid
from ..metrics import prediction_metrics, normalized_pir, frontier_metrics
from ..metrics.sweeps import score_sweep
from ..metrics.union import union_areas
from ..plotting.aggregate import cost_points, summarize_cost_bins
from ..schemas import Predictions


def environment():
    versions = {name:importlib.metadata.version(name) for name in ('numpy','scipy','pandas','pyarrow')}
    try:
        from scipy.optimize._highspy._core import HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH
        versions['HiGHS'] = f'{HIGHS_VERSION_MAJOR}.{HIGHS_VERSION_MINOR}.{HIGHS_VERSION_PATCH}'
    except ImportError:
        versions['HiGHS'] = 'Bundled with SciPy; build version unavailable through this SciPy interface'
    return dict(python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                logical_cpus=os.cpu_count(), packages=versions)


def _summary(points, mode):
    keys = {'P':['regret','OA'], 'B':['BVR','BVM','FQR','FSE'], 'G':['GOG','GBV','BU']}[mode]
    record = dict(points=len(points), assigned_points=int(points.assigned.sum()))
    for key in keys:
        record[key] = points[key].mean()
        record[key+'_defined'] = int(points[key].count())
    return record


def _study_areas(cost, quality, low, high, *, duplicate_cost):
    """An empty intersection is a missing study statistic, not an invalid run."""
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        return dict(cost_min=float(low), cost_max=float(high), duplicate_cost=duplicate_cost,
                    AUC=np.nan, nAUC=np.nan, connected_AUC=np.nan, connected_nAUC=np.nan,
                    frontier_status='no_common_cost_interval', connected_status='no_common_cost_interval')
    return frontier_metrics(cost, quality, low, high, duplicate_cost=duplicate_cost)


@transactional_output
def replay_study(source, output, *, integer_tolerance=None):
    source, output = Path(source), Path(output)
    manifest = load_study(source)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    identity = dict(schema_version=1, status='running', source_manifest_sha256=sha256(source/'manifest.json'),
                    methods=manifest['methods'], seeds=manifest['seeds'], models=manifest['models'],
                    cost_unit=manifest['cost_unit'], physical_cost_scale=manifest['physical_cost_scale'],
                    protocol_version='orbit-union-v2', primary_pir='uniform_alpha_minmax_raw_cost',
                    additional_pir='uniform_discrete_lambda', integer_tolerance='1/N' if integer_tolerance is None else float(integer_tolerance), solver_time_limit_seconds=.5,
                    auc_conventions={'nAUC':'Historical equal-cost mean pooling before the upper envelope',
                                     'frontier_nAUC':'Highest observed quality at each cost before the upper envelope',
                                     'domain':'Per-seed union of all eight routers and Oracle',
                                     'extension':'Zero below the first point; endpoint above the last; no fictitious ramp',
                                     'aggregation':'Per-seed areas, then seed mean and sample SD'},
                    oracle_curve='Exact integer half-point-score DP for G; true P/B decisions',
                    oracle_metric='Fractional randomized empirical oracle for GOG and Oracle BU',
                    environment=environment())
    if 'encoder' in manifest:
        identity['encoder'] = manifest['encoder']
    (output/'manifest.json').write_text(json.dumps(identity, indent=2)+'\n')
    summaries, integrals, grid_counts, curves = [], [], [], {}
    oracle, exact = None, None
    for seed in manifest['seeds']:
        runs = {method:load_run(source/'predictions'/f'{method}_seed{seed}.npz') for method in manifest['methods']}
        first_truth = next(iter(runs.values()))[1]
        for _, truth, _ in runs.values():
            first_truth.check_alignment(truth)
            np.testing.assert_array_equal(truth.quality, first_truth.quality)
            np.testing.assert_array_equal(truth.cost, first_truth.cost)
        if oracle is None:
            oracle = BatchFrontier(GlobalAllocator(first_truth.quality,first_truth.cost))
            exact = ExactScoreOracle(first_truth.quality,first_truth.cost,retain_assignments=True)
        grid, counts = pooled_budget_grid([value[0] for value in runs.values()])
        grid_counts.append(dict(seed=seed, **counts))
        target = output/f'seed{seed}'
        target.mkdir()
        pd.DataFrame(dict(parameter=grid)).to_csv(target/'shared_budget_grid.csv', index=False)
        gs, seed_summaries = {}, []
        for method, (predictions, truth, metadata) in runs.items():
            folder = target/method
            folder.mkdir()
            errors = prediction_metrics(predictions, truth)
            pir_alpha = float(normalized_pir(predictions.quality, predictions.raw_cost, truth.quality, truth.cost))
            for mode in ('P','B','G'):
                decision_start = perf_counter()
                certificate = None
                if mode == 'P':
                    plan = preference_sweep(predictions, manifest['lambdas'])
                elif mode == 'B':
                    plan = budget_sweep(predictions, grid)
                else:
                    plan, certificate = global_sweep(predictions, grid, tolerance=integer_tolerance)
                decision_seconds = perf_counter()-decision_start
                plan.save(folder/f'{mode}_allocations.npz')
                table = score_sweep(plan, truth, predictions, oracle=oracle)
                if certificate is not None:
                    for col in certificate:
                        if col not in table:
                            table[col] = certificate[col]
                    gs[method] = table[['assigned','GOG','GBV','BU']]
                table.to_parquet(folder/f'{mode}.parquet', index=False, compression='zstd')
                summary = dict(seed=seed, method=method, mode=mode, **errors, **_summary(table,mode),
                               decision_recipe_seconds=decision_seconds)
                if mode == 'P':
                    summary.update(PIR=pir_alpha, PIR_alpha=pir_alpha, PIR_lambda=float(table.regret.mean()))
                if mode == 'G':
                    summary.update(highs_calls=int(certificate.milp_called.eq(True).sum()) if 'milp_called' in certificate else 0,
                                   maximum_quality_gap=certificate.integer_gap.max() if 'integer_gap' in certificate else None)
                seed_summaries.append(summary)
                raw = table[['parameter','mean_cost','mean_quality']]
                curves[seed,mode,method] = cost_points(raw, len(truth.query_ids))
            print(f'Replayed {method} seed={seed}: {len(grid)} shared B/G budgets', flush=True)
        assigned = np.logical_and.reduce([g.assigned.to_numpy() for g in gs.values()])
        met = np.logical_and.reduce([g.GOG.notna().to_numpy() for g in gs.values()])
        pd.DataFrame(dict(parameter=grid,G_all_assigned=assigned,G_all_GOG_defined=met)).to_csv(target/'shared_budget_grid.csv',index=False)
        for row in seed_summaries:
            if row['mode'] == 'G':
                g = gs[row['method']]
                row.update(common_assigned_points=int(assigned.sum()), common_GOG_points=int(met.sum()),
                           GOG_on_common_met=g.GOG[met].mean(), GBV_on_common_assigned=g.GBV[assigned].mean(),
                           BU_on_common_assigned=g.BU[assigned].mean())
        predicted_oracle = Predictions(first_truth.quality,first_truth.cost,first_truth.query_ids,first_truth.model_ids,
                                       raw_cost=first_truth.cost)
        ref = target/'Oracle'
        ref.mkdir()
        for mode in ('P','B','G'):
            if mode != 'G':
                plan = preference_sweep(predicted_oracle,manifest['lambdas']) if mode=='P' else budget_sweep(predicted_oracle,grid)
                plan.save(ref/f'{mode}_allocations.npz')
                table = score_sweep(plan,first_truth,predicted_oracle,oracle=oracle)
                row = _summary(table,mode)
                if mode == 'P':
                    row.update(PIR=0.,PIR_alpha=0.,PIR_lambda=0.)
            else:
                table = exact.points(grid)
                exact.allocations(grid,first_truth.query_ids,first_truth.model_ids).save(ref/'G_allocations.npz')
                table['oracle_fractional_quality'] = oracle.fractional(grid)
                lo, hi = oracle.prefix['mean_predicted_cost'][[0,-1]]
                use = (grid>=lo)&(grid>0)
                row = dict(GOG=0.,GBV=0.,BU=float((np.minimum(grid[use],hi)/grid[use]).mean()),
                           assigned_points=int(use.sum()), GOG_defined=int(use.sum()),GOG_on_common_met=0.,
                           GBV_on_common_assigned=0.,BU_on_common_assigned=float((np.minimum(grid[use&assigned],hi)/grid[use&assigned]).mean()))
            table.to_parquet(ref/f'{mode}.parquet',index=False,compression='zstd')
            curves[seed,mode,'Oracle'] = cost_points(table[['parameter','mean_cost','mean_quality']],len(first_truth.query_ids))
            seed_summaries.append(dict(seed=seed,method='Oracle',mode=mode,**row))
            observed_curves = [curves[seed,mode,method] for method in [*manifest['methods'],'Oracle']]
            low = min(t.mean_cost.min() for t in observed_curves)
            high = max(t.mean_cost.max() for t in observed_curves)
            for method in [*manifest['methods'],'Oracle']:
                points = curves[seed,mode,method]
                values = union_areas(points, low, high, duplicate='mean')
                raw = pd.read_parquet(target/method/f'{mode}.parquet',columns=['mean_cost','mean_quality']).dropna()
                observed = union_areas(raw,low,high,duplicate='max')
                values.update(frontier_AUC=observed['AUC'],frontier_nAUC=observed['nAUC'])
                integrals.append(dict(seed=seed,mode=mode,method=method,**values))
        summaries.extend(seed_summaries)
    areas = pd.DataFrame(integrals)
    samples = pd.DataFrame(summaries).merge(areas,on=['seed','mode','method'],validate='one_to_one')
    samples.to_csv(output/'metrics_by_seed.csv',index=False)
    numeric = [k for k in samples.select_dtypes(include='number') if k!='seed']
    grouped = samples.groupby(['mode','method'])[numeric].agg(['mean','std','count'])
    grouped.columns = ['_'.join(c) for c in grouped.columns]
    grouped.to_csv(output/'metrics_mean_std.csv')
    areas.to_csv(output/'areas_by_seed.csv',index=False)
    pd.DataFrame(grid_counts).to_csv(output/'budget_counts.csv',index=False)
    bins = []
    for mode in ('P','B','G'):
        for method in [*manifest['methods'],'Oracle']:
            data = summarize_cost_bins({seed:curves[seed,mode,method] for seed in manifest['seeds']},1)
            bins.append(data.assign(mode=mode,method=method))
    binned = pd.concat(bins,ignore_index=True)
    binned['physical_mean_cost'] = binned.mean_cost*manifest['physical_cost_scale']
    binned.to_parquet(output/'plot_binned_mean_std.parquet',index=False,compression='zstd')
    binned.to_csv(output/'plot_binned_mean_std.csv',index=False)
    identity.update(status='complete', elapsed_seconds=perf_counter()-started,
                    artifact_hashes={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.name!='manifest.json'})
    (output/'manifest.json').write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n')
    return dict(runs=len(manifest['runs']),output=str(output),elapsed_seconds=identity['elapsed_seconds'])
