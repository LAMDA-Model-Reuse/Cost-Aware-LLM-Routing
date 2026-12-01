"""Recompute the frozen cost-prediction rescaling intervention from raw predictions."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..datasets.archive import load_study, sha256
from .._artifacts import transactional_output
from ..datasets.io import load_run
from ..metrics.preference_curves import full_preference_curve, sampled_curve
from ..decision.sweeps import AllocationSweep
from ..metrics import normalized_pir
from ..metrics.union import union_areas
from ..plotting.aggregate import cost_points
from .study import environment


@transactional_output
def replay_rescaling(source, output, *, scales=(.25,.5,1.,2.,4.)):
    source, output = Path(source), Path(output)
    manifest = load_study(source)
    scales = np.asarray(scales,dtype=float)
    if scales.ndim!=1 or not len(scales) or not np.isfinite(scales).all() or (scales<=0).any() or len(np.unique(scales))!=len(scales):
        raise ValueError('Cost multipliers must be distinct, positive and finite.')
    output.mkdir(parents=True,exist_ok=False)
    started=perf_counter(); records=[]; audits=[]
    grid=np.asarray(manifest['lambdas'])
    for seed in manifest['seeds']:
        curves={};fixed={};matched={};regrets={}
        folder=output/f'seed{seed}';folder.mkdir()
        for method in [*manifest['methods'],'Oracle']:
            path=source/'predictions'/f'{manifest["methods"][0] if method=="Oracle" else method}_seed{seed}.npz'
            p,t,_=load_run(path)
            q,c=t.quality,t.cost
            qp,raw,clipped=(q,c,c) if method=='Oracle' else (p.quality,p.raw_cost,p.cost)
            if raw is None:raise ValueError('Rescaling requires the original uncensored predictions.')
            base=full_preference_curve(qp,raw,q,c)
            sampled=sampled_curve(qp,clipped,q,c,grid)
            for scale in scales:
                key=(method,float(scale))
                curve,payload=full_preference_curve(qp,scale*raw,q,c,return_schedule=True)
                plan=AllocationSweep('P',curve['lambda'].to_numpy(),t.query_ids,t.model_ids,payload)
                name=f'{method}_scale{scale:g}'
                plan.save(folder/f'{name}_allocations.npz')
                curve.to_parquet(folder/f'{name}.parquet',index=False,compression='zstd')
                np.testing.assert_allclose(curve['lambda']*scale,base['lambda'],rtol=1e-12)
                np.testing.assert_allclose(curve[['mean_cost','mean_quality']],base[['mean_cost','mean_quality']],atol=1e-12,rtol=0)
                matched[key]=sampled_curve(qp,scale*clipped,q,c,grid/scale)
                fixed[key]=sampled_curve(qp,scale*clipped,q,c,grid)
                np.testing.assert_array_equal(matched[key][['mean_cost','mean_quality']],sampled[['mean_cost','mean_quality']])
                curves[key]=curve
                regrets[key]=float(normalized_pir(qp,scale*raw,q,c))
                audits.append(dict(seed=seed,method=method,cost_scale=scale,policy_intervals=len(curve),
                                   full_curve_max_abs_delta=float(np.max(np.abs(curve[['mean_cost','mean_quality']].to_numpy()-base[['mean_cost','mean_quality']].to_numpy()))),
                                   negative_raw_cost_fraction=float((raw<0).mean())))
            print(f'Rescaled {method} seed={seed}',flush=True)
        def bounds(collection):
            observed=list(collection.values())
            return min(v.mean_cost.min() for v in observed),max(v.mean_cost.max() for v in observed)
        low,high=bounds(curves)
        fixed_low,fixed_high=bounds(fixed)
        # Matched grids retain the report's within-seed cost pooling convention.
        base_curves={k:v for k,v in matched.items() if k[1]==1.} if 1. in scales else matched
        match_low,match_high=bounds(base_curves)
        for key,curve in curves.items():
            method,scale=key
            full=union_areas(curve,low,high,duplicate='max')
            fixed_area=union_areas(cost_points(fixed[key].rename(columns={'lambda':'parameter'}),len(q)),fixed_low,fixed_high,duplicate='mean')
            matched_area=union_areas(cost_points(matched[key].rename(columns={'lambda':'parameter'}),len(q)),match_low,match_high,duplicate='mean')
            records.append(dict(seed=seed,method=method,cost_scale=scale,PIR=regrets[key],nAUC=full['nAUC'],
                                cost_min=low,cost_max=high,legacy_fixed_nAUC=fixed_area['nAUC'],
                                legacy_matched_nAUC=matched_area['nAUC']))
    data=pd.DataFrame(records)
    data.to_csv(output/'metrics_by_seed.csv',index=False)
    pd.DataFrame(audits).to_csv(output/'invariance_checks.csv',index=False)
    summary=data.groupby(['method','cost_scale'])[['nAUC','PIR','legacy_fixed_nAUC','legacy_matched_nAUC']].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(output/'metrics_mean_std.csv')
    identity=dict(schema_version=1,status='complete',source_manifest_sha256=sha256(source/'manifest.json'),
                  methods=manifest['methods'],seeds=manifest['seeds'],cost_scales=scales.tolist(),
                  intervention='Only raw predicted cost times scale; quality and true costs fixed',
                  nAUC='All preference intervals; maximum observed frontier; per-seed union of eight routers and Oracle; left zero, right endpoint',
                  PIR='Exact uniform-alpha integral; true global min/max cost scale fixed across multipliers',
                  allocation_ties='Right-hand interval choice at switch boundaries; isolated tie points have zero preference measure',
                  environment=environment(),elapsed_seconds=perf_counter()-started,
                  artifact_hashes={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
    return dict(output=str(output),runs=len(records),elapsed_seconds=identity['elapsed_seconds'])
