"""Verify full real-data reproduction artifacts with the installed evaluation package."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

import orbit_routing
from orbit_routing.datasets.archive import load_study,sha256
from orbit_routing.datasets.io import load_run
from orbit_routing.decision.sweeps import AllocationSweep
from orbit_routing.experiments.reproduction import suite_config, reproduction_plan


def verify_hashes(folder,manifest):
    count=0
    for relative,digest in manifest['artifact_hashes'].items():
        target=(folder/relative).resolve()
        if not target.is_relative_to(folder.resolve()) or sha256(target)!=digest:
            raise ValueError(f'Artifact hash mismatch: {relative}')
        count+=1
    return count


def verify_allocations(folder,truth,predictions,*,oracle=False,tolerance=None):
    counts=[]
    for mode in ('P','B','G'):
        plan=AllocationSweep.load(folder/f'{mode}_allocations.npz')
        truth.check_alignment(plan)
        table=pd.read_parquet(folder/f'{mode}.parquet')
        np.testing.assert_array_equal(plan.parameters,table.parameter)
        rng=np.random.default_rng(1207)
        indexes=np.unique(np.r_[0,len(table)//2,len(table)-1,rng.integers(0,len(table),8)])
        for i in indexes:
            weights=plan.weights(i)
            if weights is None:
                assert pd.isna(table.mean_cost.iloc[i]) and pd.isna(table.mean_quality.iloc[i])
                continue
            np.testing.assert_array_equal(weights.sum(1),1.)
            assert weights.shape==truth.quality.shape and weights.dtype==np.float64
            assert np.all((weights==0)|(weights==1))
            np.testing.assert_allclose((weights*truth.quality).sum()/len(weights),table.mean_quality.iloc[i],atol=1e-12,rtol=0)
            np.testing.assert_allclose((weights*truth.cost).sum()/len(weights),table.mean_cost.iloc[i],atol=1e-12,rtol=0)
            if mode=='G':
                estimated=truth.cost if oracle else predictions.cost
                assert (weights*estimated).sum()/len(weights)<=plan.parameters[i]+1e-12
        if mode=='G' and not oracle:
            bound=1/len(truth.query_ids) if tolerance is None else tolerance
            assert table.integer_gap.dropna().between(-1e-12,bound+1e-12).all()
            np.testing.assert_allclose(table.quality_tolerance.dropna(),bound,atol=0,rtol=0)
            assert table.mean_predicted_cost.dropna().le(table.parameter[table.mean_predicted_cost.notna()]+1e-12).all()
            np.testing.assert_allclose(table.quality_upper_bound-table.mean_predicted_quality,table.integer_gap,atol=1e-12,rtol=0)
        counts.append(dict(mode=mode,points=len(table),decoded_point_checks=len(indexes),oracle=oracle))
    return counts


def verify_source_data(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    verify_hashes(folder,manifest)
    for figure in manifest['figures']:
        csv=pd.read_csv(folder/figure['csv'])
        excel=pd.read_excel(folder/figure['excel'],sheet_name='plot_data')
        pd.testing.assert_frame_equal(csv,excel,check_dtype=False,atol=1e-10,rtol=1e-12)
        metadata=pd.read_excel(folder/figure['excel'],sheet_name='metadata',keep_default_na=False)
        for _,block in metadata.groupby('key',sort=False):
            if 'part' in block:block=block.sort_values('part')
            json.loads(''.join(block.value.astype(str)))
    return len(manifest['figures'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite', choices=['quick','full','minilm','qwen3'], default='full')
    args=parser.parse_args()
    config,suite=suite_config(args.suite)
    report=dict(schema_version=1,status='running',suite=args.suite,package_version=orbit_routing.__version__,
                installed_package='site-packages' in str(Path(orbit_routing.__file__)),
                python=platform.python_version(),platform=platform.platform(),studies={},figures=0)
    cpu=Path('/proc/cpuinfo')
    if cpu.exists():
        report['cpu_models']=sorted({line.split(':',1)[1].strip() for line in cpu.read_text().splitlines() if line.startswith('model name')})
    memory=Path('/proc/meminfo')
    if memory.exists():
        report['memory_total_kib']=int(next(line for line in memory.read_text().splitlines() if line.startswith('MemTotal:')).split()[1])
    for name in suite['studies']:
        source=args.data/name;destination=args.results/name
        original=load_study(source)
        expected=config['studies'][name]
        assert len(original['models'])==expected['models'] and original['seeds']==[42,43,44,45,46]
        if 'encoder' in original:
            assert original['encoder']['model']==expected['encoder'] and original['encoder']['dimension']==expected['dimension']
        elif name.startswith('qwen3_'):
            raise ValueError('Qwen study is missing its encoder identity.')
        manifest=json.loads((destination/'manifest.json').read_text())
        assert manifest['status']=='complete' and manifest['source_manifest_sha256']==sha256(source/'manifest.json')
        assert manifest['methods']==original['methods'] and manifest['seeds']==original['seeds']
        assert manifest['protocol_version']=='orbit-union-v2'
        assert manifest['integer_tolerance']==(expected.get('integer_tolerance') or '1/N')
        hashes=verify_hashes(destination,manifest)
        checked=[]
        for seed in original['seeds']:
            grid=pd.read_csv(destination/f'seed{seed}/shared_budget_grid.csv',float_precision='round_trip').parameter.to_numpy()
            for method in original['methods']:
                p,t,_=load_run(source/'predictions'/f'{method}_seed{seed}.npz')
                checks=verify_allocations(destination/f'seed{seed}'/method,t,p,tolerance=expected.get('integer_tolerance'))
                checked.extend(checks)
                for mode in ('B','G'):
                    np.testing.assert_array_equal(AllocationSweep.load(destination/f'seed{seed}'/method/f'{mode}_allocations.npz').parameters,grid)
            checked.extend(verify_allocations(destination/f'seed{seed}'/'Oracle',t,p,oracle=True))
        data=pd.read_csv(destination/'metrics_by_seed.csv')
        summary=pd.read_csv(destination/'metrics_mean_std.csv').set_index(['mode','method']).sort_index()
        numeric=[k for k in data.select_dtypes(include='number') if k!='seed']
        actual=data.groupby(['mode','method'])[numeric].agg(['mean','std','count'])
        actual.columns=['_'.join(col) for col in actual.columns]
        pd.testing.assert_frame_equal(summary,actual.sort_index(),check_dtype=False,atol=1e-10,rtol=1e-12)
        report['studies'][name]=dict(prediction_runs=len(original['runs']),hashed_artifacts=hashes,
                                    encoder=expected['encoder'],dimension=expected['dimension'],
                                    source_manifest_sha256=sha256(source/'manifest.json'),
                                    evaluation_manifest_sha256=sha256(destination/'manifest.json'),
                                    allocation_files=len(checked),operating_points=sum(r['points'] for r in checked),
                                    decoded_point_checks=sum(r['decoded_point_checks'] for r in checked),
                                    full_grid_certificates_verified=True,all_seed_summaries_recomputed=True)
        report['figures']+=verify_source_data(args.results/'source_data'/name)
        print('Verified',name,report['studies'][name],flush=True)
    for task in suite['rescaling']:
        scaling=args.results/task['output']
        manifest=json.loads((scaling/'manifest.json').read_text())
        assert manifest['source_manifest_sha256']==sha256(args.data/task['study']/'manifest.json')
        verify_hashes(scaling,manifest)
        report['figures']+=verify_source_data(args.results/'source_data'/task['output'])
    timing_tasks=[dict(study=s,output=s+'_timing') for s in suite['timing']]+suite.get('carbon_timing',[])
    for task in timing_tasks:
        name=task['study']
        folder=args.results/task['output']
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['source_manifest_sha256']==sha256(args.data/name/'manifest.json')
        verify_hashes(folder,manifest)
        assert manifest['points']==50 and manifest['balanced_repeats']==6 and manifest['threads']==1
        for grid in manifest['parameter_grids'].values():
            assert len(grid['P'])==len(grid['B'])==len(grid['G'])==50
            np.testing.assert_array_equal(grid['B'],grid['G'])
        data=pd.read_csv(folder/'timing_repeats.csv')
        assert len(data)==720 and data.groupby(['seed','method','mode']).size().eq(6).all()
        assert data.groupby(['seed','method','mode','position']).size().eq(2).all()
        by_seed=data.groupby(['seed','method','mode']).ms_per_point.mean().reset_index()
        saved=pd.read_csv(folder/'timing_by_seed.csv')
        pd.testing.assert_frame_equal(by_seed,saved[by_seed.columns],check_dtype=False,atol=1e-10,rtol=1e-12)
        expected_mean=by_seed.groupby(['method','mode']).ms_per_point.agg(['mean','std','count'])
        saved_mean=pd.read_csv(folder/'timing_mean_std.csv').set_index(['method','mode'])
        np.testing.assert_allclose(saved_mean[['ms_per_point_mean','ms_per_point_std','ms_per_point_count']],expected_mean,atol=1e-10,rtol=1e-12)
        report['figures']+=verify_source_data(args.results/'source_data'/task['output'])
    for task in suite.get('carbon_timing',[]):
        energy=json.loads((args.results/(task['study']+'_timing')/'manifest.json').read_text())
        carbon=json.loads((args.results/task['output']/'manifest.json').read_text())
        assert energy['parameter_grids']==carbon['parameter_grids']
    table_root=args.results/'tables'
    tables=json.loads((table_root/'manifest.json').read_text())
    verify_hashes(table_root,tables)
    for table in tables['tables']:
        csv=pd.read_csv(table_root/table['csv'])
        excel=pd.read_excel(table_root/table['excel'])
        pd.testing.assert_frame_equal(csv,excel,check_dtype=False)
    report['paper_tables']=len(tables['tables'])
    for view in suite['carbon_views']:
        folder=args.results/'source_data'/view['output']
        manifest=json.loads((folder/'manifest.json').read_text())
        source=args.results/view['study']
        source_manifest=json.loads((source/'manifest.json').read_text())
        assert manifest['source_evaluation_sha256']==sha256(source/'manifest.json')
        assert manifest['cost_unit']=='gCO2e' and source_manifest['cost_unit']=='J'
        assert manifest['unit_conversion']['carbon_intensity_gco2e_per_kwh']==view['intensity']
        np.testing.assert_allclose(manifest['physical_cost_scale'],source_manifest['physical_cost_scale']*view['intensity']/3600000,rtol=1e-15)
        energy=pd.read_csv(args.results/'source_data'/view['study']/'PBG.csv')
        carbon=pd.read_csv(folder/'PBG.csv')
        pd.testing.assert_frame_equal(energy.drop(columns='physical_mean_cost'),carbon.drop(columns='physical_mean_cost'))
        np.testing.assert_allclose(carbon.physical_mean_cost,energy.physical_mean_cost*view['intensity']/3600000,rtol=1e-12)
        report['figures']+=verify_source_data(folder)
    report['output_manifests']={task['output']:sha256(args.results/task['output']/'manifest.json')
                                for task in reproduction_plan(args.suite)}
    if (args.results/'reproduction.json').exists():
        run=json.loads((args.results/'reproduction.json').read_text())
        assert run['status']=='complete' and run['suite']==args.suite
        assert len(run['tasks'])==len(reproduction_plan(args.suite))
        for recorded,expected in zip(run['tasks'],reproduction_plan(args.suite)):
            assert all(recorded[k]==v for k,v in expected.items()) and recorded['status']=='complete'
            assert recorded['manifest_sha256']==report['output_manifests'][recorded['output']]
        report['reproduction_sha256']=sha256(args.results/'reproduction.json')
    report['status']='passed'
    report['verification_scope']='All saved artifact hashes, study runs, shared grids, integer certificates, seed aggregates, timing order balance and figure CSV/Excel data; deterministic allocation decoding is checked at up to 11 points per saved allocation file, with independent exhaustive/LP tests covering the algorithms.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],studies=len(report['studies']),figures=report['figures']),indent=2))


if __name__=='__main__':main()
