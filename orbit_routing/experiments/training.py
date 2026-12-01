"""Retrain the existing predictors from frozen labels/configs/features, without APIs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd

from .._artifacts import transactional_output
from ..datasets.archive import load_study, sha256
from ..datasets.io import load_run, save_run
from ..routers import create_router
from ..routers.features import StoredTextFeatures
from .study import environment


def study_frames(study,manifest):
    queries=pd.read_parquet(study/'queries.parquet')
    outcomes=pd.read_parquet(study/'ground_truth.parquet')
    frames={}
    for split in ('train','validation','test'):
        frame=queries[queries.split.eq(split)].sort_values('split_row').reset_index(drop=True)
        frame=frame.rename(columns={'query_id':'sample_id','task':'eval_name'})
        block=outcomes[outcomes.split.eq(split)]
        for i,model in enumerate(manifest['models']):
            labels=block[block.model_id.eq(model)].set_index('query_id',verify_integrity=True).loc[frame.sample_id]
            for col,field in [('quality','performance'),('cost','cost')]:
                frame[f'model_{i}_{field}']=labels[col].to_numpy()
        frames[split]=frame
    return frames


@transactional_output
def train_study(source,output,*,methods=None,seeds=None):
    import torch
    source,output=Path(source),Path(output)
    manifest=load_study(source)
    inputs=source/'training_inputs'
    training=json.loads((inputs/'manifest.json').read_text())
    if training['source_study_sha256']!=sha256(source/'manifest.json'):
        raise ValueError('Training inputs do not belong to this frozen study.')
    for relative,digest in training['artifact_hashes'].items():
        path=(inputs/relative).resolve()
        if not path.is_relative_to(inputs.resolve()) or sha256(path)!=digest:
            raise ValueError(f'Training input checksum mismatch: {relative}')
    methods=manifest['methods'] if methods is None else list(methods)
    seeds=manifest['seeds'] if seeds is None else list(seeds)
    if not methods or not seeds or len(set(methods))!=len(methods) or len(set(seeds))!=len(seeds):
        raise ValueError('Specify nonempty distinct methods and seeds.')
    if not set(methods).issubset(manifest['methods']) or not set(seeds).issubset(manifest['seeds']):
        raise ValueError('Requested run absent from the frozen study.')
    output.mkdir(parents=True,exist_ok=False)
    (output/'predictions').mkdir()
    frames=study_frames(source,manifest)
    test=frames['test'];query_ids=tuple(test.sample_id.astype(str));models=tuple(manifest['models'])
    embedder=StoredTextFeatures(inputs/'text_features.npz')
    threads=torch.get_num_threads();torch.set_num_threads(training['training_threads'])
    runs,measurements=[],[]
    try:
        for seed in seeds:
            for method in methods:
                config=json.loads((inputs/'configs'/f'{method}_seed{seed}.json').read_text())
                config['description_path']=str(inputs/'model_descriptions.json')
                setup=perf_counter()
                predictor=create_router(method,config,training_frame=frames['train'],model_ids=models,embedder=embedder)
                setup_seconds=perf_counter()-setup
                predictor.fit()
                start=perf_counter()
                predictions=predictor.predict(query_ids=query_ids,model_ids=models,query_frame=test)
                prediction_seconds=perf_counter()-start
                old,truth,metadata=load_run(source/'predictions'/f'{method}_seed{seed}.npz')
                if truth.query_ids!=query_ids:raise ValueError('Test outcomes and query identities differ.')
                record=dict(predictor.training_metadata,setup_seconds=setup_seconds,prediction_seconds=prediction_seconds,
                            quality_max_absolute_change=float(np.max(np.abs(old.quality-predictions.quality))),
                            raw_cost_max_absolute_change=float(np.max(np.abs(old.raw_cost-predictions.raw_cost))),
                            cost_max_absolute_change=float(np.max(np.abs(old.cost-predictions.cost))))
                measurements.append(record)
                metadata.update(record,training_timing_status='Measured in this retraining run',
                                training_inputs_sha256=sha256(inputs/'manifest.json'),
                                historical_prediction_sha256=sha256(source/'predictions'/f'{method}_seed{seed}.npz'))
                file=output/'predictions'/f'{method}_seed{seed}.npz'
                save_run(file,predictions,truth,metadata)
                runs.append(dict(method=method,seed=seed,path=str(file.relative_to(output)),sha256=sha256(file)))
                print(f'Trained {method} seed={seed}: {record["training_seconds"]:.3f} s',flush=True)
    finally:
        torch.set_num_threads(threads)
    for name in manifest['data_files']:
        shutil.copy2(source/name,output/name)
    result=deepcopy(manifest)
    result.update(methods=methods,seeds=seeds,runs=runs,training_environment=environment(),
                  historical_study_sha256=sha256(source/'manifest.json'),training_inputs_sha256=sha256(inputs/'manifest.json'))
    pd.DataFrame(measurements).to_csv(output/'training_by_seed.csv',index=False)
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return dict(output=str(output),runs=len(runs))
