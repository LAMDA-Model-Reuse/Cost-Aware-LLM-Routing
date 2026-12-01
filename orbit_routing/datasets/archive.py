"""Validate and migrate historical matrices into portable, identity-bearing studies."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .io import save_run, load_run
from ..schemas import GroundTruth, Predictions


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def archive_legacy_study(manifest, splits, prediction_directory, output, *, dataset_models,
                         cost_unit, physical_cost_scale, cost_provenance, raw_directory=None,
                         encoder=None):
    """Require exact row/outcome alignment; never fabricate missing raw predictions.

    The caller supplies trusted local dataframes. The installed replay loader
    itself accepts only NPZ/Parquet/JSON, never pickle or checkpoint execution.
    """
    output, prediction_directory = Path(output), Path(prediction_directory)
    if output.exists():
        raise FileExistsError(output)
    if list(dataset_models) != manifest['models']:
        raise ValueError('Dataset model ordering differs from the study manifest.')
    models = tuple(dataset_models)
    if encoder is None and manifest.get('encoder'):
        encoder = dict(model=manifest['encoder'], revision=manifest.get('encoder_revision'),
                       dimension=manifest.get('embedding_dimension'),
                       max_tokens=manifest.get('encoder_max_tokens'),
                       overflow_policy=manifest.get('encoder_overflow_policy'))
    truth_by_split, identities, outcomes = {}, [], []
    seen_ids, seen_prompts = set(), set()
    for name in ('train', 'validation', 'test'):
        frame = splits[name]
        digest = hashlib.sha256(json.dumps(frame.prompt.tolist()).encode()).hexdigest()
        if manifest['splits'][name] != dict(rows=len(frame), prompt_sha256=digest):
            raise ValueError(f'Split identity mismatch: {name}')
        ids = tuple(frame.sample_id.astype(str))
        prompt_hashes = [hashlib.sha256(str(p).encode()).hexdigest() for p in frame.prompt]
        if seen_ids.intersection(ids) or seen_prompts.intersection(prompt_hashes):
            raise ValueError('Training/validation/test overlap in query identity or exact prompt.')
        seen_ids.update(ids); seen_prompts.update(prompt_hashes)
        q, c = (frame[[f'model_{i}_{field}' for i in range(len(models))]].to_numpy(float)
                for field in ('performance', 'cost'))
        truth = GroundTruth(q, c, ids, models, cost_unit=cost_unit, physical_cost_scale=physical_cost_scale)
        truth_by_split[name] = truth
        identities.append(pd.DataFrame(dict(query_id=ids, split=name, split_row=np.arange(len(frame)),
                                             prompt_sha256=prompt_hashes, prompt=frame.prompt.to_numpy(),
                                             task=frame.eval_name.to_numpy())))
        labels = dict(query_id=np.repeat(ids, len(models)), model_id=np.tile(models, len(frame)),
                      split=name, quality=q.ravel(), cost=c.ravel(), physical_cost=(c*physical_cost_scale).ravel())
        # Preserve the estimated/observed labels and cost-repair provenance as released.
        fields = ['completion_tokens', 'prompt_tokens', 'energy_j', 'carbon_g', 'cost_usd_original',
                  'cost_usd_effective', 'cost_source', 'response_present']
        for field in fields:
            columns = [f'model_{i}_{field}' for i in range(len(models))]
            if set(columns).issubset(frame):
                labels[field] = frame[columns].to_numpy().ravel()
        outcomes.append(pd.DataFrame(labels))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name+'.incomplete-', dir=output.parent))
    try:
        (staging/'predictions').mkdir()
        pd.concat(identities, ignore_index=True).to_parquet(staging/'queries.parquet', index=False, compression='zstd')
        pd.concat(outcomes, ignore_index=True).to_parquet(staging/'ground_truth.parquet', index=False, compression='zstd')
        records = []
        truth = truth_by_split['test']
        for seed in manifest['seeds']:
            for method in manifest['methods']:
                if Path(method).name != method:
                    raise ValueError('Method names must be filename components.')
                name = f'{method}_seed{seed}.npz'
                source = prediction_directory/name
                with np.load(source, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['q'], truth.quality)
                    np.testing.assert_array_equal(data['c'], truth.cost)
                    qp, cp = data['qp'], data['cp']
                    raw = data['raw_cp'] if 'raw_cp' in data else None
                raw_hash = None
                if raw is None and raw_directory is not None:
                    raw_path = Path(raw_directory)/name
                    with np.load(raw_path, allow_pickle=False) as data:
                        for key, expected in [('qp', qp), ('clipped_cp', cp), ('q', truth.quality), ('c', truth.cost)]:
                            np.testing.assert_array_equal(data[key], expected)
                        raw = data['raw_cp']
                    raw_hash = sha256(raw_path)
                if raw is None:
                    raise ValueError(f'{name}: raw predictions absent. Recover from the frozen checkpoint before archiving.')
                predicted = Predictions(qp, cp, truth.query_ids, models, raw_cost=raw)
                metadata = dict(method=method, seed=int(seed), dataset='LLMRouterBench',
                                source_prediction_sha256=sha256(source), raw_prediction_sha256=raw_hash,
                                cost_provenance=cost_provenance, split_seed=manifest['split_seed'],
                                validation_seed=manifest['validation_seed'], training_seconds=None,
                                training_timing_status='Not recorded in this historical prediction artifact')
                if encoder is not None:
                    metadata['encoder'] = encoder
                target = staging/'predictions'/name
                save_run(target, predicted, truth, metadata)
                records.append(dict(method=method, seed=int(seed), path='predictions/'+name, sha256=sha256(target)))
        portable = dict(schema_version=1, dataset='LLMRouterBench', methods=manifest['methods'], seeds=manifest['seeds'],
                        models=list(models), splits=manifest['splits'], split_seed=manifest['split_seed'],
                        validation_seed=manifest['validation_seed'], cost_unit=cost_unit, physical_cost_scale=physical_cost_scale,
                        cost_provenance=cost_provenance, lambdas=manifest['lambdas'], runs=records,
                        historical_integer_tolerance=manifest['integer_absolute_quality_tolerance'],
                        replay_integer_tolerance='1/N', protocol_version='orbit-pooled-bg-v1',
                        primary_pir='uniform_alpha_minmax_raw_cost', legacy_frontier_duplicate_cost='mean',
                        mathematical_frontier_duplicate_cost='max',
                        data_files={f.name:sha256(f) for f in staging.glob('*.parquet')})
        if encoder is not None:
            portable['encoder'] = encoder
        (staging/'manifest.json').write_text(json.dumps(portable, indent=2, allow_nan=False)+'\n')
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return portable


def load_study(path, *, verify=True):
    path = Path(path).resolve()
    manifest = json.loads((path/'manifest.json').read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported study schema.')
    expected = {(method, seed) for method in manifest['methods'] for seed in manifest['seeds']}
    actual = [(row['method'], row['seed']) for row in manifest['runs']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Study does not contain exactly one run for each method and seed.')
    for item in manifest['runs']:
        target = (path/item['path']).resolve()
        if not target.is_relative_to(path):
            raise ValueError('Study run path escapes its data directory.')
        if verify and sha256(target) != item['sha256']:
            raise ValueError(f'Prediction checksum mismatch: {item["path"]}')
        predictions, truth, metadata = load_run(target)
        if metadata['method'] != item['method'] or metadata['seed'] != item['seed'] or list(truth.model_ids) != manifest['models']:
            raise ValueError('Run identity differs from the study manifest.')
        if 'encoder' in manifest and metadata.get('encoder') != manifest['encoder']:
            raise ValueError('Run encoder identity differs from the study manifest.')
    if verify:
        for name, digest in manifest['data_files'].items():
            target = (path/name).resolve()
            if not target.is_relative_to(path) or sha256(target) != digest:
                raise ValueError(f'Ground-truth checksum mismatch: {name}')
    return manifest
