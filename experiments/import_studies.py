"""One-time migration of trusted local studies; no training or model calls.

Reading historical pickle files is restricted to this explicit migration entry.
The exported study can subsequently be evaluated with the installed core alone.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import archive_legacy_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--usd-cache', type=Path)
    parser.add_argument('--raw-predictions', type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    manifest = json.loads((study/'manifest.json').read_text())
    if args.usd_cache:
        from sklearn.model_selection import GroupShuffleSplit
        cached = pd.read_pickle(args.usd_cache)
        models, frame = cached['model_list'], cached['dataframe']
        shuffled = frame.sample(frac=1, random_state=manifest['split_seed']).reset_index(drop=True)
        cut = int(.4*len(shuffled))
        original, test = shuffled.iloc[:cut], shuffled.iloc[cut:].reset_index(drop=True)
        ti, vi = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=manifest['validation_seed']).split(original, groups=original.prompt))
        splits = dict(train=original.iloc[ti], validation=original.iloc[vi], test=test)
        scale = float(frame[[f'model_{i}_cost_usd_effective' for i in range(len(models))]].to_numpy().max())
        unit = 'USD'
        provenance = dict(target='usd', label='Benchmark USD costs after documented zero-cost repair',
                          normalization='global maximum over retained dataset; float32 normalized labels',
                          cost_rule_implementation='utils/data.py:LLMRouterBenchLoader',
                          upstream_dataset='https://huggingface.co/datasets/NPULH/LLMRouterBench')
    else:
        config = json.loads((study/'data_config.json').read_text())
        models = config['models']
        splits = {name:pd.read_pickle(study/f'{name}.pkl') for name in ('train','validation','test')}
        scale = manifest.get('cost_scale', config.get('cost_scale', manifest.get('energy_scale_j')))
        if scale is None:
            raise ValueError('Missing physical cost normalization scale.')
        unit = config.get('cost_units','J')
        provenance = {key:config[key] for key in ('cost_target','cost_normalization','energy_label','carbon_label',
                       'energy_coefficients','carbon_intensity_gco2e_per_kwh','mapping_sha256','profiles_sha256') if key in config}
        provenance['upstream_dataset'] = 'https://huggingface.co/datasets/NPULH/LLMRouterBench'
        profiles = study/'energy_profiles.csv'
        mapping = study/'model_mapping.csv'
        if profiles.exists():
            from orbit_routing.datasets.archive import sha256
            provenance.update(profiles_sha256=sha256(profiles),energy_profiles=pd.read_csv(profiles).fillna('').to_dict('records'))
        if mapping.exists():
            from orbit_routing.datasets.archive import sha256
            provenance.update(mapping_sha256=sha256(mapping),model_mapping=pd.read_csv(mapping).fillna('').to_dict('records'))
    result = archive_legacy_study(manifest, splits, Path(manifest['predictions']), args.output,
                                 dataset_models=models, cost_unit=unit, physical_cost_scale=scale,
                                 cost_provenance=provenance, raw_directory=args.raw_predictions)
    print(json.dumps(dict(output=str(args.output), runs=len(result['runs']), splits=result['splits']), indent=2))


if __name__ == '__main__':
    main()
