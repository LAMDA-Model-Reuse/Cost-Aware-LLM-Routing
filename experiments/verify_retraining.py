"""Compare retrained predictors against every frozen prediction, before scoring."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import orbit_routing
from orbit_routing.datasets.archive import load_study,sha256
from orbit_routing.datasets.io import load_run
from orbit_routing.experiments.reproduction import suite_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--retrained',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite', choices=['quick','full','minilm','qwen3'], default='full')
    args=parser.parse_args()
    _,suite=suite_config(args.suite)
    record=dict(schema_version=1,status='running',suite=args.suite,studies={},
                installed_package='site-packages' in str(Path(orbit_routing.__file__)),
                python=platform.python_version(),platform=platform.platform(),
                packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
                scope='All elements of quality, raw cost and clipped cost predictions, IDs and outcomes for every selected study and seeds 42–46',
                training_environment='Pinned CPU training environment; each retrained study records its environment and source hashes',
                timing_scope='Measured wall-clock setup, fitting and prediction in this retraining run; not historical timings or a controlled training-speed comparison')
    all_times=[]
    for name in suite['studies']:
        source=args.data/name;new=args.retrained/name
        original=load_study(source);trained=load_study(new)
        inputs=source/'training_inputs'
        training=json.loads((inputs/'manifest.json').read_text())
        assert training['source_study_sha256']==sha256(source/'manifest.json')
        for relative,digest in training['artifact_hashes'].items():
            path=(inputs/relative).resolve()
            assert path.is_relative_to(inputs.resolve()) and sha256(path)==digest
        assert trained['training_inputs_sha256']==sha256(inputs/'manifest.json')
        assert trained['historical_study_sha256']==sha256(source/'manifest.json')
        assert trained['methods']==original['methods'] and trained['seeds']==original['seeds']
        maximum=0.
        for run in original['runs']:
            previous,truth,_=load_run(source/run['path'])
            current,new_truth,_=load_run(new/run['path'])
            truth.check_alignment(new_truth);truth.check_alignment(current)
            for field in ['quality','cost']:
                np.testing.assert_array_equal(getattr(truth,field),getattr(new_truth,field))
            for field in ['quality','cost','raw_cost']:
                old=getattr(previous,field);actual=getattr(current,field)
                np.testing.assert_array_equal(actual,old)
                maximum=max(maximum,float(np.max(np.abs(actual-old))))
        times=pd.read_csv(new/'training_by_seed.csv')
        assert len(times)==len(original['runs'])
        assert times.filter(like='_max_absolute_change').eq(0).all().all()
        all_times.append(times.assign(study=name))
        record['studies'][name]=dict(runs=len(original['runs']),max_absolute_prediction_difference=maximum,
                                   training_inputs_sha256=sha256(inputs/'manifest.json'),
                                   source_manifest_sha256=sha256(source/'manifest.json'),
                                   retrained_manifest_sha256=sha256(new/'manifest.json'),
                                   training_measurements_sha256=sha256(new/'training_by_seed.csv'))
    record['status']='passed'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(all_times,ignore_index=True).to_csv(args.output.with_suffix('.csv'),index=False)
    args.output.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status='passed',runs=sum(v['runs'] for v in record['studies'].values())),indent=2))


if __name__=='__main__':main()
