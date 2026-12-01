"""Small end-to-end regression for portable union scoring and rescaling."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import archive_legacy_study
from orbit_routing.experiments.reproduction import reproduce_suite
from orbit_routing.experiments.rescaling import replay_rescaling


def fixture(root):
    source=root/'legacy';source.mkdir()
    splits={s:pd.DataFrame(dict(sample_id=[s],prompt=[s+' text'],eval_name=['fixture'],
                              model_0_performance=[0.],model_1_performance=[1.],
                              model_0_cost=[.1],model_1_cost=[.9])) for s in ['train','validation','test']}
    seeds=list(range(42,47))
    manifest=dict(methods=['fixture'],seeds=seeds,models=['cheap','quality'],split_seed=42,
                  validation_seed=2026,lambdas=[.01,.1,1.,10.,100.],integer_absolute_quality_tolerance=1.,
                  splits={s:dict(rows=1,prompt_sha256=hashlib.sha256(json.dumps(f.prompt.tolist()).encode()).hexdigest()) for s,f in splits.items()})
    for seed in seeds:
        np.savez(source/f'fixture_seed{seed}.npz',q=[[0.,1.]],c=[[.1,.9]],qp=[[0.,1.]],cp=[[.1,.9]],raw_cp=[[.1,.9]])
    data=root/'data'/'fixture'
    archive_legacy_study(manifest,splits,source,data,dataset_models=manifest['models'],cost_unit='J',physical_cost_scale=9000.,cost_provenance={})
    return data


class PaperPipelineTest(unittest.TestCase):
    def test_replay_rescale_tables_and_resume_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=fixture(root)
            suite=dict(studies=['fixture'],rescaling=[],timing=[],carbon_views=[])
            config=dict(studies={'fixture':dict(encoder='frozen-test',dimension=2,models=2)})
            output=root/'replay'
            with patch('orbit_routing.experiments.reproduction.suite_config',return_value=(config,suite)):
                reproduce_suite('quick',data.parent,output)
                reproduced=pd.read_csv(output/'fixture/metrics_by_seed.csv')
                self.assertTrue(np.isfinite(reproduced.nAUC).all())
                self.assertTrue(reproduced.loc[reproduced['mode'].eq('P'),'PIR'].eq(0).all())
                report=json.loads((output/'tables/manifest.json').read_text())
                self.assertEqual(len(report['tables']),7)
                self.assertIn('gCO₂e',(output/'tables/fixture_B.csv').read_text())
                reproduce_suite('quick',data.parent,output,resume=True)
                target=output/'fixture/metrics_by_seed.csv'
                target.write_text(target.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'artifact changed'):
                    reproduce_suite('quick',data.parent,output,resume=True)
            replay_rescaling(data,root/'scaling')
            scaling=pd.read_csv(root/'scaling/metrics_by_seed.csv')
            for _,group in scaling.groupby(['seed','method']):
                np.testing.assert_allclose(group.nAUC,group.nAUC.iloc[0],rtol=0,atol=1e-14)
                self.assertEqual(group.loc[group.cost_scale.eq(1),'PIR'].iloc[0],0.)
                self.assertTrue(group.loc[group.cost_scale.ne(1),'PIR'].gt(0).all())


if __name__=='__main__':
    unittest.main()
