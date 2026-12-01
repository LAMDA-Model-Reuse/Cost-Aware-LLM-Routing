"""Protect encoder identities and suite coverage independently of research caches."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import archive_legacy_study, load_study
from orbit_routing.datasets.io import load_run
from orbit_routing.experiments.reproduction import reproduction_plan, suite_config, reproduce_suite


class TwoEncoderReproductionTest(unittest.TestCase):
    def test_quick_and_full_include_both_encoders_without_counting_carbon_as_training(self):
        for name in ['quick', 'full']:
            config, suite = suite_config(name)
            self.assertEqual({config['studies'][s]['encoder'] for s in suite['studies']},
                             {'sentence-transformers/all-MiniLM-L6-v2', 'Qwen/Qwen3-Embedding-0.6B'})
            plan = reproduction_plan(name)
            self.assertEqual(len({t['output'] for t in plan}), len(plan))
            for task in plan:
                if task['action'] == 'plot':
                    self.assertIn(task['evaluation'], [t['output'] for t in plan if t['action'] != 'plot'])
        config, suite = suite_config('full')
        self.assertEqual(suite['studies'], ['usd12', 'energy16', 'qwen3_usd12', 'qwen3_energy16'])
        self.assertEqual(config['studies']['usd12']['models'], 12)
        self.assertNotIn('qwen3_usd16', config['studies'])
        self.assertEqual(config['studies']['qwen3_usd12']['models'], 12)
        self.assertIn('qwen3_usd12', suite['studies'])
        self.assertNotIn('qwen3_usd16', suite['studies'])
        self.assertEqual(suite_config('qwen3')[1]['studies'], ['qwen3_usd12', 'qwen3_energy16'])
        self.assertNotIn('qwen3_carbon16', suite['studies'])
        self.assertEqual({v['study'] for v in suite['carbon_views']}, {'energy16','qwen3_energy16'})
        self.assertEqual(len(suite['rescaling']),4)
        self.assertEqual(len(suite['timing'])+len(suite['carbon_timing']),6)
        self.assertEqual(config['studies']['qwen3_usd12']['integer_tolerance'],8e-5)

    def test_missing_input_fails_before_creating_suite_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                reproduce_suite('quick', root/'missing', root/'output')
            self.assertFalse((root/'output').exists())

    def test_qwen_suite_rejects_swapped_cost_and_energy_pool_sizes(self):
        config, suite = suite_config('qwen3')
        for wrong_study, count in [('qwen3_usd12', 16), ('qwen3_energy16', 12)]:
            with self.subTest(study=wrong_study), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                manifests = {}
                for study in suite['studies']:
                    expected = config['studies'][study]
                    folder = root / 'data' / study
                    folder.mkdir(parents=True)
                    (folder / 'manifest.json').write_text('{}')
                    manifests[study] = dict(
                        models=list(range(count if study == wrong_study else expected['models'])),
                        seeds=[42, 43, 44, 45, 46],
                        encoder=dict(model=expected['encoder'], dimension=expected['dimension']))
                with patch('orbit_routing.experiments.reproduction.load_study',
                           side_effect=lambda source: manifests[source.name]):
                    with self.assertRaisesRegex(ValueError, 'Unexpected model pool'):
                        reproduce_suite('qwen3', root / 'data', root / 'output')
                self.assertFalse((root / 'output').exists())

    def test_encoder_identity_survives_migration_and_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'predictions'
            source.mkdir()
            splits = {}
            for split in ['train', 'validation', 'test']:
                splits[split] = pd.DataFrame(dict(sample_id=[split], prompt=[split+' query'], eval_name=['fixture'],
                                                 model_0_performance=[0.], model_1_performance=[1.],
                                                 model_0_cost=[.1], model_1_cost=[.9]))
            manifest = dict(methods=['fixture'], seeds=[42], models=['m0', 'm1'], split_seed=42,
                            validation_seed=2026, lambdas=[.1, 1.], integer_absolute_quality_tolerance=1.,
                            encoder='Qwen/Qwen3-Embedding-0.6B', encoder_revision='frozen-revision',
                            embedding_dimension=1024, encoder_max_tokens=32768,
                            encoder_overflow_policy='error; no truncation',
                            splits={s:dict(rows=1, prompt_sha256=hashlib.sha256(json.dumps(f.prompt.tolist()).encode()).hexdigest())
                                    for s,f in splits.items()})
            np.savez(source/'fixture_seed42.npz', q=[[0., 1.]], c=[[.1, .9]], qp=[[.2, .8]],
                     cp=[[0., .7]], raw_cp=[[-.2, .7]])
            output=root/'portable'
            archive_legacy_study(manifest,splits,source,output,dataset_models=manifest['models'],
                                 cost_unit='J',physical_cost_scale=100.,cost_provenance={})
            archived=load_study(output)
            self.assertEqual(archived['encoder']['revision'], 'frozen-revision')
            predictions,_,metadata=load_run(output/'predictions/fixture_seed42.npz')
            np.testing.assert_array_equal(predictions.raw_cost, [[-.2, .7]])
            self.assertEqual(metadata['encoder'], archived['encoder'])
            archived['encoder']['model']='sentence-transformers/all-MiniLM-L6-v2'
            (output/'manifest.json').write_text(json.dumps(archived))
            with self.assertRaisesRegex(ValueError, 'encoder identity'):
                load_study(output)


if __name__ == '__main__':
    unittest.main()
