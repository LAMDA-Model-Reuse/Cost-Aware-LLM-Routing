import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils.data import LLMRouterBenchLoader
from utils.llmrouterbench_energy import CATALOG


A, B = 'Llama-3.1-8B-Instruct', 'Qwen3-8B'
PROXY = 'Llama-3.1-8B-UltraMedical'


class EnergyPoolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = {'seed':42,'dataset':{
            'name':'LLMRouterBench','dataset_dir':str(self.root),'model_pool':'energy16',
            'cost_target':'energy','models':[A,B],'tasks':['aime'],
            'split':{'mode':'in-domain','ratios':{'train':.5,'test':.5}}}}
        records = [self.record('one', 100, .5, 1.), self.record('two', 0, 1., 2.),
                   self.record('three', 300, 1., 3.), self.record('only-a', 100, 1., 4.)]
        self.write(A, 'test', '20260101_000000', records)
        self.write(B, 'test_1000', '20260101_000000', [
            self.record('one', 200, 1., 2.), self.record('two', 200, .5, 2.),
            self.record('three', 200, .5, 2.), self.record('only-b', 100, 1., 4.)])
        # Same question, different split/index/prompt template; latest released result wins.
        latest = self.record(' o n e ', 400, .5, 4.)
        latest.update(index=991, prompt='another model template')
        self.write(B, 'test_3000', '20260201_000000', [latest])

    @staticmethod
    def record(question, tokens, score, cost):
        return dict(index=0, origin_query=question, prompt='prompt '+question,
                    completion_tokens=tokens, prompt_tokens=10, score=score, cost=cost,
                    raw_output='response', prediction='answer',ground_truth='answer')

    def write(self,model,split,timestamp,records):
        path=self.root/'raw'/'bench-release'/'aime'/split/model/f'results_{timestamp}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'records':records}))

    def loader(self,**changes):
        args=copy.deepcopy(self.args);args['dataset'].update(changes)
        return LLMRouterBenchLoader(str(self.root),args)

    def test_default_pool_and_cache_are_preserved(self):
        default=LLMRouterBenchLoader(str(self.root),{'seed':42})
        self.assertEqual(len(default.model_list),12)
        self.assertEqual(Path(default.cache_path).name,'llmrouterbench_performance_cost_v3.pkl')
        circuit=LLMRouterBenchLoader(str(self.root),{'include_circuit_fields':True})
        self.assertEqual(Path(circuit.cache_path).name,'llmrouterbench_circuit_v1.pkl')
        with self.assertRaisesRegex(ValueError,'Select energy16'):
            LLMRouterBenchLoader(str(self.root),{'dataset':{'cost_target':'energy'}})

    def test_common_questions_valid_usage_latest_version_and_energy(self):
        loader=self.loader();models,df=loader.process(loader.download())
        self.assertEqual(models,[A,B]);self.assertEqual(len(df),2)
        by_question=df.set_index('origin_query')
        self.assertEqual(by_question.loc['one','model_1_completion_tokens'],400)
        coefficients=loader.energy_pool.mapping.j_per_output_token.to_numpy()
        expected=np.array([[100,400],[300,200]])*coefficients
        np.testing.assert_array_equal(df[['model_0_energy_j','model_1_energy_j']],expected)
        np.testing.assert_array_equal(df[['model_0_cost','model_1_cost']],expected/expected.max())
        audit=df.attrs['llmrouterbench']['audit'][-1]
        self.assertEqual((audit['common_questions'],audit['excluded_questions']),(3,1))
        self.assertTrue(Path(loader.cache_path).with_suffix('.audit.json').is_file())
        cached=self.loader().process(None)[1]
        pd.testing.assert_frame_equal(cached,df)
        train,test,_=loader.run()
        self.assertTrue(set(train.sample_id).isdisjoint(test.sample_id))

    def test_usd_pair_uses_same_rows_and_separate_cache(self):
        energy=self.loader();_,e=energy.process(energy.download())
        usd=self.loader(cost_target='usd');_,u=usd.process(usd.download())
        self.assertNotEqual(energy.cache_path,usd.cache_path)
        self.assertEqual(e.sample_id.tolist(),u.sample_id.tolist())
        np.testing.assert_array_equal(e[['model_0_performance','model_1_performance']],u[['model_0_performance','model_1_performance']])
        np.testing.assert_allclose(u[['model_0_cost','model_1_cost']],np.array([[1.,4.],[3.,2.]])/4)
        self.assertEqual(u.attrs['llmrouterbench']['cost_units'],'USD')

    def test_carbon_units_normalization_and_intensity_cache(self):
        energy=self.loader();_,e=energy.process(energy.download())
        carbon=self.loader(cost_target='carbon');_,c=carbon.process(carbon.download())
        doubled=self.loader(cost_target='carbon',carbon_intensity_gco2e_per_kwh=800)
        _,d=doubled.process(doubled.download())
        self.assertEqual(len({energy.cache_path,carbon.cache_path,doubled.cache_path}),3)
        self.assertEqual(e.sample_id.tolist(),c.sample_id.tolist())
        for i in range(2):
            np.testing.assert_array_equal(e[f'model_{i}_cost'],c[f'model_{i}_cost'])
            np.testing.assert_array_equal(e[f'model_{i}_cost'],d[f'model_{i}_cost'])
            np.testing.assert_allclose(c[f'model_{i}_carbon_g'],e[f'model_{i}_energy_j']/9000)
            np.testing.assert_array_equal(d[f'model_{i}_carbon_g'],2*c[f'model_{i}_carbon_g'])
        meta=c.attrs['llmrouterbench']
        self.assertEqual(meta['cost_units'],'gCO2e')
        self.assertAlmostEqual(meta['cost_scale'],e.attrs['llmrouterbench']['cost_scale']/9000)
        for intensity in [0,-1,float('nan'),float('inf')]:
            with self.assertRaisesRegex(ValueError,'finite and positive'):
                self.loader(cost_target='carbon',carbon_intensity_gco2e_per_kwh=intensity)

    def test_energy_carbon_do_not_require_usd_labels(self):
        self.write(A,'test','20260301_000000',[self.record('one',100,.5,None)])
        for target in ['energy','carbon']:
            loader=self.loader(cost_target=target)
            _,df=loader.process(loader.download())
            self.assertEqual(len(df),2)
            self.assertTrue(df.loc[df.origin_query.eq('one'),'model_0_cost_usd_original'].isna().all())
        loader=self.loader(cost_target='usd')
        with self.assertRaisesRegex(ValueError,'missing/invalid USD'):
            loader.process(loader.download())

    def test_exact_only_pool_and_invalid_candidates(self):
        args=copy.deepcopy(self.args);args['dataset'].pop('models');args['dataset']['model_pool']='energy_measured7'
        direct=LLMRouterBenchLoader(str(self.root),args)
        self.assertEqual(len(direct.model_list),7)
        self.assertTrue(direct.energy_pool.mapping.match.eq('same_model').all())
        with self.assertRaisesRegex(ValueError,'without allowed energy profiles'):
            self.loader(model_pool='energy_measured7',models=[A,PROXY])
        with self.assertRaisesRegex(ValueError,'without allowed energy profiles'):
            self.loader(models=['gpt-5'])
        with self.assertRaisesRegex(ValueError,'Unknown LLMRouterBench model_pool'):
            self.loader(model_pool='typo')
        with self.assertRaisesRegex(ValueError,'distinct'):
            self.loader(models=[A,A])

    def test_cache_depends_on_coefficients_order_and_response_fields(self):
        original=self.loader()
        profiles=pd.read_csv(CATALOG/'energy_profiles.csv')
        path=self.root/'profiles.csv';profiles.to_csv(path,index=False)
        first=self.loader(energy_profiles=str(path))
        profiles.loc[profiles.energy_profile.eq('L8'),'j_per_output_token']*=2
        profiles.to_csv(path,index=False)
        second=self.loader(energy_profiles=str(path))
        self.assertNotEqual(first.cache_path,second.cache_path)
        reversed_loader=self.loader(models=[B,A])
        self.assertNotEqual(original.cache_path,reversed_loader.cache_path)
        models,df=reversed_loader.process(reversed_loader.download())
        self.assertEqual(models,[B,A]);self.assertIn(400,df.model_0_completion_tokens.to_list())
        circuit=self.loader(include_circuit_fields=True)
        self.assertNotEqual(original.cache_path,circuit.cache_path)
        _,frame=circuit.process(circuit.download())
        self.assertEqual(set(frame.answer),{'answer'})
        self.assertEqual(set(frame.model_1_response),{'response'})

    def test_missing_model_results_and_invalid_coefficients_fail(self):
        missing=self.loader(models=[A,PROXY])
        with self.assertRaisesRegex(FileNotFoundError,PROXY):
            missing.process(missing.download())
        profiles=pd.read_csv(CATALOG/'energy_profiles.csv')
        profiles.loc[0,'j_per_output_token']=0
        path=self.root/'bad.csv';profiles.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'finite and positive'):
            self.loader(energy_profiles=str(path))
        mapping=pd.read_csv(CATALOG/'model_mapping.csv')
        mapping.loc[mapping.benchmark_model_id.eq(A),'energy_profile']='Q8'
        path=self.root/'mislabeled.csv';mapping.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'exact model ID'):
            self.loader(energy_model_mapping=str(path))


if __name__=='__main__':unittest.main()
