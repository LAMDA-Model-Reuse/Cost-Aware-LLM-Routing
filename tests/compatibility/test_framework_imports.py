"""Evaluation and registry discovery must work without any training extras."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class FrameworkImportsTest(unittest.TestCase):
    def run_isolated(self, code):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c', code], cwd=directory,
                                    env={**os.environ, 'PYTHONPATH':str(ROOT)},
                                    text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_evaluation_and_registry_do_not_import_training_packages(self):
        self.run_isolated('''
import importlib.abc, sys
class RejectTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','datasets','transformers','clip','torch_geometric','hdbscan','saverouter','routefm'}:
            raise AssertionError('Unexpected training import: '+fullname)
sys.meta_path.insert(0,RejectTraining())
import methods, utils
from train import ROUTER_REGISTRY
from utils.routing_objectives import GlobalAllocator
from orbit_routing.metrics import prediction_metrics
from main import load_config
assert len(ROUTER_REGISTRY)==31
assert 'GraphRouter' in ROUTER_REGISTRY
assert 'methods.GraphRouter' not in sys.modules
assert GlobalAllocator([[0,1]],[[0,2]]).policy(1).tolist()==[[.5,.5]]
assert load_config('LLMRouterBench','knn')['method']=='knn'
''')

    def test_config_and_description_resolve_outside_repository(self):
        output = self.run_isolated('''
from main import load_config
from pathlib import Path
import json
c=load_config('LLMROUTERBENCH','KNN',device='cpu')
assert Path(c['description_path']).is_file()
print(json.dumps({'method':c['method'],'device':c['device']}))
''')
        self.assertEqual(json.loads(output), {'method':'knn','device':'cpu'})

    def test_factory_resolves_class_after_direct_submodule_import(self):
        self.run_isolated('''
from methods.MIRT import MIRT
from train import ROUTER_REGISTRY
assert ROUTER_REGISTRY['MIRT'] is MIRT
''')


if __name__=='__main__':unittest.main()
