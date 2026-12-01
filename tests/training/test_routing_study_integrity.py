import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from methods.base import BaseRouter
from utils.routing_experiment import CachedTextEmbedder


class ToyRouter(BaseRouter):
    def train(self): pass
    def predict(self,values): return values


class StudyIntegrityTest(unittest.TestCase):
    def test_split_seed_is_independent_of_training_seed(self):
        for seed,split in [(7,42),(8,42),(7,None)]:
            args={'seed':seed,'device':'cpu'}
            if split is not None: args['split_seed']=split
            with patch('methods.base.download_dataset',return_value=(None,None,[])) as loader:
                router=ToyRouter(args)
            self.assertEqual(loader.call_args.args[0]['seed'],split if split is not None else seed)
            self.assertEqual(router.seed,seed)
            self.assertEqual(router.args['seed'],seed)

    def test_feature_cache_tracks_order_and_encoder_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/'encoder'; model.mkdir()
            tokenizer=model/'tokenizer.json'; tokenizer.write_text('version one')
            args={'device':'cpu','embeddings':{'cache_dir':str(root/'cache'),'text_model_dir':str(model),
                                             'text_model':'fixture','out_dim':3,'training':False}}
            calls=[]
            class Encoder:
                def __init__(self,args): pass
                def run_embed(self,texts,images=None):
                    calls.append(list(texts))
                    return torch.tensor([[len(t),ord(t[0]),1] for t in texts],dtype=torch.float32)
            cache=CachedTextEmbedder(args,Encoder)
            first=cache.run_embed(['a','bb'])
            torch.testing.assert_close(first,cache.run_embed(['a','bb']))
            self.assertEqual(len(calls),1)
            torch.testing.assert_close(first.flip(0),cache.run_embed(['bb','a']))
            self.assertEqual(len(calls),2)
            tokenizer.write_text('version two')
            CachedTextEmbedder(args,Encoder).run_embed(['a','bb'])
            self.assertEqual(len(calls),3)


if __name__=='__main__':unittest.main()
