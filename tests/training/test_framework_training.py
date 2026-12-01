"""The packaged predictors must reproduce the existing eight training paths."""
import logging
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
from scripts.checks import smoke_all_methods as smoke
from train import create_router as legacy_router
from orbit_routing.routers import create_router, ROUTERS
from orbit_routing.routers.features import StoredTextFeatures


class NativePredictorTest(unittest.TestCase):
    def test_frozen_features_follow_text_identity_and_reject_missing_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'features.npz'
            keys=np.asarray([hashlib.sha256(s.encode()).hexdigest() for s in ['first','second']])
            values=np.asarray([[1.,2.],[3.,4.]],dtype=np.float32)
            np.savez_compressed(path,text_sha256=keys,features=values)
            stored=StoredTextFeatures(path)
            np.testing.assert_array_equal(stored.run_embed(['second','first','second']).numpy(),values[[1,0,1]])
            with self.assertRaisesRegex(ValueError,'absent'):
                stored.run_embed(['unknown'])
            with self.assertRaisesRegex(ValueError,'text-only'):
                stored.run_embed(['first'],images=['unexpected'])
            np.savez_compressed(path,text_sha256=keys[[0,0]],features=values)
            with self.assertRaisesRegex(ValueError,'Invalid'):
                StoredTextFeatures(path)

    def test_all_eight_train_with_injected_data_and_match_legacy_predictions(self):
        previous=Path.cwd();threads=torch.get_num_threads();level=logging.getLogger().level
        try:
            torch.set_num_threads(1)
            logging.getLogger().setLevel(logging.INFO)
            with tempfile.TemporaryDirectory(prefix='orbit-predictors-') as tmp:
                directory=Path(tmp)
                os.chdir(ROOT)
                base=smoke._prepare(directory,real=False,benchmarks=['XRouteBench'])['XRouteBench']
                os.chdir(directory)
                for method in ROUTERS:
                    with self.subTest(method=method):
                        captured=[]
                        def construct(args):
                            result=legacy_router(args);captured.append(result);return result
                        with patch.object(smoke,'create_router',side_effect=construct):
                            result=smoke._run(base,method,directory,directory,None,False)
                        self.assertEqual(result['status'],'PASS')
                        legacy=captured[0]
                        training=legacy.train_df.copy();query=legacy.test_df.copy()
                        if 'sample_id' not in training:
                            training['sample_id']=[f'train-{i}' for i in range(len(training))]
                            query['sample_id']=[f'test-{i}' for i in range(len(query))]
                        native=create_router(method,legacy.args,training_frame=training,
                                             model_ids=legacy.model_list,embedder=legacy.embedder)
                        self.assertFalse(hasattr(native.router,'evaluate'))
                        native.fit()
                        features=legacy.embedder.run_embed(texts=query.prompt.astype(str).tolist())
                        expected_q,expected_c=legacy.predict(features)
                        actual=native.predict(features,query_ids=tuple(query.sample_id.astype(str)),
                                              model_ids=tuple(legacy.model_list),query_frame=query)
                        np.testing.assert_allclose(actual.quality,expected_q,rtol=1e-6,atol=1e-7)
                        np.testing.assert_allclose(actual.raw_cost,expected_c,rtol=1e-6,atol=1e-7)
                        self.assertFalse(any(c.endswith(('_cost','_performance')) for c in native.router.test_df))
                        self.assertGreater(native.training_metadata['training_seconds'],0)
        finally:
            os.chdir(previous);torch.set_num_threads(threads);logging.getLogger().setLevel(level)


if __name__=='__main__':unittest.main()
