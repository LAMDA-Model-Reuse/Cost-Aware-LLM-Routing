"""Frozen-feature migration must verify content and never invoke an encoder."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('training_input_export',ROOT/'experiments/export_training_inputs.py')
exporter=importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class TrainingInputExportTest(unittest.TestCase):
    def fixture(self,root,*,omit_test=False):
        source,study,features=root/'source',root/'study',root/'features'
        (source/'configs').mkdir(parents=True);study.mkdir();features.mkdir()
        metadata=dict(methods=['mlp'],seeds=[42],models=['m'],encoder=dict(revision='fixed'))
        (study/'manifest.json').write_text(json.dumps(metadata))
        pd.DataFrame(dict(split=['train','test'],split_row=[0,0],prompt=['training','testing'])).to_parquet(study/'queries.parquet')
        descriptions=source/'descriptions.json'
        descriptions.write_text(json.dumps({'m':'model description'}))
        texts=['training','model description'] if omit_test else ['training','testing','model description']
        values=np.arange(len(texts)*2,dtype=np.float32).reshape(len(texts),2)
        path=features/'text_features.npz'
        np.savez_compressed(path,text_sha256=[hashlib.sha256(t.encode()).hexdigest() for t in texts],features=values)
        digest=exporter.sha256(path)
        (features/'manifest.json').write_text(json.dumps(dict(features_sha256=digest,model='fixture-encoder',dimension=2,revision='fixed')))
        config=dict(description_path=str(descriptions),dataset=dict(name='fixture',dataset_dir=str(root)),
                    embeddings=dict(text_model='fixture-encoder',out_dim=2,feature_path=str(path),feature_sha256=digest))
        (source/'configs/mlp_seed42.json').write_text(json.dumps(config))
        return source,study,metadata,config,path,values

    def test_export_is_portable_and_retains_exact_feature_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source,study,manifest,_,features,_=self.fixture(root)
            with patch.object(exporter,'load_study',return_value=manifest):
                result=exporter.export(source,study,root/'output')
            self.assertEqual(result['configurations'],1)
            self.assertEqual((root/'output/text_features.npz').read_bytes(),features.read_bytes())
            config=json.loads((root/'output/configs/mlp_seed42.json').read_text())
            self.assertNotIn('feature_path',config['embeddings'])
            self.assertNotIn('dataset_dir',config['dataset'])
            metadata=json.loads((root/'output/manifest.json').read_text())
            self.assertEqual(metadata['feature_encoder'],'fixture-encoder')
            self.assertEqual(metadata['source_study_sha256'],exporter.sha256(study/'manifest.json'))
            for path,digest in metadata['artifact_hashes'].items():
                self.assertEqual(exporter.sha256(root/'output'/path),digest)

    def test_corrupt_or_missing_features_leave_no_completed_output(self):
        for failure in ['checksum','missing_text']:
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                source,study,manifest,config,_,_=self.fixture(root,omit_test=failure=='missing_text')
                if failure=='checksum':
                    config['embeddings']['feature_sha256']='0'*64
                    (source/'configs/mlp_seed42.json').write_text(json.dumps(config))
                with patch.object(exporter,'load_study',return_value=manifest):
                    with self.assertRaisesRegex(ValueError,'checksum|absent'):
                        exporter.export(source,study,root/'output')
                self.assertFalse((root/'output').exists())
                self.assertFalse(list(root.glob('output.incomplete-*')))


if __name__=='__main__':unittest.main()
