"""Preserve verified training configs and already-cached features; never encode anew."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from orbit_routing.datasets.archive import load_study,sha256
from orbit_routing._artifacts import transactional_output
from orbit_routing.routers.features import StoredTextFeatures


@transactional_output
def export(source,study,output,*,checkpoints=None):
    manifest=load_study(study)
    output.mkdir(parents=True,exist_ok=False)
    (output/'configs').mkdir()
    query=pd.read_parquet(study/'queries.parquet')
    features={};identities={};config_sources=[];cached_batches=[]
    frozen_path=None;encoder_models=set();dimensions=set();description_mapping=None
    for seed in manifest['seeds']:
        for method in manifest['methods']:
            stem=f'{method}_seed{seed}'
            config_file=source/'configs'/f'{stem}.json'
            if config_file.exists():
                config=json.loads(config_file.read_text());origin=config_file
            else:
                if checkpoints is None:raise FileNotFoundError(config_file)
                import torch
                origin=checkpoints/f'{stem}.pt'
                config=torch.load(origin,map_location='cpu',weights_only=False)['args']
            signature=json.dumps(config['embeddings'],sort_keys=True)
            embedding=config['embeddings']
            encoder_models.add(embedding['text_model']);dimensions.add(embedding['out_dim'])
            if len(encoder_models)!=1 or len(dimensions)!=1:
                raise ValueError('A study must use one encoder and feature dimension.')
            description_path=Path(config['description_path'])
            description_path=description_path if description_path.is_absolute() else ROOT/description_path
            descriptions=json.loads(description_path.read_text())
            if isinstance(descriptions,dict):
                descriptions=[dict(model_name=k,description=v) for k,v in descriptions.items()]
            mapping={str(row.get('model_name',row.get('model'))):row['description'].strip() for row in descriptions}
            ordered=[mapping[m] for m in manifest['models']]
            if description_mapping is not None and mapping!=description_mapping:
                raise ValueError('Model descriptions differ between training runs.')
            description_mapping=mapping
            (output/'model_descriptions.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2)+'\n')
            batches=[query[query.split.eq(s)].sort_values('split_row').prompt.tolist() for s in ('train','test')]
            batches.append(ordered)
            if embedding.get('feature_path'):
                # Qwen studies already store a content-addressed feature table.
                path=Path(embedding['feature_path'])
                path=path if path.is_absolute() else ROOT/path
                if sha256(path)!=embedding['feature_sha256']:
                    raise ValueError('Frozen feature checksum differs from the training configuration.')
                if frozen_path is not None and sha256(frozen_path)!=sha256(path):
                    raise ValueError('Training runs reference different feature tables.')
                if signature not in identities:
                    table=StoredTextFeatures(path)
                    if table.values.shape[1]!=embedding['out_dim']:
                        raise ValueError('Frozen feature dimension differs from training configuration.')
                    for texts in batches:
                        if any(hashlib.sha256(t.encode()).hexdigest() not in table.index for t in texts):
                            raise ValueError('Training/test/model-description text absent from frozen features.')
                    identities[signature]=table
                frozen_path=path
            else:
                from utils.routing_experiment import CachedTextEmbedder
                if signature not in identities:
                    identities[signature]=CachedTextEmbedder(config,None)
                cache=identities[signature]
                for texts in batches:
                    digest=hashlib.sha256(cache.identity.encode());digest.update(json.dumps(texts,ensure_ascii=False).encode())
                    path=cache.directory/(digest.hexdigest()+'.npy')
                    if str(path) in cached_batches:continue
                    values=np.load(path,allow_pickle=False)
                    if values.shape!=(len(texts),embedding['out_dim']) or not np.isfinite(values).all():
                        raise ValueError('Cached feature shape/content does not match the original text ordering.')
                    for text,value in zip(texts,values):
                        key=hashlib.sha256(str(text).encode()).hexdigest()
                        if key in features:np.testing.assert_array_equal(features[key],value)
                        else:features[key]=value
                    cached_batches.append(str(path))
            portable=deepcopy(config)
            portable['description_path']='model_descriptions.json'
            portable['dataset']={'name':config['dataset']['name']}
            portable.pop('evaluation',None)
            for key in ('cache_dir','text_model_dir','image_model_dir','feature_path'):
                portable.get('embeddings',{}).pop(key,None)
            text=json.dumps(portable,indent=2,allow_nan=False)+'\n'
            if '/data/' in text or '/home/' in text:raise ValueError('Unconverted local path in training configuration.')
            (output/'configs'/f'{stem}.json').write_text(text)
            config_sources.append(dict(method=method,seed=seed,source_sha256=sha256(origin),
                                       source_kind='configuration' if config_file.exists() else 'trusted_local_checkpoint'))
            record=source/'training_records'/f'{stem}.json'
            if record.exists():
                measured=json.loads(record.read_text())
                if measured['config_sha256']!=sha256(origin):
                    raise ValueError('Historical training record/configuration mismatch.')
                archived=next(r for r in manifest['runs'] if r['method']==method and r['seed']==seed)
                from orbit_routing.datasets.io import load_run
                _,_,metadata=load_run(study/archived['path'])
                if measured['prediction_sha256']!=metadata['source_prediction_sha256']:
                    raise ValueError('Historical training record/prediction mismatch.')
                if measured['features_sha256']!=embedding.get('feature_sha256'):
                    raise ValueError('Historical training record/features mismatch.')
                (output/'historical_training_records').mkdir(exist_ok=True)
                shutil.copy2(record,output/'historical_training_records'/record.name)
    keys=sorted(features)
    if frozen_path is not None:
        if features:raise ValueError('Cannot mix cached batches and frozen feature tables in one study.')
        shutil.copy2(frozen_path,output/'text_features.npz')
        provenance_path=frozen_path.parent/'manifest.json'
        provenance=json.loads(provenance_path.read_text())
        if provenance['features_sha256']!=sha256(frozen_path) or provenance['model']!=next(iter(encoder_models)):
            raise ValueError('Encoder provenance does not identify this feature table.')
        if provenance['dimension']!=next(iter(dimensions)):
            raise ValueError('Encoder provenance dimension mismatch.')
        if 'encoder' in manifest and provenance['revision']!=manifest['encoder'].get('revision'):
            raise ValueError('Encoder revision mismatch.')
        shutil.copy2(provenance_path,output/'encoder_provenance.json')
        vector_count=len(next(iter(identities.values())).index)
    else:
        np.savez_compressed(output/'text_features.npz',text_sha256=np.asarray(keys),features=np.stack([features[k] for k in keys]))
        vector_count=len(keys)
    metadata=dict(schema_version=1,source_study_sha256=sha256(study/'manifest.json'),
                  feature_encoder=next(iter(encoder_models)),embedding_dimension=next(iter(dimensions)),
                  encoder_cache_identities=sorted({v.identity for v in identities.values() if hasattr(v,'identity')}),
                  encoded_splits=['train','test','model_descriptions'],validation_features='Not used by these frozen predictor training runs',
                  config_sources=config_sources,training_threads=4,
                  artifact_hashes={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return dict(output=str(output),text_vectors=vector_count,configurations=len(config_sources))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path)
    args=parser.parse_args()
    print(json.dumps(export(args.source,args.study,args.output,checkpoints=args.checkpoints),indent=2))


if __name__=='__main__':main()
