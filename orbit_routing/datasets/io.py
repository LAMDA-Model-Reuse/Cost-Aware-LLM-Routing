"""Versioned NPZ interchange with explicit identities and no pickle payloads."""
import json
from pathlib import Path
import tempfile

import numpy as np

from ..schemas import GroundTruth, Predictions


def save_run(path, predictions, truth, metadata):
    truth.check_alignment(predictions)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    metadata = dict(metadata)
    if not metadata.get('method') or not isinstance(metadata.get('seed'),int):
        raise ValueError('Run metadata requires a method name and integer seed.')
    metadata.update(schema_version=1,cost_unit=truth.cost_unit,physical_cost_scale=truth.physical_cost_scale)
    arrays = dict(q=truth.quality,c=truth.cost,qp=predictions.quality,cp=predictions.cost,
                  query_ids=np.asarray(truth.query_ids),model_ids=np.asarray(truth.model_ids),
                  metadata_json=np.asarray(json.dumps(metadata,allow_nan=False)))
    if predictions.raw_cost is not None:
        arrays['raw_cp'] = predictions.raw_cost
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary,**arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_run(path):
    with np.load(path,allow_pickle=False) as data:
        needed = {'q','c','qp','cp','query_ids','model_ids','metadata_json'}
        missing = needed - set(data.files)
        if missing:
            raise ValueError(f'Not a portable routing run: missing {sorted(missing)}. Import legacy artifacts with verified identities first.')
        metadata = json.loads(str(data['metadata_json']))
        if metadata.get('schema_version')!=1:
            raise ValueError('Unsupported prediction artifact schema version.')
        if not metadata.get('method') or not isinstance(metadata.get('seed'),int):
            raise ValueError('Run metadata requires a method name and integer seed.')
        ids = dict(query_ids=tuple(data['query_ids'].tolist()),model_ids=tuple(data['model_ids'].tolist()))
        truth = GroundTruth(data['q'],data['c'],**ids,cost_unit=metadata['cost_unit'],
                            physical_cost_scale=metadata['physical_cost_scale'])
        predictions = Predictions(data['qp'],data['cp'],**ids,raw_cost=data['raw_cp'] if 'raw_cp' in data else None)
    return predictions,truth,metadata
