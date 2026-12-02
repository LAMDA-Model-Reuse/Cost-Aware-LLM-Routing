"""Read portable studies with explicit identities and file integrity."""
import hashlib
import json
from pathlib import Path


from .io import load_run
from .._compat import read_study_manifest


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_study(path, *, verify=True):
    path = Path(path).resolve()
    manifest = json.loads((path/'manifest.json').read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported study schema.')
    expected = {(method, seed) for method in manifest['methods'] for seed in manifest['seeds']}
    actual = [(row['method'], row['seed']) for row in manifest['runs']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Study does not contain exactly one run for each method and seed.')
    for item in manifest['runs']:
        target = (path/item['path']).resolve()
        if not target.is_relative_to(path):
            raise ValueError('Study run path escapes its data directory.')
        if verify and sha256(target) != item['sha256']:
            raise ValueError(f'Prediction checksum mismatch: {item["path"]}')
        predictions, truth, metadata = load_run(target)
        if metadata['method'] != item['method'] or metadata['seed'] != item['seed'] or list(truth.model_ids) != manifest['models']:
            raise ValueError('Run identity differs from the study manifest.')
        if 'encoder' in manifest and metadata.get('encoder') != manifest['encoder']:
            raise ValueError('Run encoder identity differs from the study manifest.')
    if verify:
        for name, digest in manifest['data_files'].items():
            target = (path/name).resolve()
            if not target.is_relative_to(path) or sha256(target) != digest:
                raise ValueError(f'Ground-truth checksum mismatch: {name}')
    return read_study_manifest(manifest)
