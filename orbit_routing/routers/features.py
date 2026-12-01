"""Replay frozen text embeddings by content identity, without loading an encoder."""
import hashlib
import numpy as np


class StoredTextFeatures:
    def __init__(self,path,*,device='cpu'):
        with np.load(path,allow_pickle=False) as arrays:
            ids=arrays['text_sha256'].tolist()
            self.values=np.asarray(arrays['features'],dtype=np.float32)
        if len(set(ids))!=len(ids) or self.values.ndim!=2 or len(self.values)!=len(ids) or not np.isfinite(self.values).all():
            raise ValueError('Invalid frozen text-feature artifact.')
        self.index={key:i for i,key in enumerate(ids)}
        self.device=device

    def run_embed(self,texts=None,images=None):
        import torch
        if texts is None or images is not None:
            raise ValueError('This frozen study contains text-only features.')
        texts=[texts] if isinstance(texts,str) else texts
        keys=[hashlib.sha256(str(text).encode()).hexdigest() for text in texts]
        missing=[key for key in keys if key not in self.index]
        if missing:
            raise ValueError(f'{len(missing)} texts are absent from the frozen feature table; no encoder/network fallback is used.')
        return torch.from_numpy(self.values[[self.index[key] for key in keys]].copy()).to(self.device)
