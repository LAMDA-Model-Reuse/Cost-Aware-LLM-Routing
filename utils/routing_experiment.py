"""Frozen text-feature caching and recoverable eight-router checkpoints."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import torch


class CachedTextEmbedder:
    def __init__(self, args, factory):
        self.args, self.factory, self.encoder = args, factory, None
        em = args["embeddings"]
        if em.get("training") or em.get("image_model") or em.get("joint_model"):
            raise ValueError("Experiment cache requires a frozen text-only encoder.")
        self.directory = Path(em["cache_dir"])
        self.directory.mkdir(parents=True, exist_ok=True)
        config = {k: v for k, v in em.items() if k not in {"cache_dir", "device", "batch_size"}}
        # Actual local model/tokenizer content contributes to cache identity.
        folder = Path(em.get("text_model_dir", "./all-MiniLM-L6-v2"))
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
        if em.get("text_model", "").startswith("Qwen/Qwen3-Embedding-"):
            # Invalidate older Qwen caches that selected incorrect positions for
            # left-padded inputs or silently truncated long requests.
            digest.update((Path(__file__).parent / "qwen_embedding.py").read_bytes())
            tokenizer_config = folder / "tokenizer_config.json"
            if tokenizer_config.exists():
                digest.update(tokenizer_config.read_bytes())
        for name in ("model.safetensors", "config.json", "tokenizer.json", "modules.json", "1_Pooling/config.json"):
            path = folder / name
            if path.exists():
                digest.update(name.encode())
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
        self.identity = digest.hexdigest()

    def run_embed(self, texts=None, images=None):
        if texts is None or images is not None:
            raise ValueError("Cached routing experiment expects text-only queries.")
        texts = [texts] if isinstance(texts, str) else list(texts)
        digest = hashlib.sha256(self.identity.encode())
        digest.update(json.dumps(texts, ensure_ascii=False).encode())
        path = self.directory / (digest.hexdigest() + ".npy")
        if path.exists():
            values = np.load(path, allow_pickle=False)
            logging.info("[feature-cache] Hit %s, shape=%s", path, values.shape)
        else:
            logging.info("[feature-cache] Encoding %d texts -> %s", len(texts), path)
            if self.encoder is None:
                self.encoder = self.factory(self.args)
            result = self.encoder.run_embed(texts=texts, images=None)
            values = result.detach().cpu().numpy() if isinstance(result, torch.Tensor) else np.asarray(result)
            values = np.asarray(values, dtype=np.float32)
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, values, allow_pickle=False)
            temp.replace(path)
        expected = (len(texts), self.args["embeddings"]["out_dim"])
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Invalid feature cache {path}: {values.shape}, expected {expected}")
        return torch.from_numpy(values.copy()).to(self.args.get("device", "cpu"))


def save_checkpoint(router, path):
    """Preserve native estimator objects as well as explicit tensor weights.

    kNN/CARROT/SAVERouter need fitted indexes/statistics, not just neural weights.
    Test labels, query frames and encoder instances are excluded from this file.
    """
    state = {key: value for key, value in router.__dict__.items()
             if key not in {"embedder", "train_df", "test_df"}}
    weights = {}
    for name, value in state.items():
        if isinstance(value, torch.nn.Module):
            weights[name] = {key: tensor.detach().cpu() for key, tensor in value.state_dict().items()}
        elif isinstance(value, torch.nn.Parameter):
            weights[name] = value.detach().cpu()
    payload = {"format": "orbit_router_v1", "class": type(router).__name__,
               "args": router.args, "model_list": router.model_list,
               "state": state, "weights": weights}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(path)
    logging.info("[checkpoint] Saved %s (%d bytes)", path, path.stat().st_size)


def load_checkpoint(path, train_df, test_df, model_list):
    from train import ROUTER_REGISTRY
    from utils.embedding import Embedder
    # Only load checkpoints produced locally by this experiment.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "orbit_router_v1" or payload["model_list"] != model_list:
        raise ValueError("Checkpoint format or candidate order mismatch.")
    cls = ROUTER_REGISTRY[payload["args"]["method"]]
    router = cls.__new__(cls)
    router.__dict__.update(payload["state"])
    router.train_df, router.test_df = train_df, test_df
    router.device = torch.device("cpu")
    router.args["device"] = "cpu"
    router.args["embeddings"]["device"] = "cpu"
    router.embedder = (CachedTextEmbedder(router.args, Embedder)
                       if router.args["embeddings"].get("cache_dir") else Embedder(router.args))
    return router
