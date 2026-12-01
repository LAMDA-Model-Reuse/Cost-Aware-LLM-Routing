"""Frozen Qwen3 text embeddings with complete-input checks and last-token pooling."""
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def last_token_pool(hidden, attention_mask):
    """Select the last real token for either padding side, never a padding token."""
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    last = positions.expand_as(attention_mask).masked_fill(~attention_mask.bool(), -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("Qwen embedding input contains an empty token sequence")
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def create_qwen3_embedder(model_dir, device="cpu", *, dimension=1024, max_length=32768, overflow_policy='error'):
    """Use last-token/L2 pooling with an explicit long-document policy.

    Inputs remain the original prompts, with no retrieval-specific instruction.
    Model/tokenizer loading is local-only so an experiment cannot change revision.
    The default rejects overflow. Chunking is a documented document-level
    extension, not a claim that the model attends across the whole long input.
    """
    if not Path(model_dir).is_dir():
        raise FileNotFoundError(f"Download the Qwen3 embedding model first: {model_dir}")
    if max_length < 1:
        raise ValueError("max_length must be positive")
    if overflow_policy not in {'error', 'chunk', 'truncate'}:
        raise ValueError('Unknown Qwen overflow policy')
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left", local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype, attn_implementation="sdpa",
                                      local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    if model.config.hidden_size != dimension:
        raise ValueError(f"Expected {dimension} dimensions, got {model.config.hidden_size}")
    if max_length > model.config.max_position_embeddings:
        raise ValueError("Requested context exceeds the model's positional limit")

    @torch.inference_mode()
    def encode(texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Qwen embedding requires nonempty text inputs")
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        lengths = batch["attention_mask"].sum(dim=1)
        if lengths.max().item() > max_length and overflow_policy == 'error':
            raise ValueError(f"Input has {lengths.max().item()} tokens, limit {max_length}; no text was truncated")
        if lengths.max().item() > max_length:
            outputs = []
            for ids, mask in zip(batch['input_ids'], batch['attention_mask']):
                ids = ids[mask.bool()]
                if overflow_policy == 'truncate':
                    ids = ids[:max_length]
                chunks, weights = [], []
                for start in range(0, len(ids), max_length):
                    chunk = ids[start:start + max_length].unsqueeze(0).to(device)
                    attention = torch.ones_like(chunk)
                    hidden = model(input_ids=chunk, attention_mask=attention, use_cache=False).last_hidden_state
                    pooled = last_token_pool(hidden, attention).float()
                    if not torch.isfinite(pooled).all() or (pooled.norm(dim=1) <= 1e-12).any():
                        raise ValueError('Qwen embedding returned non-finite or zero chunk vectors')
                    chunks.append(torch.nn.functional.normalize(pooled, p=2, dim=1)[0])
                    weights.append(chunk.shape[1])
                pooled = (torch.stack(chunks) * torch.tensor(weights, device=device)[:, None]).sum(dim=0)
                if not torch.isfinite(pooled).all() or pooled.norm() <= 1e-12:
                    raise ValueError('Invalid pooled document vector')
                outputs.append(torch.nn.functional.normalize(pooled, p=2, dim=0))
            return torch.stack(outputs)
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(**batch, use_cache=False)
        pooled = last_token_pool(output.last_hidden_state, batch["attention_mask"]).float()
        values = torch.nn.functional.normalize(pooled, p=2, dim=1)
        if not torch.isfinite(values).all() or (pooled.norm(dim=1) <= 1e-12).any():
            raise ValueError("Qwen embedding returned non-finite or zero vectors")
        return values

    encode.tokenizer = tokenizer
    encode.max_length = max_length
    encode.model = model
    encode.overflow_policy = overflow_policy
    return encode, dimension
