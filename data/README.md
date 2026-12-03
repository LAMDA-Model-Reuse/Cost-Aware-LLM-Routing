# Reproduction data

The repository includes the four fixed input collections under `studies/`: `usd12`, `energy16`, `qwen3_usd12` and `qwen3_energy16`. No additional data download is required for the documented commands.

Each collection contains request identities and splits, benchmark prompts and outcomes, reference predictions, per-seed training configurations, and frozen encoder features. These are required reproduction inputs; model checkpoints and raw model responses are not included. Keep filenames and manifests together because readers validate their identities and SHA-256 hashes.

See [dataset formats and preparation](../docs/datasets.md) and [source terms](studies/NOTICE.md). The energy model mapping and measurement coefficients are in `configs/model_pools/llmrouterbench_energy/` at the repository root. Write new results to `outputs/`, not into these input directories.
