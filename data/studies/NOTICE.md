# Data sources

The bundled inputs retain their upstream terms; the repository's MIT code license does not relicense third-party data.

- Benchmark prompts, scores and token counts originate from [LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench). Its [license](https://huggingface.co/datasets/NPULH/LLMRouterBench/blob/main/LICENSE) also refers to the terms of incorporated tasks and model outputs.
- Frozen features were computed with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Model weights are not bundled.
- Energy coefficients come from the pinned [ML.ENERGY v2](https://github.com/ml-energy/leaderboard-v2/tree/c3af7f31e231a2a7021c5f8e2a54dd712d02e6e2) and [v3](https://github.com/ml-energy/leaderboard/tree/2bdd0070186956688e1f842dc28077980fe64013) sources identified in `configs/model_pools/llmrouterbench_energy/energy_profiles.csv`. The license for the specific v3 data snapshot is not established in the local provenance record; no license from another repository is substituted.

The files contain the fixed inputs used for reproduction: request identities and splits, prompts, outcomes, token counts, encoder features, configurations and reference predictions. Internal validation records, model checkpoints and raw model responses are excluded. Same-model and proxy energy mappings are explicitly distinguished in `model_mapping.csv`.
