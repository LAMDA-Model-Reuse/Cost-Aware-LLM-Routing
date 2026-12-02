# Data formats and compatibility

The repository includes four frozen datasets in `data/studies/`: benchmark prompts and outcomes, split identities, reference predictions, per-seed training configurations and frozen encoder features. Encoder weights and raw model responses are not required or bundled. Data retain the source terms listed in `data/studies/NOTICE.md`.

## Prediction runs

`orbit_routing.datasets.save_run(path, predictions, truth, metadata)` writes an NPZ artifact containing aligned predicted quality, predicted cost, raw cost, ground-truth outcomes, ordered request/model identities and metadata. `predictions` and `truth` are the `Predictions` and `GroundTruth` types in `orbit_routing.schemas`; matrices have shape requests × models. `load_run(path)` returns these three objects without executing pickles. An arbitrary array-only NPZ is not sufficient.

## Study layout

```text
studies/
  usd12/                  # also energy16, qwen3_usd12, qwen3_energy16
    manifest.json
    queries.parquet
    ground_truth.parquet
    predictions/
      <method>_seed<seed>.npz
    training_inputs/      # required only for training
      manifest.json
      text_features.npz
      model_descriptions.json
      configs/
```

The study manifest identifies methods, seeds, model order, split identities, cost units, physical cost scale, MCR lambda grid, prediction paths and content hashes. Training inputs provide encoder features and per-run configurations; training starts from those features rather than downloading and re-encoding requests. See `orbit_routing/datasets/archive.py` and `orbit_routing/experiments/training.py` for the exact contracts.

The predefined suites expect four studies, seeds 42–46 and the encoder/model-pool identities in `orbit_routing/experiments/suites.json`. MiniLM and Qwen3 share the USD12 pool; energy uses its own 16-model pool. Per-request costs, model order and feature identities must match the associated outcomes.

## Energy labels

`configs/model_pools/llmrouterbench_energy/model_mapping.csv` maps benchmark model IDs to measurement profiles and distinguishes same-model measurements from proxies. `energy_profiles.csv` supplies joules per output token together with the hardware, workload and source revision. The calculation in `orbit_routing/datasets/energy.py` uses:

- `energy_j = completion_tokens * j_per_output_token`
- `carbon_g = energy_j / 3600000 * 400`
- `cost = energy_j / max(energy_j)` over the complete retained dataset, including all splits.

`orbit-eval energy-costs data/studies/energy16/ground_truth.parquet --output outputs/energy_costs` writes the calculated labels and their coefficient hashes. If processing a subset, pass the full dataset's `--scale` to preserve its normalization. These are energy estimates from the declared profiles; proxy matches are not measurements of the target model itself.

## Results

New decisions, tables and allocation files use `MCR`, `ICR` and `ACR`. Study replay writes `<MODE>.parquet` and `<MODE>_allocations.npz`; figures and source tables use `MCR`, `ICR`, `ACR` and `MCR_ICR_ACR` filenames. Per-seed values and mean/sample SD are retained. Each figure has CSV and Excel source data.

## Historical input compatibility

Historical mode keys `P`, `B`, `G` map to `MCR`, `ICR`, `ACR` only at input boundaries. Readers accept version-1 allocation files and historical result tables; plotting writes the new names. The old `orbit-pbg-v1` one-run config maps to `orbit-routing-v2`, including `global_allocation` → `acr_allocation`, `budget_fallback` → `icr_fallback` and `budget_tie_break` → `icr_tie_break`.

The historical study label `orbit-pooled-bg-v1` is read as `orbit-study-v2`, so newly trained study manifests also use current terminology. This changes a label, not the numerical protocol.

The compatibility reader does not rewrite stored inputs or their hashes. Older homepage links restore their corresponding mode. Start a new output directory when changing mode schema; an unfinished older suite cannot be resumed into a mixture of old and new outputs.
