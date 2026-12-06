# Reproducing experiments

For the first run, use the single-prediction [Quick Start](../README.md#quick-start). The commands below cover the complete experiment inputs and use new output directories, relative to the repository root. Install the `paper` profile and activate `.venv` as described in [installation](installation.md).

## Fixed inputs and configuration

The four directories in `data/studies/` contain eight predictors × seeds **42, 43, 44, 45, 46**: `CarrotRouter`, `mlp`, `knn`, `GraphRouter`, `SaveRouter`, `UniRoute`, `EmbedLLM` and `MIRT`. An ideal-information Oracle is evaluated separately and is not a trained predictor.

- `orbit_routing/experiments/suites.json`: installed experiment selection, encoder/model identities, integer tolerances and carbon views.
- `data/studies/<configuration>/manifest.json`: fixed model/split order, seed coverage, reference prediction hashes, cost units and MCR grid.
- `data/studies/<configuration>/training_inputs/configs/`: exact per-method, per-seed training settings.
- `configs/model_pools/`: candidate pools and energy measurement mappings.
- `configs/examples/evaluation.json`: the small illustrative grid used by Quick Start, not the full experiment grid.

All experiments use the bundled data. Replay reads reference predictions; training starts from frozen encoder features. MCR, ICR and ACR share the same prediction inputs. See [methodology](methodology.md) for the fixed metrics, grids, feasibility rules and solver tolerances.

## Main results and predictor baselines

Preview the task plan, then run all evaluations and analyses:

```bash
cost-routing-eval reproduce --suite full --plan
./reproduce.sh full data/studies outputs/reproduction
```

The full plan contains 31 tasks, including the four main evaluations, predictor/Oracle comparisons, cost-rescaling analyses, runtime measurements, figures and tables. No additional baseline training is required for reference replay.

| Output within `outputs/reproduction/` | Contents |
| --- | --- |
| `usd12/`, `energy16/`, `qwen3_usd12/`, `qwen3_energy16/` | `metrics_by_seed.csv`, `metrics_mean_std.csv`, `areas_by_seed.csv`, per-seed curves and allocations |
| `<configuration>_rescaling/` | Raw-cost scaling intervention and per-seed metrics |
| `<configuration>_timing/`, `carbon16_timing/`, `qwen3_carbon16_timing/` | Repeats, per-seed timings and mean/SD tables |
| `source_data/` | Figure PNG/PDF files plus CSV/XLSX source tables, including carbon views |
| `tables/` | CSV/XLSX paper tables and `report.html` |
| `reproduction.json` | Task status, input identities and completed-output hashes |

The CLI's `quick` selection still evaluates all four configurations and all five seeds; it skips rescaling and timing only. Use the README example for a small first run.

An interrupted full run can continue from intact completed outputs:

```bash
cost-routing-eval reproduce --suite full --data data/studies \
  --output outputs/reproduction --resume
```

Resume requires the same inputs, task configuration, and result schema, and validates completed artifact hashes. Start a new output directory for a run created before the paper metric names were adopted. Existing result tables can still be plotted.

## Encoder comparison and additional analyses

The `minilm` and `qwen3` selections in `suites.json` each run both cost targets with all eight predictors and seeds 42–46. They provide the encoder comparison; they are not a separate held-out-domain generalization protocol.

```bash
./reproduce.sh minilm data/studies outputs/minilm
./reproduce.sh qwen3 data/studies outputs/qwen3
```

The supported intervention rescales raw cost predictions by 0.25, 0.5, 1, 2 and 4; runtime analysis compares equal-point MCR/ICR/ACR sweeps. Both are already included in `full`. No other ablation or generalization experiment is claimed here. To run these components separately for Energy16:

```bash
cost-routing-eval replay-study data/studies/energy16 --output outputs/energy16
cost-routing-eval rescale data/studies/energy16 --output outputs/energy16_rescaling
cost-routing-eval benchmark data/studies/energy16 --evaluation outputs/energy16 \
  --output outputs/energy16_timing
cost-routing-eval plot outputs/energy16 --output outputs/energy16_figures
```

These commands read `energy16/manifest.json`. Standalone replay uses the default `1/N` integer tolerance. For standalone Qwen3 USD12 replay, supply `--integer-tolerance 0.00008`; the packaged experiment selections supply this automatically. Plotting consumes study/analysis outputs, not the one-run Quick Start output.

## Retraining from the saved seeds

Install the training dependencies, then regenerate predictions for the complete experiment:

```bash
bash scripts/setup_routing_env.sh train
cost-routing-eval train-suite --suite full --data data/studies --output outputs/trained
./reproduce.sh full outputs/trained outputs/retrained_evaluation
```

Training uses each collection's frozen feature archive, model descriptions and exact per-seed configurations. `outputs/trained/` contains four new prediction collections and `training.json`; the following evaluation uses the same protocol as reference replay.

For a small training example with the original `mlp_seed42.json` configuration:

```bash
cost-routing-eval train-study data/studies/energy16 --methods mlp --seeds 42 \
  --output outputs/trained_mlp
cost-routing-eval evaluate outputs/trained_mlp/predictions/mlp_seed42.npz \
  --config configs/examples/evaluation.json --output outputs/trained_mlp_evaluation
```

The full experiment command requires all five seeds and all four collections. A filtered training example should be evaluated with `evaluate` as above. Retraining can differ at floating-point precision across environments; recorded runtime also varies by machine and load. Use the bundled predictions when comparing the fixed reference evaluation inputs.

## Energy and carbon labels

Regenerate Energy16 labels from the included completion counts and mapping tables:

```bash
cost-routing-eval energy-costs data/studies/energy16/ground_truth.parquet \
  --output outputs/energy_costs
```

This produces `costs.parquet` and a provenance `manifest.json`. Energy is output tokens × joules per output token; carbon uses 400 gCO₂e/kWh. Same-model measurements and proxy mappings remain distinguished. Carbon views reuse the energy decisions with a unit conversion, without additional predictor training. See [datasets](datasets.md) for normalization and source limitations.
