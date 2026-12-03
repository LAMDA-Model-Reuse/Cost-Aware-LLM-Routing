# Cost-Aware LLM Routing

ORBIT is a research framework for evaluating LLM routing under quality and cost constraints.
[Homepage](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/) · [Reproduction guide](docs/reproduction.md)

## Overview

LLMs differ in answer quality, monetary cost and energy use. ORBIT separates quality/cost prediction from model selection and outcome evaluation, so predictors can be compared under the same routing rules. It provides three decision modes, eight predictors, and fixed benchmark inputs for two encoder representations.

## Method Overview

Request features and model representations feed a predictor that estimates quality and cost for each candidate. MCR, ICR or ACR then selects models from those predictions; recorded outcomes are used only for evaluation. See [methodology](docs/methodology.md) for the objectives, metrics and Python interfaces.

## Quick Start

**1. Clone.**

```bash
git clone https://github.com/LAMDA-Model-Reuse/Cost-Aware-LLM-Routing.git
cd Cost-Aware-LLM-Routing
```

**2. Install.** Use Python 3.10, Bash and `curl` on Linux. The evaluation profile installs only the dependencies needed for this example.

```bash
bash scripts/setup_routing_env.sh eval
source .venv/bin/activate
```

**3. Data.** The required benchmark inputs are already in `data/studies/`. This example uses the saved kNN predictions for `energy16`, seed 42, with 1,759 test requests and 16 candidate models. No model download or API key is needed.

**4. Run.** From the repository root, choose an output directory that does not already exist:

```bash
orbit-eval evaluate data/studies/energy16/predictions/knn_seed42.npz \
  --config configs/examples/evaluation.json --output outputs/quickstart
```

**5. Output.** `outputs/quickstart/` contains `metrics.csv`, `summary.json`, `operating_points.csv`, `operating_points.parquet`, `assignments.parquet` and `manifest.json`. The example evaluates five operating points for each of MCR, ICR and ACR. It demonstrates the pipeline; full experiments use the grids described below.

## Supported Benchmarks

All four configurations use the bundled LLMRouterBench subsets. Splits, model order, reference predictions and encoder features are fixed; [data details](docs/datasets.md) list formats, sources and energy mappings.

| Configuration | Task type | Data source / encoder | Evaluation |
| --- | --- | --- | --- |
| `usd12` | QA, reasoning, coding, agent tasks | LLMRouterBench / MiniLM | 12 models; quality–USD cost |
| `energy16` | QA, reasoning, coding | LLMRouterBench / MiniLM | 16 models; quality–energy/carbon |
| `qwen3_usd12` | Same USD12 tasks | LLMRouterBench / Qwen3 | 12 models; quality–USD cost |
| `qwen3_energy16` | Same Energy16 tasks | LLMRouterBench / Qwen3 | 16 models; quality–energy/carbon |

## Routing Methods

The Quick Start command runs all three modes. In `configs/examples/evaluation.json`, `lambdas` controls MCR and `budgets` controls ICR/ACR.

| Mode | Objective | Python entry point |
| --- | --- | --- |
| **MCR** — Marginal-Cost Routing | Maximize predicted quality minus λ × predicted cost per request | `MCRDecision.solve` |
| **ICR** — Individual-Cost Routing | Maximize predicted quality within each request's budget | `ICRDecision.solve` |
| **ACR** — Aggregate-Cost Routing | Maximize mean predicted quality under a batch mean-cost budget | `ACRDecision.solve` |

## Reproducing Paper Results

Install plotting dependencies, then evaluate all four configurations using seeds **42–46**:

```bash
bash scripts/setup_routing_env.sh paper
./reproduce.sh full data/studies outputs/reproduction
```

This generates evaluations, figures with source tables, cost-rescaling analyses and runtime measurements. The [reproduction guide](docs/reproduction.md) identifies the configurations, outputs, eight predictor baselines, encoder comparison and optional retraining commands. Reference-prediction replay uses fixed numerical inputs; retraining may introduce floating-point differences, and timing depends on hardware.

## Repository Structure

```text
orbit_routing/
  datasets/        # Data loading and energy labels
  routers/         # Predictors, training adapters and frozen features
  decision/        # MCR, ICR and ACR
  metrics/         # Outcome evaluation
  experiments/     # Experiment orchestration and packaged configuration
  plotting/        # Figures and tables
configs/           # Example evaluation and model/energy mappings
data/studies/      # Self-contained reproduction inputs and training configs
scripts/           # Environment setup
docs/              # User guides and the original static homepage
reproduce.sh       # Full experiment entry point
```

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software and record the commit used. No paper citation is supplied in this repository.

## License

Code is distributed under [MIT](LICENSE). Bundled benchmark data, encoder-derived features and energy coefficients retain their upstream terms; see [data notices](data/studies/NOTICE.md), including the unresolved license provenance for the pinned ML.ENERGY v3 snapshot.
