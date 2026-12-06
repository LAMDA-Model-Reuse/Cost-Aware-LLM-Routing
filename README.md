<h1 align="center">Three Types of Cost-Aware LLM Routing</h1>

<p align="center">Official implementation and reproduction repository</p>

<p align="center">
  <a href="assets/three-types-of-cost-aware-llm-routing.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper PDF"></a>
  <a href="https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/"><img src="https://img.shields.io/badge/Interactive-Leaderboard-6366f1" alt="Interactive leaderboard"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20license-MIT-yellow" alt="MIT code license"></a>
</p>

<p align="center">
  <strong>Guannan Lai · Gelin Bian · Jun-Peng Jiang · Han-Jia Ye<sup>*</sup></strong>
</p>

<p align="center">
  School of Artificial Intelligence, Nanjing University<br>
  National Key Laboratory for Novel Software Technology, Nanjing University<br>
  <sup>*</sup>Corresponding author: <a href="mailto:yehj@lamda.nju.edu.cn">Han-Jia Ye</a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#study-configurations">Experiments</a> ·
  <a href="docs/reproduction.md">Reproduction Guide</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

We compare three ways to account for inference costs when routing a query to an LLM. Across eight routing methods, the paper finds that similar quality–cost frontiers can hide differences in how well routers respect cost preferences and budgets. The experiments use financial costs and estimated output energy.

<p align="center">
  <img src="assets/fig1.png" width="850" alt="Figure 1: MCR weighs quality gains against additional cost; ICR selects models within individual query budgets; ACR allocates a shared budget across queries.">
</p>

*Figure 1. Three types of cost-aware LLM routing from an economic perspective. The same quality and cost estimates lead to different model selections under different economic objectives.*

The three formulations share query–model quality and cost predictions. Marginal-Cost Routing (MCR) weighs additional quality against additional cost, Individual-Cost Routing (ICR) applies a separate budget to each query, and Aggregate-Cost Routing (ACR) allocates a shared budget across queries. This repository includes the offline evaluation code, frozen predictions, and training inputs. See the [methodology](docs/methodology.md) for the evaluation protocol and Python interfaces.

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
cost-routing-eval evaluate data/studies/energy16/predictions/knn_seed42.npz \
  --config configs/examples/evaluation.json --output outputs/quickstart
```

**5. Output.** `outputs/quickstart/` contains `metrics.csv`, `summary.json`, `operating_points.csv`, `operating_points.parquet`, `assignments.parquet` and `manifest.json`. The example evaluates five operating points for each of MCR, ICR and ACR. It demonstrates the pipeline; full experiments use the grids described below.

## Study Configurations

All four configurations use the bundled LLMRouterBench subsets. Splits, model order, reference predictions and encoder features are fixed; [data details](docs/datasets.md) list formats, sources and energy mappings.

| Configuration | Role | Encoder | Cost target |
| --- | --- | --- | --- |
| `qwen3_usd12` | Main financial-cost experiment (§5.1) | Qwen3 | USD, 12 models |
| `qwen3_energy16` | Estimated energy experiment (§5.7, Appendix D.1) | Qwen3 | Estimated output energy, 16 models |
| `usd12` | Alternative-encoder experiment (Appendix D.2) | MiniLM | USD, 12 models |
| `energy16` | Additional repository experiment and Quick Start example | MiniLM | Estimated output energy, 16 models |

Carbon views convert the energy estimates using a fixed carbon intensity and reuse the same routing decisions. The [companion leaderboard](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/) shows the two Qwen3 studies.

## Routing Formulations

The Quick Start command runs all three modes. In `configs/examples/evaluation.json`, `lambdas` controls MCR and `budgets` controls ICR/ACR.

| Formulation | Objective | Paper-specific metrics | Python entry point |
| --- | --- | --- | --- |
| **MCR** — Marginal-Cost Routing | Maximize predicted quality minus λ × predicted cost per request | PIR | `MCRDecision.solve` |
| **ICR** — Individual-Cost Routing | Maximize predicted quality within each request's budget | IBVR, IBVM, FQR, FSE | `ICRDecision.solve` |
| **ACR** — Aggregate-Cost Routing | Maximize mean predicted quality under a shared budget | AOG, ABV, ABU | `ACRDecision.solve` |

The ACR implementation takes the average budget per query `β = B/N`, where `B` is the total shared budget for a batch of `N` queries. See the [evaluation protocol](docs/methodology.md) for metric definitions and cost units.

## Reproducing Paper Results

The full suite replays the paper experiments and the additional MiniLM energy study using seeds **42–46**.

```bash
bash scripts/setup_routing_env.sh paper
source .venv/bin/activate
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
assets/            # Paper PDF and Figure 1
scripts/           # Environment setup
docs/              # User guides and interactive companion leaderboard
reproduce.sh       # Full experiment entry point
```

## Citation

### Three Types of Cost-Aware LLM Routing

Please cite this paper when using its formulations, evaluation protocol, or experiments.

```bibtex
@misc{lai2026threetypes,
  title  = {Three Types of Cost-Aware LLM Routing},
  author = {Lai, Guannan and Bian, Gelin and Jiang, Jun-Peng and Ye, Han-Jia},
  year   = {2026},
  url    = {https://github.com/LAMDA-Model-Reuse/Cost-Aware-LLM-Routing/blob/main/assets/three-types-of-cost-aware-llm-routing.pdf}
}
```

### ORBIT (Frontiers of Computer Science)

Some predictor implementations were adapted from the separate [ORBIT toolbox](https://github.com/LAMDA-Model-Reuse/ORBIT). Please also cite the [published FCS article](https://doi.org/10.1007/s11704-026-61310-5) when using these implementations.

```bibtex
@article{lai2026orbit,
  title   = {{ORBIT}: An Optimal Routing and Budgeted Inference Toolbox},
  author  = {Lai, Guannan and Hu, Haoran and Ma, Hao-Xuan and Ye, Han-Jia},
  journal = {Frontiers of Computer Science},
  year    = {2026},
  doi     = {10.1007/s11704-026-61310-5},
  url     = {https://doi.org/10.1007/s11704-026-61310-5}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff). When reporting reproduction results, also record the repository commit used.

## License

Code is distributed under [MIT](LICENSE). Bundled benchmark data, encoder-derived features and energy coefficients retain their upstream terms; see [data notices](data/studies/NOTICE.md), including the unresolved license provenance for the pinned ML.ENERGY v3 snapshot.
