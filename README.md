<h1 align="center">ORBIT</h1>

<h3 align="center">Three Types of Cost-Aware LLM Routing</h3>

<p align="center">
  <a href="assets/three-types-of-cost-aware-llm-routing.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper PDF"></a>
  <a href="https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/"><img src="https://img.shields.io/badge/Interactive-Leaderboard-6366f1" alt="Interactive leaderboard"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT License"></a>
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
  [<a href="assets/three-types-of-cost-aware-llm-routing.pdf">Paper</a>]
  [<a href="https://github.com/LAMDA-Model-Reuse/Cost-Aware-LLM-Routing">Code</a>]
  [<a href="https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/">Leaderboard</a>]
  [<a href="docs/reproduction.md">Reproduction Guide</a>]
</p>

## Overview

LLM routing selects a suitable model for each query to achieve comparable or better response quality with fewer resources, without modifying model parameters. Existing cost-aware routing methods often address different economic needs but are described in similar terms and evaluated using similar metrics, making fair comparisons difficult.

**Three Types of Cost-Aware LLM Routing** distinguishes three fundamental routing problems according to how inference resources are valued, constrained, and allocated: **Marginal-Cost Routing (MCR)**, **Individual-Cost Routing (ICR)**, and **Aggregate-Cost Routing (ACR)**. The paper establishes a unified evaluation framework covering prediction accuracy, quality–cost trade-offs, and metrics tailored to each routing type. Experiments with eight routing methods using financial costs and estimated energy consumption show that similar quality–cost frontiers can conceal substantial differences in how well methods meet specific cost objectives.

ORBIT provides the implementation and reproduction artifacts for this study.

## Method

<p align="center">
  <img src="assets/fig1.png" width="1000" alt="Figure 1: MCR weighs quality gains against additional cost; ICR selects models within individual query budgets; ACR allocates a shared budget across queries.">
</p>

*Figure 1. Three types of cost-aware LLM routing from an economic perspective. The same quality and cost estimates lead to different model selections under different economic objectives.*

A predictor estimates response quality and inference cost for each query–model pair. The routing rule then translates these estimates into model selections:

- **MCR** weighs a quality improvement against its additional cost, maximizing predicted quality minus a cost penalty, `Q − λC`.
- **ICR** selects the model with the highest predicted quality within each query's individual budget.
- **ACR** allocates a shared budget across queries to maximize overall predicted response quality.

In Fig. 1, the two candidate models cost 1 and 3. With `λ = 0.10`, MCR selects the larger model for the second and third queries. With individual budgets `(3, 1, 1)`, ICR selects it only for the first query. With a total budget of 5, ACR assigns it to the third query, where the quality gain is largest.

The paper makes three contributions:

1. **An economic formulation of cost-aware routing.** It identifies three fundamental routing types and clarifies the distinct problems addressed by existing methods.
2. **A unified evaluation framework.** It introduces metrics tailored to the three types and systematically compares eight routing methods using financial costs and estimated energy consumption.
3. **Theoretical analysis.** It characterizes optimization properties and mathematical relationships, establishes conditions under which the routing types are equivalent, and analyzes how prediction errors affect decisions.

The implementation separates quality/cost prediction, routing decisions, and outcome evaluation. MCR, ICR, and ACR consume the same predictions; recorded outcomes are used only for evaluation. See [methodology](docs/methodology.md) for the objectives, metrics, and Python interfaces.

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
assets/            # Paper PDF and Figure 1
scripts/           # Environment setup
docs/              # User guides and the original static homepage
reproduce.sh       # Full experiment entry point
```

## Citation

If you use this work, please cite the paper:

```bibtex
@misc{lai2026threetypes,
  title  = {Three Types of Cost-Aware LLM Routing},
  author = {Lai, Guannan and Bian, Gelin and Jiang, Jun-Peng and Ye, Han-Jia},
  year   = {2026},
  url    = {https://github.com/LAMDA-Model-Reuse/Cost-Aware-LLM-Routing/blob/main/assets/three-types-of-cost-aware-llm-routing.pdf}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff). When reporting reproduction results, also record the repository commit used.

## License

Code is distributed under [MIT](LICENSE). Bundled benchmark data, encoder-derived features and energy coefficients retain their upstream terms; see [data notices](data/studies/NOTICE.md), including the unresolved license provenance for the pinned ML.ENERGY v3 snapshot.
