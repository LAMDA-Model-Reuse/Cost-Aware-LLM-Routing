# ORBIT: LLM Routing Evaluation

ORBIT separates **quality/cost prediction**, **routing decisions**, and **outcome evaluation** so routers can be compared under the same constraints.

**[Interactive leaderboard](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/?target=cost&mode=P&point=66&sort=utility&direction=desc)** · Compare routing methods across cost, energy and carbon targets.

| Scenario | Decision | Metrics |
|---|---|---|
| Marginal-Cost Routing (MCR) | Maximize predicted quality − λ × cost | PIR, Oracle Agreement |
| Individual-Cost Routing (ICR) | Select a model within each request's budget | BVR, BVM, FQR, FSE |
| Aggregate-Cost Routing (ACR) | Allocate models under a mean cost limit | GOG, GBV, BU |

Saved results, CLI output and leaderboard URLs retain the keys **P / B / G** for **MCR / ICR / ACR**, respectively.

The paper suite uses **`orbit-union-v2`**: MiniLM and Qwen3 embeddings, USD12 and energy16 model pools, and seeds **42–46**. Eight predictors—CarrotRouter, MLP, kNN, GraphRouter, SaveRouter, UniRoute, EmbedLLM and MIRT—produce **160 runs**, evaluated alongside an Oracle. Carbon is derived from energy at 400 gCO₂e/kWh.

## Quick start

Python 3.10+. Evaluation requires no PyTorch, encoder download or model API.

```bash
python3 -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -c constraints.txt '.[paper]'
orbit-eval demo --output results/reproduced/demo
```

The demo uses synthetic data. `constraints.txt` pins the verified Python 3.10/Linux x86_64 CPU environment; omit `-c constraints.txt` for compatible versions on other platforms. Dependency groups are defined in [pyproject.toml](pyproject.toml).

## Reproduce results

Place the separate data assets at `results/frozen/portable_studies/<study>/manifest.json`. See the [artifact guide](results/README.md) for availability and layout, and the [catalog](results/catalog.json) for input hashes.

```bash
# Inspect the full plan without loading data.
orbit-eval reproduce --suite full --plan

# Replay all four studies from saved predictions.
orbit-eval reproduce --suite quick \
  --data results/frozen/portable_studies --output results/reproduced/quick
```

`quick` produces MCR/ICR/ACR metrics, figures and tables. Use `full` to add cost-rescaling experiments and controlled runtime measurements, or `minilm` / `qwen3` to select one encoder. Outputs include lossless assignments, per-seed statistics, CSV/Excel figure data and provenance hashes.

Use a new output directory for each run; add `--resume` to continue an interrupted run after its completed outputs pass hash checks. `./reproduce.sh full DATA OUTPUT` wraps the same CLI.

## Retrain from frozen features

Add the training dependencies, then evaluate the newly trained predictions:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints.txt '.[paper,train]'
orbit-eval train-suite --suite full \
  --data results/frozen/portable_studies --output results/reproduced/retrained
orbit-eval reproduce --suite quick \
  --data results/reproduced/retrained --output results/reproduced/retrained_eval
```

Retraining uses archived configurations, splits and encoder features. Reproducibility starts from these frozen features. For a focused check, `train-study` accepts `--methods` and `--seeds`; runtime measurements vary with hardware and load.

## Documentation and checks

```bash
python -m unittest discover -s tests/evaluation -v
```

| Guide | Contents |
|---|---|
| [中文复现说明](docs/reproducibility_zh.md) | Setup, replay, retraining and real-data verification commands |
| [Evaluation protocol](docs/framework_protocols.md) | Metric definitions, union AUC, seed aggregation and solver tolerances |
| [Extension guide](docs/extending.md) | Predictor, decision and metric APIs; adding methods and datasets |
| [Test map](tests/README.md) · [Entrypoint map](scripts/README.md) | Evaluation, training and compatibility checks; auxiliary tools |
| [General toolbox](docs/legacy_usage.md) | Original routers, benchmark adapters and `main.py` usage |
| [Code and data availability](docs/code_data_availability.md) | Artifact terms, verification and release preparation |

ORBIT code is [MIT licensed](LICENSE). Data and third-party components retain their [upstream terms](docs/third_party_provenance.json). Cite the version used with [CITATION.cff](CITATION.cff).
