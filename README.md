# ORBIT: Cost-Aware LLM Routing

[Homepage](https://lamda-model-reuse.github.io/Cost-Aware-LLM-Routing/)

## 1. Install

Run from the repository root with Python 3.10 and `curl` on Linux (CPU).

```bash
bash scripts/setup_routing_env.sh
source .venv/bin/activate
```

## 2. Reproduce

The four datasets, frozen encoder features, seeds 42–46 configurations and reference predictions are included in `data/studies/`. No separate data or model download is needed after installing dependencies.

Use output directories that do not already exist.

```bash
./reproduce.sh full data/studies outputs/reproduction
```

Results for MCR, ICR and ACR, including metrics, figures, tables, cost-scaling and runtime measurements, are written to `outputs/reproduction/`.

To retrain from the saved seeds and configurations:

```bash
orbit-eval train-suite --suite full --data data/studies --output outputs/trained
./reproduce.sh full outputs/trained outputs/retrained_evaluation
```

Retraining can introduce floating-point roundoff. The bundled predictions preserve the reference evaluation inputs; runtime measurements depend on the machine.

Energy is calculated as output tokens × joules per token. The model mapping and coefficients are included in `configs/model_pools/llmrouterbench_energy/`; carbon uses 400 gCO₂e/kWh. To regenerate these labels:

```bash
orbit-eval energy-costs data/studies/energy16/ground_truth.parquet --output outputs/energy_costs
```
