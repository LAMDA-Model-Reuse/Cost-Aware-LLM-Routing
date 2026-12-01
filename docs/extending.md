# Add a predictor, encoder or benchmark

Keep the three layers independent:

1. A predictor returns `Predictions(quality, cost, query_ids, model_ids, raw_cost=...)`.
   Matrices have shape requests × candidate models. `cost` is the value supplied
   to decisions; retain `raw_cost` separately when clipping or calibrating costs.
   Training must not inspect test outcomes. The eight adapters in
   `orbit_routing/routers/training.py` demonstrate frozen-feature injection.
2. `PreferenceDecision`, `BudgetDecision` and `GlobalDecision` consume only
   predictions and the preference/budget parameter. They return `Decision` with
   the same identities, allocation weights or an explicit infeasible status,
   and any solver certificate. Budget units and mean-versus-total conventions
   must be declared in the dataset metadata.
3. `score_decision` consumes the decision and aligned `GroundTruth`. Select the
   metric's eligible requests and missing-value behavior explicitly. Choose an
   AUC integration domain and endpoint rule before comparing methods; do not
   silently borrow ranges or normalize each method independently.

For example, route an aligned saved prediction batch and score its outcomes:

```python
from orbit_routing.datasets import load_run
from orbit_routing.decision import GlobalDecision
from orbit_routing.metrics import score_decision

predictions, truth, metadata = load_run("predictions.npz")
decision = GlobalDecision(allocation="integer").solve(predictions, 0.02)
metrics = score_decision(decision, truth, predictions=predictions)
```

Saved sweep allocations can be decoded without solving the decisions again:

```python
from orbit_routing.decision.sweeps import AllocationSweep

plan = AllocationSweep.load("G_allocations.npz")
weights = plan.weights(100)  # Complete N × M matrix; None if infeasible.
```

`datasets.save_run` writes safe NPZ artifacts (no pickle), and `load_run` checks
identities and shapes. Portable studies also retain train/validation/test IDs,
source provenance, costs in normalized and physical units, configurations and
hashes. The paper migration helper is intentionally restricted to trusted local
historical caches. It is not a public arbitrary-pickle loader.

The general decision APIs accept continuous quality scores. The paper suite's
**exact integer Oracle curve** uses a specialized dynamic program for the
LLMRouterBench score lattice {0, 0.5, 1}. Do not use that reference unmodified for
a new continuous-score benchmark; configure an appropriate certified reference
and document the change. Fractional G and the general integer solver remain
separate interfaces.

For a new encoder, record the model revision and file hashes, feature dimension,
tokenizer, pooling, normalization, numerical precision, truncation/chunking rule,
hardware and coverage audit. Keep the split and model pool fixed for an encoder
comparison. Save the resulting features so review-time retraining does not
depend on model downloads or changing provider APIs. Do not append exploratory
studies to `suites.json`'s frozen paper suites; create a separately named plan.

Run the core mathematical tests and a small synthetic end-to-end replay before
running the full benchmark. Synthetic checks are validation fixtures, not paper
results. Cite each adapted predictor and retain its upstream license/notice.
