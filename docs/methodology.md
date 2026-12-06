# Methodology and evaluation protocol

## Implementation map

`datasets/` loads identity-aligned inputs. `routers/features.py` retrieves frozen query and model-description representations, while `routers/implementations/` supplies the eight prediction models. `routers/training.py` exposes `create_router` and the common training/prediction adapter. `decision/` uses predictions to allocate models; `metrics/` scores those allocations against recorded outcomes. `experiments/` composes these layers and `plotting/` renders the resulting tables.

There is no separate task-decomposition stage in this implementation. The two base modules have distinct roles: `routers/base.py` defines the prediction interface; `routers/implementations/base.py` shares training preparation and cost handling. Runtime input checks in `_validation.py` are part of the library contract.

The Python interface can route a saved prediction directly. Run this from the repository root after the evaluation installation:

```python
from orbit_routing.datasets import load_run
from orbit_routing.decision import MCRDecision, ICRDecision, ACRDecision

predictions, truth, metadata = load_run(
    "data/studies/energy16/predictions/knn_seed42.npz"
)
for rule, parameter in [(MCRDecision(), 1.0),
                        (ICRDecision(), 0.01),
                        (ACRDecision(), 0.01)]:
    decision = rule.solve(predictions, parameter)
    print(decision.mode, decision.status)
```

`Decision.weights` is a requests × models allocation matrix, or `None` for an infeasible allocation. Integer decisions have one selected model per request; fractional ACR uses probabilities. Always inspect `status` and the solver certificate before consuming an allocation. The evaluation CLI also writes allocations to disk and scores them.

To add a predictor, return `schemas.Predictions` with aligned request/model IDs and quality/cost matrices. Preserve raw predicted cost for PIR and cost-scaling analyses. Training implementations can use `create_router`'s registry and injected training data/features; they do not need to implement their own MCR/ICR/ACR rules. See [dataset contracts](datasets.md).

## Numerical protocol

The study suite uses `cost-routing-union-v2` numerical conventions. New artifacts use mode schema 2 with `MCR`, `ICR` and `ACR` labels. The decision rules, cost units and metric definitions are independent of the label schema.

## Inputs and separation

Predictions and outcomes carry the same ordered request and model identities. Predictors estimate quality and cost; routing decisions access predictions; metrics access realized outcomes. Energy/carbon labels are estimates derived from completion counts and documented coefficients, not measurements of individual requests.

Budgets in study artifacts are normalized mean-cost units. Multiply costs and ICR/ACR budgets by `physical_cost_scale` to obtain physical units; divide MCR's λ by that scale. ACR uses a mean budget across the batch, not an unnormalized total budget.

## Prediction metrics

Quality/cost MAE and RMSE cover all request/model pairs. These use the clipped cost predictions supplied to routing. Unclipped predictions are retained for the uniform-alpha PIR definition and cost-rescaling experiment.

## MCR — Marginal-Cost Routing

For each request, maximize predicted `Q − λC`. Break exact ties by lower predicted cost and then model order. True regret is the best true utility minus the selected model's true utility. Oracle Agreement counts membership in the entire set of true maximizers.

- `PIR_lambda` averages true regret over the supplied λ grid with equal weight per point. A logarithmic grid does not imply a uniform density over λ.
- `PIR_alpha`, also reported as `PIR`, integrates regret for `Uα=(1−α)Q−αC′` uniformly over α in [0,1]. `C′=(C−Cmin)/(Cmax−Cmin)` uses one shared true-cost range. Predicted costs use the same transformation without clipping. Quality must lie in [0,1] and the true cost range must be positive.

These definitions use different preference measures and cost transformations. The study MCR grid contains 150 positive, logarithmically spaced λ values derived from quality/cost ratios and hull slopes across methods, seeds and Oracle.

## ICR — Individual-Cost Routing

For each request and budget b, maximize predicted quality among candidates with predicted cost ≤ b. The study protocol breaks quality ties by model order. If no candidate is predicted affordable, it selects the first cheapest predicted model; that fallback can violate the true budget and remains visible in the metrics.

For feasibility metrics, exclude requests with no truly affordable candidate:

- IBVR: fraction of eligible requests whose chosen true cost exceeds b.
- IBVM: mean positive cost excess over eligible requests, including zero excesses.
- FQR: mean quality regret against the best truly affordable model, further restricted to requests whose chosen model is truly affordable. An empty denominator is undefined.
- FSE: fraction of eligible request/model pairs whose predicted and true feasibility disagree.

Plotted mean cost and quality include the entire batch, including fallback requests. `ICRDecision(fallback='infeasible')` instead returns no complete allocation when any request lacks a predicted feasible candidate; this is a separate policy option.

## ACR — Aggregate-Cost Routing

Maximize mean predicted quality subject to a mean predicted cost cap. Integer allocation chooses one model per request; fractional allocation returns a probability distribution for each request. The fractional solver merges per-request upper concave hull upgrades.

The integer scan retains feasible incumbents and a fractional upper bound. It invokes SciPy/HiGHS only when the absolute mean-quality gap exceeds the configured tolerance. The study suite uses `1/N` for MiniLM USD12 and both energy studies, and `8e-5` for Qwen3 USD12. The runtime experiment uses `1/N` for every study. MILP uses a 0.5-second time limit and zero requested relative gap. A time limit alone does not certify an allocation: its retained feasible incumbent must satisfy the absolute tolerance.

- AOG: true fractional-oracle quality minus routed quality, defined only when the actual mean cost satisfies the budget.
- ABV: positive actual mean-cost excess; undefined when no complete allocation exists.
- ABU: actual mean cost divided by the budget, defined for positive budgets and an existing allocation.

Summaries also report common-assigned and common-budget-met subsets. The displayed ACR Oracle curve uses exact integer dynamic programming for scores in {0,0.5,1}. The AOG and Oracle ABU references allow fractional allocation and therefore need not equal the displayed integer curve.

## Shared ICR/ACR budget grid

For each seed, each method's native ICR grid contains its distinct clipped predicted costs. Its native ACR grid contains the distinct predicted batch mean costs of those ICR allocations. Union each grid across methods, combine the two unions, then choose `min(ICR_count, ACR_count)` evenly spaced sorted ranks including endpoints. ICR and ACR use the same sampled grid and equal point weights.

## Frontier and uncertainty

Within each seed and mode, the AUC interval spans all realized costs observed across the eight predictors and Oracle. Below a method's first point, quality is zero as a coverage penalty; above its last point, quality stays at the endpoint. The first-point jump has zero area.

`nAUC` first averages qualities at identical costs, takes their cumulative maximum, integrates the right-continuous step function and divides by interval width. `connected_AUC` integrates the piecewise-linear observed curve with the same boundary extensions. `frontier_nAUC` pools the highest quality at duplicate costs; full raw-cost rescaling uses that maximum-pooling convention.

Integrate each seed separately, then report seed mean and sample SD. Do not substitute the area under a mean curve. Plots first average identical costs within a seed, then use normalized cost bins of width 0.0001 and equal weight per available seed. Missing bins are not zero observations; sample SD requires at least two seeds. Each figure includes its coordinates and per-seed metric values.

The test split and true Oracle are fixed across training seeds. Oracle summaries can still vary because the shared grids and realized-cost intervals depend on each seed's predicted costs. This is grid variation, not fitted-Oracle uncertainty.

## Runtime

Timing starts from in-memory float64 predictions and fixed parameter grids. It includes preprocessing, scanning/solving and complete C-contiguous float64 allocation writes. It excludes grid construction, prediction, metrics and disk I/O. All three modes use equal point counts; ICR and ACR share budgets. One warm-up precedes all six mode-order permutations, with one CPU affinity and one numerical-library thread. Summaries aggregate training seeds rather than treating timing repetitions as independent fits.

The default `common_feasible` domain spans shared-grid budgets from the largest minimum feasible mean cost to the largest quality-saturation cost across methods. All methods can allocate, although some may already be saturated. `common_active` restricts the domain to the intersection of active intervals and fails if too few points remain. Keep results from different timing domains separate. Times recorded during metric replay are diagnostics, not this controlled runtime measurement.

## Encoders and cost units

MiniLM and Qwen3 use the same USD12 candidate pool, ordered splits and outcomes. Energy has a separate 16-model pool shared by the two encoders. Their budget grids are still generated separately from predictions. MiniLM's original upstream revision is not recorded; its supplied frozen features define the reproducible training input. Qwen3 retains its specified revision and token-length-weighted chunk aggregation for overlength USD12 prompts.

Carbon reuses the energy-normalized predictions and routing decisions with a uniform conversion of 400 gCO₂e/kWh (joules divided by 9,000). This adds no training runs. Carbon runtime is measured separately when requested by the suite.
