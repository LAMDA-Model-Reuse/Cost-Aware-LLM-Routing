# Versioned evaluation protocols

`orbit-union-v2` is the current paper protocol; `orbit-pooled-bg-v1` is retired for paper reporting. The reusable one-point API also exposes fractional G and strict B infeasibility handling; changing those options defines a different evaluation protocol.

## Inputs and separation

Every artifact identifies the ordered query IDs and model IDs. Prediction matrices contain estimated quality and cost; outcome matrices contain benchmark quality and the selected cost labels. The energy/carbon labels are resource estimates derived from completion counts and documented coefficients, not measurements of individual benchmark requests. Router training, decision making, and metric computation have separate interfaces.

P and B choose a model per request. G can return a probability matrix whose rows sum to one, or an integer one-hot matrix. Budgets are in normalized mean cost units in the saved numerical protocols. Multiply costs and B/G budgets by the recorded `physical_cost_scale` to obtain the physical unit. Divide P's λ by that same scale to express utility in physical cost units.

## Prediction metrics

Quality/cost MAE is the mean absolute error over all N×M request/model pairs. RMSE is the square root of mean squared error. These use the clipped cost predictions passed to the decision layer. Raw, unclipped predictions are preserved separately for the historical preference-rescaling experiment.

## P: preference routing

Choose a maximizer of predicted `Q − λC`; break exact ties by lower predicted cost and then model order. True regret is the average difference between the highest true utility and the selected model's true utility. Oracle Agreement counts membership in the entire true maximizing set, not agreement with one arbitrarily chosen tied model.

The two preference integrals are deliberately distinct:

* `PIR_lambda` is the arithmetic mean of true utility regret over the explicitly supplied λ grid. Its probability distribution assigns equal mass to each grid point; a log-spaced grid therefore does not represent a uniform density in λ.
* `PIR_alpha`/historical `PIR` exactly integrates regret for `Uα=(1−α)Q−αC′` with uniform α in [0,1]. `C′=(C−Cmin)/(Cmax−Cmin)` uses one shared range from true test costs. Predicted costs use the same transformation, without clipping. It requires quality in [0,1] and a positive true cost range.

These differ in preference distribution, utility scaling, and prediction clipping. They must not be substituted for each other or silently given the same formula. P's archived grid has 150 logarithmically spaced positive λ values chosen from quality/cost ratios and hull slopes across all methods/seeds and the Oracle.

## B: request budgets

Maximize predicted quality among candidates whose predicted cost is ≤ B. The archived full-batch protocol breaks quality ties by model order and falls back to the first cheapest predicted model if no candidate is predicted affordable. A fallback can violate the actual budget and remains visible in evaluation.

For B metrics, exclude requests that have no truly affordable candidate. Within the remaining requests:

* BVR is the fraction whose selected true cost exceeds B.
* BVM is the mean positive cost excess, including zero excesses.
* FQR is the mean quality regret against the best truly affordable model, restricted further to requests whose selected model is truly affordable. An empty denominator is undefined.
* FSE is the fraction of request/model pairs for which predicted and true budget feasibility disagree.

Plotted mean cost and quality cover the entire batch, including fallback requests; this is a different denominator from B's feasibility-conditioned diagnostics. The strict `BudgetDecision(fallback='infeasible')` option returns no full allocation when any request has no predicted feasible candidate; the archived study does not use it.

## G: mean-budget allocation

Maximize mean predicted quality with a mean predicted cost cap and exactly one model per request (integer) or a probability distribution per request (fractional). The fractional solution is obtained from per-request upper concave hull upgrades. The dense integer scan retains feasible integer incumbents and uses a fractional upper bound; it invokes SciPy/HiGHS only when the gap exceeds the configured absolute tolerance. The paper suite uses `1/N` for MiniLM USD12 and both energy16 studies, and preserves `8e-5` for Qwen USD12. The controlled timing experiment uses `1/N` for all studies. The fallback MILP has a 0.5-second time limit and zero requested relative MIP gap. A time limit is not itself a certificate: the retained incumbent must still satisfy the absolute mean-quality bound.

* GOG is true fractional-oracle mean quality minus actual routed mean quality, defined only when the actual mean cost satisfies B.
* GBV is positive actual mean cost excess. It is undefined when no full allocation exists.
* BU is actual mean cost divided by B, defined for B>0 and an existing allocation.

The summary also reports common-assigned and common-budget-met subsets to expose differences in missing-point coverage. The displayed G Oracle curve uses exact integer dynamic programming for benchmark scores in {0,0.5,1}; the GOG reference allows randomization. Oracle BU in the historical table follows the fractional reference, not the displayed integer curve.

## Shared B/G budget grid

For each seed, form each method's native B grid from all distinct clipped predicted costs. Its native G grid is the distinct full-batch predicted mean costs of the resulting B allocations. Union B across methods and union G across methods, combine those two unions, and choose `min(len(B_union),len(G_union))` evenly spaced sorted ranks including endpoints. This is a sample from the mixed union, not an intersection. B and G use exactly the same sampled grid for all methods within that seed, with equal point weights.

## Frontier and uncertainty

Within each seed/scenario, use the smallest interval containing all observed realized costs of the eight routers **and Oracle**. This union-domain rule is explicit and versioned; it replaces the old intersection. Below a method's first point, quality is zero as a coverage penalty, not as an observed measurement. Above its last point, quality is held at the endpoint. A jump at the first point has zero area; do not interpolate a fictitious left-hand ramp.

The primary `nAUC` first averages qualities at identical realized costs, takes the cumulative maximum, integrates the right-continuous step function, and divides by the common interval width. `connected_AUC` integrates the piecewise-linear observed line with the same zero-left/endpoint-right rule. `frontier_nAUC` additionally exposes maximum-quality duplicate pooling; the full raw-prediction rescaling experiment uses that maximum-pooling rule. All operate on the same quality scale. A declining line's endpoint and a frontier's best endpoint may differ.

Every seed is integrated separately. Five-seed means and sample SD are then calculated; the area under the mean plotted curve is not substituted. Coverage fractions and integration endpoints are retained. AUC windows can differ across encoders; the approved report includes an additional fixed-window sensitivity table. Missing observations are not imputed into the displayed curves. PIR uses a preference distribution, independently of these curve integration domains.

Plots first pool equal costs within a seed, average observations in normalized cost bins of width 0.0001, then weight each available seed equally. Sample SD uses ddof=1 and requires at least two seeds. Missing bins are not zero-valued observations. Scalar metric tables aggregate the five individual seed values, retaining each value and its defined-point count.

The test split and true Oracle are fixed across seeds. Oracle BU, binned values, and integrated areas can nevertheless vary because each training seed produces a different shared budget grid and common realized-cost interval. Such variation is a property of the evaluation grids/bounds, not uncertainty from fitting an Oracle model.

## Runtime protocol

Runtime starts from in-memory float64 predictions and already chosen grids. It includes fresh preprocessing, scanning/solving, and writing complete C-contiguous float64 N×M one-hot allocations for every point. It excludes grid construction, prediction, metric calculation, correctness checks, and disk I/O. P/B/G use equal point counts; B/G use the same budgets. One warm-up is followed by all six scenario order permutations, with one CPU affinity and one numerical-library thread. Report time per point and aggregate over seeds; hardware, versions, raw repetitions, and exact grids are recorded. Times for compact-recipe construction in replay outputs are diagnostics and must not be used as this controlled runtime comparison.

The default timing domain is `common_feasible`: sample shared-pool budgets above every method's minimum feasible mean cost and through the largest method-specific quality-saturation cost. All methods can produce a full allocation; some are already saturated. `budget_coverage.csv` reports active/saturated point counts per method and seed. The stricter `--budget-domain common_active` reproduces the earlier intersection-of-active-intervals design where it exists. It fails explicitly when that intersection is empty. This occurs for the preserved USD seed 44: GraphRouter saturates around 0.00459647 while MIRT requires at least 0.00846971. Silently dropping this seed, changing point counts only for it, or claiming all methods remain active would distort the experiment. Timing results from these two domains must retain their domain labels and must not be pooled into one mean.

## Encoder and study identity

The evaluation protocol is identical for MiniLM and Qwen3. Encoder identity belongs to the prediction/training artifact, not to the decision rule. The two energy16 groups have identical ordered requests, models, splits and outcome labels. Their shared B/G grids are generated separately from each encoder's saved predictions; comparisons of scalar metrics retain the resulting grid coverage and cost-interval information.

MiniLM USD12 and Qwen3 USD12 use the same original 12-model pool, ordered splits, quality/cost labels and router hyperparameters. The 16-model pool belongs to energy/carbon. Encoder dimension and text coverage differ: MiniLM retains its original truncation, whereas Qwen's 71 overlength USD12 prompts use token-length-weighted chunk aggregation. MiniLM's upstream revision was not recorded; archived features define the reproducible training boundary.

Both encoders' carbon views use the same energy-normalized predictions, budgets and assignments: multiplying physical energy costs by a uniform positive factor leaves normalized costs unchanged. Source-data manifests record the original energy evaluation hash and conversion factor. No additional training run is counted; carbon routing runtime is independently measured.
