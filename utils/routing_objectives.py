"""P/B/G decisions on fixed query-by-model prediction matrices.

G solves the empirical *randomized* policy problem exactly by merging the
segments of each query's upper concave quality/cost hull. It uses predictions
only; realized outcomes are accessed only when scoring the resulting policy.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import numpy as np
from orbit_routing._validation import matrices, one_hot
from orbit_routing.decision.fractional import (
    preference_choices, preference_policy, budget_policy, GlobalAllocator,
)


def prediction_errors(prediction, truth):
    delta = np.asarray(prediction) - np.asarray(truth)
    return {
        "mae": float(np.abs(delta).mean()),
        "rmse": float(np.sqrt(np.square(delta).mean())),
        "bias": float(delta.mean()),
        "per_model_mae": np.abs(delta).mean(axis=0).tolist(),
        "per_model_rmse": np.sqrt(np.square(delta).mean(axis=0)).tolist(),
    }


def score_policy(weights, quality, cost, mode, parameter):
    if weights is None:
        return {"status": "infeasible", "performance": None, "cost": None}
    row_q = (weights * quality).sum(axis=1)
    row_c = (weights * cost).sum(axis=1)
    result = {"status": "ok", "performance": float(row_q.mean()), "cost": float(row_c.mean())}
    if mode == "P":
        result["utility"] = float((row_q - parameter * row_c).mean())
    elif mode == "B":
        result["budget_violation_rate"] = float((row_c > parameter + 1e-10).mean())
        result["mean_budget_excess"] = float(np.maximum(row_c - parameter, 0).mean())
    else:
        result["budget_excess"] = float(max(0, row_c.mean() - parameter))
    return result


def evaluate_objectives(perf_pred, cost_pred, quality, cost, config):
    """Evaluate shared grids, oracle, and optional quality/cost error ablations.

    Infeasible policies have null outcomes and must not enter rankings. G is a
    transductive batch allocation; it does not fit a multiplier on test labels.
    """
    q, c = matrices(quality, cost)
    qp, cp = matrices(perf_pred, cost_pred)
    if q.shape != qp.shape:
        raise ValueError("Predictions and held-out outcomes must align.")
    modes = config.get("modes", ["P", "B", "G"])
    if not modes or set(modes) - {"P", "B", "G"}:
        raise ValueError("evaluation.modes must contain P, B, and/or G.")
    variants = {"predicted": (qp, cp), "oracle": (q, c)}
    if config.get("ablations", True):
        variants.update(quality_error_only=(qp, c), cost_error_only=(q, cp))
    report = {
        "protocol": {"G": "offline_batch_randomized_expected_cost", "B": "strict_no_fallback",
                     "cost_units": "ORBIT benchmark effective cost", "grids": config},
        "prediction_errors": {"quality": prediction_errors(qp, q), "cost": prediction_errors(cp, c)},
        "results": [],
    }
    for variant, (vq, vc) in variants.items():
        allocator = GlobalAllocator(vq, vc) if "G" in modes else None
        for mode in modes:
            key = "lambdas" if mode == "P" else "budgets"
            if key not in config or not config[key]:
                raise ValueError(f"Provide a shared nonempty evaluation.{key} grid.")
            for value in config[key]:
                value = float(value)
                infeasible_rate = 0.0
                if mode == "P":
                    weights = preference_policy(vq, vc, value)
                elif mode == "B":
                    weights, infeasible_rate = budget_policy(vq, vc, value)
                else:
                    weights = allocator.policy(value)
                record = {"variant": variant, "mode": mode, "parameter": value}
                record.update(score_policy(weights, q, c, mode, value))
                if mode == "B":
                    record["predicted_infeasible_row_rate"] = infeasible_rate
                if weights is not None:
                    record["predicted_cost"] = float((weights * vc).sum(axis=1).mean())
                report["results"].append(record)
    lookup = {(r["mode"], r["parameter"]): r for r in report["results"] if r["variant"] == "oracle"}
    for record in report["results"]:
        oracle = lookup[record["mode"], record["parameter"]]
        if record["status"] == oracle["status"] == "ok":
            metric = "utility" if record["mode"] == "P" else "performance"
            record["oracle_gap"] = oracle[metric] - record[metric]
            # A gap is not constrained regret when predicted costs overspend.
            record["realized_feasible"] = (
                record.get("budget_violation_rate", 0) == 0
                and record.get("budget_excess", 0) <= 1e-10
            )
    return report


def save_objective_report(router, perf_pred, cost_pred, quality, cost):
    """Shared adapter also used by methods with native evaluation overrides."""
    config = router.args.get("evaluation", {})
    if not config.get("objectives", False):
        return None
    report = evaluate_objectives(perf_pred, cost_pred, quality, cost, config)
    report["model_list"] = list(router.model_list)
    report["args"] = router.args
    sample_ids = np.asarray([
        hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
        for prompt in router.test_df["prompt"]
    ], dtype=str)
    digest = hashlib.sha256()
    digest.update(sample_ids.tobytes())
    digest.update(np.asarray(quality, dtype="<f8").tobytes())
    digest.update(np.asarray(cost, dtype="<f8").tobytes())
    report["test_fingerprint"] = digest.hexdigest()
    import time
    folder = Path(config.get("output_dir", "outputs/objectives")) / router.args["dataset"]["name"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{router.args["method"]}_seed{router.seed}_{time.time_ns()}.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if config.get("save_predictions", True):
        np.savez_compressed(path.with_suffix(".npz"), perf_pred=perf_pred, cost_pred=cost_pred,
                            quality=quality, cost=cost,
                            model_list=np.asarray(router.model_list, dtype=str),
                            sample_ids=sample_ids,
                            metadata=json.dumps({"args": router.args,
                                                 "test_fingerprint": report["test_fingerprint"]}))
    return path
