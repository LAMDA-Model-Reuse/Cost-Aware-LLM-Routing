"""Frozen plotting convention: exact-cost pooling followed by equal-seed bins."""
import numpy as np
import pandas as pd

def cost_points(table, requests):
    configs = table.dropna(subset=["mean_cost", "mean_quality"]).drop_duplicates()
    if configs.parameter.duplicated().any():
        raise ValueError("One configuration has conflicting realized outcomes")
    # Each configuration mean covers the same full test set. Pooling by
    # request count therefore gives equal weight to each configuration.
    points = configs.groupby("mean_cost", as_index=False, sort=True).agg(
        mean_quality=("mean_quality", "mean"), configurations=("parameter", "size"))
    points["weight_sum"] = points.configurations * requests
    return points

def available_mean(values, counts):
    # Center on the first observed seed so identical outcomes have an exact zero SD.
    first = values[np.arange(len(values)), np.argmax(~np.isnan(values), axis=1)]
    return first + np.nansum(values - first[:, None], axis=1) / counts

def sample_sd(values, means, counts):
    ss = np.nansum((values - means[:, None]) ** 2, axis=1)
    return np.sqrt(np.divide(ss, counts - 1, out=np.full(len(ss), np.nan), where=counts > 1))

def summarize_cost_bins(curves, min_seeds):
    # Division by 10,000 constructs the decimal bin edges directly. An observation
    # exactly on an edge belongs to the bin starting at that edge.
    bins_per_unit = 10_000
    highest_cost = max(t.mean_cost.max() for t in curves.values() if not t.empty)
    edges = np.arange(int(np.ceil(highest_cost * bins_per_unit)) + 2) / bins_per_unit
    summaries = []
    for seed, curve in curves.items():
        bin_ids = np.searchsorted(edges, curve.mean_cost, side="right") - 1
        grouped = curve.groupby(bin_ids)
        summary = grouped[["mean_cost", "mean_quality"]].mean()
        summary.columns = [f"cost_seed{seed}", f"quality_seed{seed}"]
        summary[f"observations_seed{seed}"] = grouped.size()
        summaries.append(summary)

    points = pd.concat(summaries, axis=1).sort_index()
    quality_columns = [f"quality_seed{s}" for s in curves]
    counts = points[quality_columns].count(axis=1)
    points = points.loc[counts >= min_seeds].copy()
    counts = counts.loc[points.index].to_numpy()
    x = points[[f"cost_seed{s}" for s in curves]].to_numpy()
    y = points[quality_columns].to_numpy()
    points["bin_left"] = edges[points.index]
    points["bin_right"] = edges[points.index + 1]
    points["seed_count"] = counts
    points["mean_cost"] = available_mean(x, counts)
    points["mean_quality"] = available_mean(y, counts)
    points["quality_std"] = sample_sd(y, points.mean_quality.to_numpy(), counts)
    points["quality_lower"] = points.mean_quality - points.quality_std
    points["quality_upper"] = points.mean_quality + points.quality_std
    for seed in curves:
        col = f"observations_seed{seed}"
        points[col] = points[col].fillna(0).astype(int)
    return points.rename_axis("bin_id").reset_index()
