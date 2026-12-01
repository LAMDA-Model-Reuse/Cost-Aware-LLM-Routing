"""Integer and fractional multiple-choice allocation over a dense mean-budget grid."""
import numpy as np
import pandas as pd

from .integer import integer_policy
from .fractional import GlobalAllocator


class BatchFrontier:
    """Prefix sums of complete hull upgrades, with at most one fractional upgrade in the LP."""
    def __init__(self, allocator):
        self.allocator = allocator
        self.n = len(allocator.q)
        starts = np.asarray(allocator.starts)
        rows = np.arange(self.n)
        self.row = np.array([s[1] for s in allocator.segments], dtype=int)
        old = np.array([s[2] for s in allocator.segments], dtype=int)
        new = np.array([s[3] for s in allocator.segments], dtype=int)
        self.previous = np.empty(len(new), dtype=int)
        last = np.full(self.n, -1)
        for i, row in enumerate(self.row):
            self.previous[i], last[row] = last[row], i
        self.next = np.full(len(new), len(new))
        linked = np.flatnonzero(self.previous >= 0)
        self.next[self.previous[linked]] = linked
        self.prefix = {}
        self.delta = {}
        self.old, self.new = old, new
        matrices = {"mean_predicted_cost": allocator.c, "mean_predicted_quality": allocator.q}
        for key, matrix in matrices.items():
            initial = matrix[rows, starts].sum()
            delta = matrix[self.row, new] - matrix[self.row, old]
            self.delta[key] = delta / self.n
            self.prefix[key] = (initial + np.r_[0., np.cumsum(delta)]) / self.n

    def fractional(self, budgets):
        costs = self.prefix["mean_predicted_cost"]
        return np.interp(budgets, costs, self.prefix["mean_predicted_quality"], left=np.nan)

    def _choices(self, ends, removed, extra, use_witness, witness_choices):
        # Apply each complete upgrade only once as we visit increasing prefix lengths.
        current = np.asarray(self.allocator.starts).copy()
        result = np.empty((len(ends), self.n), dtype=current.dtype)
        start = 0
        for i in np.argsort(ends, kind="stable"):
            if use_witness[i]:
                result[i] = witness_choices[i]
                continue
            end = ends[i]
            # Several upgrades can refer to one request; select its last upgrade.
            for j in range(start, end):
                current[self.row[j]] = self.new[j]
            start = end
            result[i] = current
            if removed[i] >= 0:
                j = removed[i]
                result[i, self.row[j]] = self.old[j]
            if extra[i] >= 0:
                j = extra[i]
                result[i, self.row[j]] = self.new[j]
        return result

    def integer(self, witnesses, tolerance, *, budgets=None, witness_choices=None,
                return_recipe=False):
        """Return budget outcomes and optionally the model chosen for every request."""
        witness_costs = witnesses.mean_predicted_cost.to_numpy()
        budgets = witness_costs if budgets is None else np.asarray(budgets, dtype=float)
        if budgets.shape != witness_costs.shape or np.any(witness_costs > budgets):
            raise ValueError("Each mean budget needs its own feasible integer witness")
        costs = self.prefix["mean_predicted_cost"]
        eps = 64 * np.finfo(float).eps * max(1., costs[-1])
        if budgets.min() < costs[0] - eps:
            raise ValueError("B witness below minimum predicted batch cost")
        budgets_for_search = np.maximum(budgets, costs[0])
        prefix_len = np.searchsorted(costs, budgets_for_search, side="right") - 1
        values = {key: series[prefix_len].copy() for key, series in self.prefix.items()}
        upper = self.fractional(budgets_for_search)
        # Improve the rounded LP by a single affordable upgrade from a different
        # request whose predecessor is in the prefix. Every candidate is integral.
        spare = budgets - values["mean_predicted_cost"]
        best = np.full(len(budgets), -1)
        gain = np.zeros(len(budgets))
        for offset in range(1, min(97, len(self.row))):
            indexes = prefix_len + offset
            valid = np.flatnonzero(indexes < len(self.row))
            j = indexes[valid]
            allowed = ((self.previous[j] < prefix_len[valid])
                       & (self.delta["mean_predicted_cost"][j] <= spare[valid])
                       & (self.delta["mean_predicted_quality"][j] > gain[valid]))
            targets, upgrades = valid[allowed], j[allowed]
            best[targets] = upgrades
            gain[targets] = self.delta["mean_predicted_quality"][upgrades]
        improved = best >= 0
        for key in values:
            values[key][improved] += self.delta[key][best[improved]]
        if witness_choices is not None:
            if np.shape(witness_choices) != (len(budgets), self.n):
                raise ValueError("Each budget needs one complete witness assignment")
        if witness_choices is not None or return_recipe:
            ends, omitted = prefix_len.copy(), np.full(len(budgets), -1)
        # An alternative integer policy omits one completed upgrade and spends
        # the released cost on subsequent upgrades from other requests.
        for offset in range(1, min(97, len(self.row) + 1)):
            rows = np.flatnonzero(prefix_len >= offset)
            removed = prefix_len[rows] - offset
            extended = np.searchsorted(costs, budgets[rows] + self.delta["mean_predicted_cost"][removed],
                                       side="right") - 1
            valid = ((self.next[removed] >= extended) & (extended > prefix_len[rows])
                     & (self.prefix["mean_predicted_quality"][extended]
                        - self.delta["mean_predicted_quality"][removed] > values["mean_predicted_quality"][rows]))
            targets, end, omit = rows[valid], extended[valid], removed[valid]
            if witness_choices is not None or return_recipe:
                ends[targets], omitted[targets], best[targets] = end, omit, -1
            for key in values:
                values[key][targets] = self.prefix[key][end] - self.delta[key][omit]
        use_witness = witnesses.mean_predicted_quality.to_numpy() > values["mean_predicted_quality"]
        for key in values:
            values[key][use_witness] = witnesses[key].to_numpy()[use_witness]
        if witness_choices is not None:
            choices = self._choices(ends, omitted, best, use_witness, witness_choices)

        # A hard integer solve is needed only when the LP does not already certify
        # the requested absolute mean-quality tolerance for the feasible incumbent.
        hard = np.flatnonzero(upper - values["mean_predicted_quality"] > tolerance)
        overrides = {}
        for i in hard:
            w, bound, _ = integer_policy(self.allocator, budgets_for_search[i], 0.5)
            if w is None:
                continue
            upper[i] = min(upper[i], bound)
            candidate_quality = (w * self.allocator.q).sum() / self.n
            if candidate_quality > values["mean_predicted_quality"][i]:
                if return_recipe:
                    overrides[int(i)] = w.argmax(axis=1)
                if witness_choices is not None:
                    choices[i] = w.argmax(axis=1)
                for key, matrix in (("mean_predicted_cost", self.allocator.c),
                                    ("mean_predicted_quality", self.allocator.q)):
                    if key in values:
                        values[key][i] = (w * matrix).sum() / self.n
        frame = pd.DataFrame(values)
        frame["parameter"] = budgets
        frame["quality_upper_bound"] = np.maximum(upper, values["mean_predicted_quality"])
        frame["integer_gap"] = frame.quality_upper_bound - frame.mean_predicted_quality
        frame["milp_called"] = False
        frame.loc[hard, "milp_called"] = True
        if np.any(frame.mean_predicted_cost > budgets + eps):
            raise ValueError("Infeasible predicted integer assignment")
        if return_recipe:
            recipe = dict(starts=np.asarray(self.allocator.starts), segment_row=self.row,
                          segment_old=self.old, segment_new=self.new, ends=ends,
                          omitted=omitted, extra=best, use_witness=use_witness,
                          override_point=np.asarray(list(overrides), dtype=np.int64),
                          override_choices=np.asarray(list(overrides.values()), dtype=np.int64).reshape(-1, self.n))
            return frame, recipe
        return frame if witness_choices is None else (frame, choices)

