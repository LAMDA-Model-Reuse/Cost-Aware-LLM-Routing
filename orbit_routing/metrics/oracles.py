"""Ground-truth reference curves for evaluating routing decisions."""
import numpy as np
import pandas as pd

class ExactScoreOracle:
    """Minimum total cost at each attainable integer half-point score on LLMRouterBench."""
    def __init__(self, q, c, *, retain_assignments=False):
        score = np.rint(2*q).astype(int)
        if not np.array_equal(score/2, q) or np.any((score < 0) | (score > 2)):
            raise ValueError("This oracle requires benchmark scores in {0, 0.5, 1}")
        dp = np.zeros(1)
        parents = []
        offsets = [0]
        for scores, costs in zip(score, c):
            largest = scores.max()
            updated = np.full(len(dp) + largest, np.inf)
            if retain_assignments:
                parent = np.full(len(updated), q.shape[1], dtype=np.min_scalar_type(q.shape[1]))
            for s in np.unique(scores):
                slot = updated[s:s + len(dp)]
                model = int(np.argmin(np.where(scores == s, costs, np.inf)))
                candidate = dp + costs[model]
                if retain_assignments:
                    choices = parent[s:s + len(dp)]
                    choices[candidate < slot] = model
                np.minimum(slot, candidate, out=slot)
            if retain_assignments:
                parents.append(parent)
                offsets.append(offsets[-1]+len(parent))
            dp = updated
        self.n = len(q)
        # Drop dominated scores and retain the cheapest cost for each improvement.
        index = np.flatnonzero(np.isfinite(dp))
        order = np.lexsort((-index, dp[index]))
        idx = index[order]
        keep = idx > np.r_[-1, np.maximum.accumulate(idx[:-1])]
        self.cost = dp[idx[keep]] / self.n
        self.quality = idx[keep] / (2*self.n)
        self.score = idx[keep]
        self.assignment_data = None if not retain_assignments else dict(
            score_parent_model=np.concatenate(parents), score_parent_offset=np.asarray(offsets,dtype=np.int64),
            score_values=score)

    def points(self, budgets):
        idx = np.searchsorted(self.cost, budgets, side="right") - 1
        return pd.DataFrame({"parameter": budgets, "mean_cost": np.where(idx >= 0, self.cost[idx], np.nan),
                             "mean_quality": np.where(idx >= 0, self.quality[idx], np.nan)})

    def allocations(self, budgets, query_ids, model_ids):
        """Record exact DP backtracking choices; decoding never solves another DP."""
        from ..decision.sweeps import AllocationSweep
        if self.assignment_data is None:
            raise ValueError('Construct the Oracle with retain_assignments=True to save allocations.')
        budgets = np.asarray(budgets,dtype=float)
        indexes = np.searchsorted(self.cost,budgets,side='right')-1
        payload = dict(self.assignment_data,assigned=indexes>=0,
                       oracle_target_score=np.where(indexes>=0,self.score[indexes],-1))
        return AllocationSweep('ACR',budgets,tuple(query_ids),tuple(model_ids),payload)
