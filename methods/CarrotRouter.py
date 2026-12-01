"""Legacy training/evaluation entry; predictor implementation lives in orbit_routing."""
import numpy as np
from methods.base import BaseRouter
from orbit_routing.routers.implementations.CarrotRouter import CarrotRouter as Predictor
from orbit_routing.routers.implementations.CarrotRouter import _to_numpy, _PerModelKNN


class CarrotRouter(Predictor, BaseRouter):
    def _evaluate_predictions(self, perf_pred, cost_pred):
        """Evaluate the paper's mu-weighted decision rule, not a proxy rule."""
        perf_pred = np.asarray(perf_pred, dtype=np.float32)
        cost_pred = self._clip_predicted_costs(cost_pred)
        model_count = len(self.model_list)
        perf_cols = [f"model_{index}_performance" for index in range(model_count)]
        cost_cols = [f"model_{index}_cost" for index in range(model_count)]
        realized_performance = self.test_df[perf_cols].to_numpy(dtype=np.float32)
        realized_cost = self.test_df[cost_cols].to_numpy(dtype=np.float32)
        self._evaluate_objectives(perf_pred, cost_pred, realized_performance, realized_cost)
        rows = np.arange(len(perf_pred))

        points = []
        for mu in np.linspace(0.0, 1.0, self.mu_steps):
            choices = np.argmax(self.utility(perf_pred, cost_pred, mu), axis=1)
            points.append(
                {
                    "cost": float(np.mean(realized_cost[rows, choices])),
                    "performance": float(np.mean(realized_performance[rows, choices])),
                }
            )

        self.cal_metrics(points)
