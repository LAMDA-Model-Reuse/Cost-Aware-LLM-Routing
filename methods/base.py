from utils.data import download_dataset
from utils.embedding import Embedder
from utils.build_model import init_model, KMeansWrapper
from pathlib import Path
import json
import time
import numpy as np
import torch
from abc import ABC, abstractmethod
from copy import deepcopy
from torch.utils.data import TensorDataset, DataLoader
import logging
import random
from utils.metrics import (
    build_tradeoff_points,
    extract_pareto_front,
    minimum_cost_policy_point,
    normalized_auc,
)
from orbit_routing.routers.implementations.base import TrainingRouter

class BaseRouter(TrainingRouter):

    def __init__(self,args):
        self.args = deepcopy(args)
        data_args = self.args
        if "split_seed" in self.args:
            data_args = deepcopy(self.args)
            data_args["seed"] = self.args["split_seed"]
        self.train_df,self.test_df,self.model_list = download_dataset(data_args)
        self.model = None
        self.cost_predictor = None
        self._training_cost_bounds = None
        configured_device = self.args.get(
            "device", self.args.get("training", {}).get("device", "auto")
        )
        self.device = self._resolve_device(configured_device)
        resolved_device = str(self.device)
        self.args["device"] = resolved_device
        if "training" in self.args:
            self.args["training"]["device"] = resolved_device
        if "embeddings" in self.args:
            self.args["embeddings"]["device"] = resolved_device
            if self.args["embeddings"].get("cache_dir"):
                from utils.routing_experiment import CachedTextEmbedder
                self.embedder = CachedTextEmbedder(self.args, Embedder)
            else:
                self.embedder = Embedder(self.args)
        self.seed = self.args["seed"]
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)



    def _best_single_model(self):
        model_ids = [i for i in range(len(self.model_list))]
        max_performance,best_id,best_cost = -float("inf"),None,None
        for mid in model_ids:
            perf_col = f"model_{mid}_performance"
            cost_col = f"model_{mid}_cost"
            acc = self.test_df[perf_col].astype(float).mean()
            avg_cost_val = self.test_df[cost_col].astype(float).mean()
            if np.isfinite(acc) and acc > max_performance:
                max_performance = acc
                best_id = mid
                best_cost = avg_cost_val
        if best_id is None:
            raise ValueError("No model has a finite mean test performance.")
        logging.info(f'[method.base.py] The Best Single Model is {self.model_list[best_id]} with highest performance {max_performance} and the cost is {best_cost}\n')
        return (max_performance,best_cost)

    def evaluate(self):
        modality = self.args["modality"].split("+")
        if "text" in modality:
            texts = self.test_df['prompt'].astype(str).tolist()
        else:
            texts = None
        if "image" in modality:
            images = self.test_df['image_path'].tolist()
        else:
            images = None
        test_embs = self.embedder.run_embed(texts=texts,images=images)

        perf_pred,cost_pred = self.predict(test_embs)

        self._evaluate_predictions(perf_pred, cost_pred)

    def _evaluate_predictions(self, perf_pred, cost_pred):
        """Evaluate an already-computed pair of performance/cost matrices."""
        cost_pred = self._clip_predicted_costs(cost_pred)

        M = len(self.model_list)
        perf_cols_all = [f"model_{mid}_performance" for mid in range(M)]
        cost_cols_all = [f"model_{mid}_cost" for mid in range(M)]
        perf_mat = self.test_df[perf_cols_all].to_numpy(dtype=np.float32)  # (N, M)
        cost_mat = self.test_df[cost_cols_all].to_numpy(dtype=np.float32)  # (N, M)

        self._evaluate_objectives(perf_pred, cost_pred, perf_mat, cost_mat)

        all_points, _ = self._build_tradeoff_points(
            perf_pred, cost_pred, perf_mat, cost_mat
        )
        self.cal_metrics(all_points)

    def _evaluate_objectives(self, perf_pred, cost_pred, perf_mat, cost_mat):
        from utils.routing_objectives import save_objective_report
        path = save_objective_report(self, perf_pred, cost_pred, perf_mat, cost_mat)
        if path is not None:
            logging.info("[objectives] Saved P/B/G evaluation: %s", path)




    @staticmethod
    def _build_tradeoff_points(perf_pred, cost_pred, perf_mat, cost_mat, max_budgets=100):
        return build_tradeoff_points(
            perf_pred,
            cost_pred,
            perf_mat,
            cost_mat,
            max_budgets=max_budgets,
        )

    def cal_metrics(self,all_points): 
        if not all_points:
            raise ValueError("Cannot calculate routing metrics without curve points.")
        if any(
            not np.isfinite(float(point["cost"]))
            or not np.isfinite(float(point["performance"]))
            for point in all_points
        ):
            raise ValueError("Routing curve contains non-finite cost or performance values.")
        evaluation_points = list(all_points)
        evaluation_points.append(self._minimum_cost_policy_point())
        pareto_points = self._extract_pareto_front(evaluation_points)
        best_model = self._best_single_model()   
        cost_bounds = self._evaluation_cost_bounds()
        auc_score = self._calculate_auc(pareto_points, cost_bounds=cost_bounds)
        max_accuracy = self._calculate_max_accuracy(pareto_points)
        min_cost_for_target = self._find_min_cost_for_target(pareto_points, best_model[0])
        if min_cost_for_target is not None:
            cost_ratio = (
                min_cost_for_target / best_model[1]
                if best_model[1] != 0
                else float("inf")
            )
            logging.info(f"[method.base.py] Minimum cost to achieve accuracy {best_model[0]:.10f}: {min_cost_for_target:.10f}\n")
            logging.info(f"[method.base.py] Cost ratio (minimum cost / best_model cost): {cost_ratio:.10f}\n")
        else:
            logging.info(f"[method.base.py] Unable to achieve the target accuracy {best_model[0]:.10f}\n")
        logging.info(
            "[method.base.py] nAUC: %.10f | shared cost range: [%.10f, %.10f]",
            auc_score,
            cost_bounds[0],
            cost_bounds[1],
        )
        logging.info(f"[method.base.py] Maximum accuracy: {max_accuracy:.10f}")
        
        json_path = Path(
            f'./outputs/{self.args["dataset"]["name"]}/{self.args["dataset"]["split"]["mode"]}/{self.args["method"]}_{time.time()}.json'
        )

        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(pareto_points, f, indent=4)

        logging.info(f"[method.base.py] Saved Pareto frontier points to {json_path}\n")
    
    def _find_min_cost_for_target(self, pareto_points, target_accuracy):
        valid_points = [point for point in pareto_points if point["performance"] >= target_accuracy]
        
        if not valid_points:
            return None
        
        min_cost_point = min(valid_points, key=lambda x: x["cost"])
        return min_cost_point["cost"]

    def _extract_pareto_front(self, points):
        return extract_pareto_front(points)

    def _calculate_auc(self, pareto_points, cost_bounds=None):
        return normalized_auc(pareto_points, cost_bounds=cost_bounds)

    def _evaluation_cost_bounds(self):
        """Return one benchmark-wide realized-cost interval for every router."""
        M = len(self.model_list)
        cost_cols = [f"model_{mid}_cost" for mid in range(M)]
        cost_mat = self.test_df[cost_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(cost_mat).all():
            raise ValueError("Ground-truth evaluation costs must all be finite.")
        lower = float(np.mean(np.min(cost_mat, axis=1)))
        upper = float(np.mean(np.max(cost_mat, axis=1)))
        return lower, upper

    def _minimum_cost_policy_point(self):
        """Return the shared, real lower-bound policy used by every router."""
        M = len(self.model_list)
        perf_cols = [f"model_{mid}_performance" for mid in range(M)]
        cost_cols = [f"model_{mid}_cost" for mid in range(M)]
        perf_mat = self.test_df[perf_cols].to_numpy(dtype=np.float64)
        cost_mat = self.test_df[cost_cols].to_numpy(dtype=np.float64)
        return minimum_cost_policy_point(perf_mat, cost_mat)

    def _calculate_max_accuracy(self, pareto_points):
        if not pareto_points:
            return 0.0
        
        return max(point["performance"] for point in pareto_points)
