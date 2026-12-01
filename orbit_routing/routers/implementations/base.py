"""Training and prediction only: datasets/embedders are injected by the caller."""
from abc import ABC, abstractmethod
from copy import deepcopy
import json
import logging
import random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from .cost import SharedCostPredictor
from .networks import init_model, KMeansWrapper


class TrainingRouter(ABC):
    def __init__(self, args, *, training_frame, model_ids, embedder, query_frame=None):
        self.args = deepcopy(args)
        self.train_df = training_frame.copy()
        self.test_df = query_frame.copy() if query_frame is not None else training_frame.iloc[:0].copy()
        self.model_list = list(model_ids)
        self.model = None
        self.cost_predictor = None
        self._training_cost_bounds = None
        self.device = self._resolve_device(self.args.get('device',self.args.get('training',{}).get('device','auto')))
        self.args['device'] = str(self.device)
        for key in ('training','embeddings'):
            if key in self.args:self.args[key]['device'] = str(self.device)
        self.embedder = embedder
        self.seed = int(self.args['seed'])
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(self.seed)

    @staticmethod
    def _resolve_device(device_arg):
        """Resolve configured devices without crashing on unavailable CUDA indices."""
        if device_arg is None or (isinstance(device_arg, str) and device_arg.lower() == "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        configured_cuda_index = None
        if isinstance(device_arg, str) and device_arg.lower().startswith("cuda:"):
            try:
                configured_cuda_index = int(device_arg.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid CUDA device: {device_arg}") from exc
        requested = torch.device(device_arg)
        if requested.type != "cuda":
            return requested
        if not torch.cuda.is_available():
            logging.warning("CUDA device %s requested but CUDA is unavailable; using CPU.", requested)
            return torch.device("cpu")
        requested_index = configured_cuda_index if configured_cuda_index is not None else requested.index
        if requested_index is not None and (
            requested_index < 0 or requested_index >= torch.cuda.device_count()
        ):
            logging.warning(
                "CUDA device %s requested but only %d device(s) are visible; using CPU.",
                requested,
                torch.cuda.device_count(),
            )
            return torch.device("cpu")
        return requested


    @abstractmethod
    def train(self):
        pass


    @abstractmethod
    def predict(self, test_embedding):
        pass


    def _clip_predicted_costs(self, cost_pred):
        """Keep finite learned costs within each model's observed training range."""
        costs = np.asarray(cost_pred, dtype=np.float32)
        if self._training_cost_bounds is None:
            return costs
        lower, upper = self._training_cost_bounds
        if costs.ndim != 2 or costs.shape[1] != lower.shape[0]:
            raise ValueError(
                f"Predicted costs must have shape (N, {lower.shape[0]}), got {costs.shape}."
            )
        return np.where(np.isfinite(costs), np.clip(costs, lower, upper), costs)


    def _fit_shared_cost_predictor(self, X, y_cost):
        """Fit the common MLP fallback used by routers without native cost logic."""
        config = dict(self.args.get("cost_prediction", {}))
        config.setdefault("lr", 1e-3)
        config.setdefault("batch_size", 256)
        config.setdefault("epochs", 50)
        device = getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.cost_predictor = SharedCostPredictor(config, seed=self.seed, device=device)
        self.cost_predictor.fit(X, y_cost)


    def _predict_shared_cost(self, test_embedding):
        if self.cost_predictor is None:
            raise RuntimeError("Shared cost predictor has not been trained.")
        return self.cost_predictor.predict(test_embedding)


    def _prepare_training_data(self):
        modality = self.args["modality"].split("+")

        if "text" in modality:
            texts = self.train_df['prompt'].astype(str).tolist()
        else:
            texts = None
        if "image" in modality:
            images = self.train_df['image_path'].tolist()
        else:
            images = None

        X = self.embedder.run_embed(texts=texts, images=images)

        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy().astype(np.float32)
        else:
            X = np.asarray(X, dtype=np.float32)
        perf_cols = [f"model_{mid}_performance" for mid in range(len(self.model_list))]
        cost_cols = [f"model_{mid}_cost" for mid in range(len(self.model_list))]

        y_perf = self.train_df[perf_cols].to_numpy(dtype=np.float32)
        y_cost = self.train_df[cost_cols].to_numpy(dtype=np.float32)
        finite_counts = np.isfinite(y_cost).sum(axis=0)
        if np.any(finite_counts == 0):
            missing = np.flatnonzero(finite_counts == 0).tolist()
            raise ValueError(f"No finite training cost is available for model indices {missing}.")
        self._training_cost_bounds = (
            np.nanmin(y_cost, axis=0).astype(np.float32),
            np.nanmax(y_cost, axis=0).astype(np.float32),
        )
        return X, y_perf, y_cost


    def _build_dataloader(self, X: np.ndarray, Y: np.ndarray, batch_size: int, shuffle: bool = True):
        tX = torch.from_numpy(X)
        tY = torch.from_numpy(Y)
        ds = TensorDataset(tX, tY)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


    def _get_model_description(self):
        path = self.args["description_path"]
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if "model_name" in data or "model" in data:
                data = [data]
            else:
                data = [
                    {"model_name": model_name, "description": description}
                    for model_name, description in data.items()
                ]
        if not isinstance(data, list):
            raise ValueError(f"Model descriptions must be a JSON list or object: {path}")

        descriptions_by_name = {}
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid model description entry in {path}: {item!r}")
            model_name = item.get("model_name", item.get("model"))
            if model_name is None or str(model_name).strip() == "":
                raise ValueError(f"Model description entry has no model_name in {path}: {item!r}")
            model_name = str(model_name)
            if model_name in descriptions_by_name:
                raise ValueError(f"Duplicate model description for {model_name!r} in {path}")
            description = item.get("description")
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"Model {model_name!r} has no usable description in {path}")
            descriptions_by_name[model_name] = description.strip()

        missing = [name for name in self.model_list if str(name) not in descriptions_by_name]
        if missing:
            preview = ", ".join(repr(name) for name in missing[:10])
            suffix = " ..." if len(missing) > 10 else ""
            raise ValueError(
                f"Model descriptions in {path} are missing {len(missing)} model(s): "
                f"{preview}{suffix}"
            )
        texts = [descriptions_by_name[str(name)] for name in self.model_list]
        modality = self.args["modality"].split("+")
        desc_text = self.embedder.run_embed(texts=texts, images=None)  # (K, Dt)
        if "image" in modality:
            zeros_img = torch.zeros(
                (desc_text.shape[0], desc_text.shape[1]),  
                device=desc_text.device,
                dtype=desc_text.dtype,
            )
            self.description = torch.cat([desc_text, zeros_img], dim=1)
        else:
            self.description = desc_text

