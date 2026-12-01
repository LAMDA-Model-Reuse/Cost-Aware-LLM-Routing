"""Adapters expose predictions without constructing routing decisions or metrics."""
from typing import Protocol
import numpy as np

from ..schemas import Predictions


class Predictor(Protocol):
    def predict(self, features, *, query_ids, model_ids) -> Predictions: ...


class FrozenRouter:
    """Replay saved predictions in a requested query order, with strict identity checks."""
    def __init__(self, predictions):
        self.predictions = predictions
        self._index = {value:i for i,value in enumerate(predictions.query_ids)}

    def predict(self, features=None, *, query_ids, model_ids):
        if tuple(model_ids)!=self.predictions.model_ids:
            raise ValueError('Candidate order differs from the frozen predictor.')
        try:
            index = np.asarray([self._index[q] for q in query_ids],dtype=int)
        except KeyError as error:
            raise ValueError(f'Unknown query ID: {error.args[0]}') from error
        p = self.predictions
        return Predictions(p.quality[index],p.cost[index],tuple(query_ids),p.model_ids,
                           raw_cost=p.raw_cost[index] if p.raw_cost is not None else None)


class OracleRouter(FrozenRouter):
    """Explicit ideal-information reference; never presented as a learned predictor."""
    def __init__(self, truth):
        super().__init__(Predictions(truth.quality,truth.cost,truth.query_ids,truth.model_ids,raw_cost=truth.cost))


class FittedRouterAdapter:
    """Prediction boundary for the existing ORBIT methods; no training imports here.

    The caller supplies a fitted method and its correctly aligned query context
    (including test_df for methods that require released task labels).
    """
    def __init__(self, fitted_router):
        self.router = fitted_router

    def predict(self, features, *, query_ids, model_ids):
        if tuple(model_ids)!=tuple(self.router.model_list):
            raise ValueError('Candidate order differs from the fitted router.')
        quality,raw = [np.asarray(x,dtype=np.float64) for x in self.router.predict(features)]
        cost = np.asarray(self.router._clip_predicted_costs(raw),dtype=np.float64)
        return Predictions(quality,cost,tuple(query_ids),tuple(model_ids),raw_cost=raw)
