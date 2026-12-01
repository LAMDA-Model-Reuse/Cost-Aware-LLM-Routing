"""Lazy, prediction-only adapters for the eight frozen-study implementations."""
from copy import deepcopy
from importlib import import_module
from time import perf_counter

import numpy as np

from .base import FittedRouterAdapter
from ..schemas import GroundTruth


ROUTERS = {
    'CarrotRouter': ('CarrotRouter','CarrotRouter'),
    'mlp': ('mlp','MLPRouter'),
    'knn': ('kNNRouter','kNNRouter'),
    'GraphRouter': ('GraphRouter','GraphRouter'),
    'SaveRouter': ('SaveRouter','SaveRouter'),
    'UniRoute': ('UniRoute','UniRoute'),
    'EmbedLLM': ('EmbedLLM','EmbedLLM'),
    'MIRT': ('MIRT','MIRT'),
}


class TrainableRouter(FittedRouterAdapter):
    def __init__(self, implementation):
        super().__init__(implementation)
        self.fitted = False
        self.training_metadata = {}

    def fit(self):
        started = perf_counter()
        self.router.train()
        self.training_metadata = dict(method=self.router.args['method'], seed=self.router.seed,
                                      training_seconds=perf_counter()-started, device=str(self.router.device),
                                      training_queries=len(self.router.train_df), model_count=len(self.router.model_list))
        self.fitted = True
        return self

    def predict(self, features=None, *, query_ids, model_ids, query_frame):
        if not self.fitted:
            raise RuntimeError('Fit the predictor before requesting predictions.')
        if tuple(query_frame.sample_id.astype(str)) != tuple(query_ids):
            raise ValueError('Query context order differs from the requested query IDs.')
        # SAVERouter uses text context; no predictor receives test outcome columns.
        allowed = [name for name in ('sample_id','prompt','eval_name','image_path') if name in query_frame]
        self.router.test_df = query_frame[allowed].copy()
        if features is None:
            features = self.router.embedder.run_embed(texts=query_frame.prompt.astype(str).tolist())
        return super().predict(features,query_ids=query_ids,model_ids=model_ids)


def create_router(method, config, *, training_frame, model_ids, embedder):
    if method not in ROUTERS:
        raise ValueError(f'Unknown trainable router {method!r}; available: {sorted(ROUTERS)}')
    config = deepcopy(config)
    config['method'] = method
    ids = tuple(training_frame.sample_id.astype(str))
    q,c = (training_frame[[f'model_{i}_{field}' for i in range(len(model_ids))]].to_numpy(float)
           for field in ('performance','cost'))
    GroundTruth(q,c,ids,tuple(model_ids))
    module,name = ROUTERS[method]
    implementation = getattr(import_module(f'.implementations.{module}',package=__package__),name)
    router = implementation(config,training_frame=training_frame,model_ids=model_ids,embedder=embedder)
    return TrainableRouter(router)
