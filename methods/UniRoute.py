"""Legacy training/evaluation entry; predictor implementation lives in orbit_routing."""
import numpy as np
from methods.base import BaseRouter
from orbit_routing.routers.implementations.UniRoute import UniRoute as Predictor
from orbit_routing.routers.implementations.UniRoute import _kmeans, LearnedClusterMap


class UniRoute(Predictor, BaseRouter):
    pass
