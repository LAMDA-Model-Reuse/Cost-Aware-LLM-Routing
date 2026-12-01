"""Legacy training/evaluation entry; predictor implementation lives in orbit_routing."""
import numpy as np
from methods.base import BaseRouter
from orbit_routing.routers.implementations.kNNRouter import kNNRouter as Predictor


class kNNRouter(Predictor, BaseRouter):
    pass
