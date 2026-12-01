"""Legacy training/evaluation entry; predictor implementation lives in orbit_routing."""
import numpy as np
from methods.base import BaseRouter
from orbit_routing.routers.implementations.GraphRouter import GraphRouter as Predictor
from orbit_routing.routers.implementations.GraphRouter import FormData


class GraphRouter(Predictor, BaseRouter):
    pass
