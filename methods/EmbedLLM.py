"""Legacy training/evaluation entry; predictor implementation lives in orbit_routing."""
import numpy as np
from methods.base import BaseRouter
from orbit_routing.routers.implementations.EmbedLLM import EmbedLLM as Predictor


class EmbedLLM(Predictor, BaseRouter):
    pass
