"""Shared construction of identity-carrying routing decisions."""
from ..schemas import Decision


def decision_result(predictions, mode, value, weights, status, **certificate):
    return Decision(mode, value, predictions.query_ids, predictions.model_ids, weights, status, certificate)
