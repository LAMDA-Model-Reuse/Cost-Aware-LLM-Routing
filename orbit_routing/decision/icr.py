"""ICR decisions from predicted quality and cost."""
import numpy as np

from .._validation import one_hot, parameter
from ..schemas import Decision, Predictions
from ._common import decision_result


class ICRDecision:
    """Full-batch ICR policy. Cheap fallback remains visible in feasibility metrics."""
    def __init__(self, *, fallback='cheapest', tie_break='model_order'):
        if fallback not in {'cheapest','infeasible'}:
            raise ValueError('ICR fallback must be cheapest or infeasible.')
        if tie_break not in {'model_order','lowest_cost'}:
            raise ValueError('ICR tie_break must be model_order or lowest_cost.')
        self.fallback,self.tie_break = fallback,tie_break

    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'budget')
        q,c = predictions.quality,predictions.cost
        allowed = c <= value
        feasible = allowed.any(axis=1)
        certificate = dict(predicted_feasible_requests=int(feasible.sum()),fallback=self.fallback,
                           tie_break=self.tie_break)
        if not feasible.all() and self.fallback=='infeasible':
            return decision_result(predictions,'ICR',value,None,'infeasible',**certificate)
        utility = np.where(allowed,q,-np.inf)
        if self.tie_break=='model_order':
            choices = utility.argmax(axis=1)
        else:
            choices = np.where(utility==utility.max(axis=1,keepdims=True),c,np.inf).argmin(axis=1)
        choices = np.where(feasible,choices,c.argmin(axis=1))
        return decision_result(predictions,'ICR',value,one_hot(choices,q.shape[1]),
                       'optimal' if feasible.all() else 'fallback',**certificate)
