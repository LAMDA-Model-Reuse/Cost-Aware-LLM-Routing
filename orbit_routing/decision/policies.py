"""Decision makers cannot access ground truth or evaluation metrics."""
import numpy as np

from .._validation import one_hot, parameter
from ..schemas import Decision, Predictions
from .fractional import GlobalAllocator, preference_choices


def _result(predictions, mode, value, weights, status, **certificate):
    return Decision(mode,value,predictions.query_ids,predictions.model_ids,weights,status,certificate)


class PreferenceDecision:
    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'lambda')
        selected = preference_choices(predictions.quality,predictions.cost,value)
        return _result(predictions,'P',value,one_hot(selected,len(predictions.model_ids)),
                       'optimal',tie_break='lowest_cost_then_model_order')


class BudgetDecision:
    """Full-batch B policy. Cheap fallback remains visible in feasibility metrics."""
    def __init__(self, *, fallback='cheapest', tie_break='model_order'):
        if fallback not in {'cheapest','infeasible'}:
            raise ValueError('B fallback must be cheapest or infeasible.')
        if tie_break not in {'model_order','lowest_cost'}:
            raise ValueError('B tie_break must be model_order or lowest_cost.')
        self.fallback,self.tie_break = fallback,tie_break

    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'budget')
        q,c = predictions.quality,predictions.cost
        allowed = c <= value
        feasible = allowed.any(axis=1)
        certificate = dict(predicted_feasible_requests=int(feasible.sum()),fallback=self.fallback,
                           tie_break=self.tie_break)
        if not feasible.all() and self.fallback=='infeasible':
            return _result(predictions,'B',value,None,'infeasible',**certificate)
        utility = np.where(allowed,q,-np.inf)
        if self.tie_break=='model_order':
            choices = utility.argmax(axis=1)
        else:
            choices = np.where(utility==utility.max(axis=1,keepdims=True),c,np.inf).argmin(axis=1)
        choices = np.where(feasible,choices,c.argmin(axis=1))
        return _result(predictions,'B',value,one_hot(choices,q.shape[1]),
                       'optimal' if feasible.all() else 'fallback',**certificate)


class GlobalDecision:
    """Batch mean-budget routing, fractional or certified integer allocation."""
    def __init__(self, *, allocation='integer', quality_tolerance=None, time_limit=.5):
        if allocation not in {'integer','fractional'}:
            raise ValueError('G allocation must be integer or fractional.')
        self.allocation = allocation
        self.quality_tolerance = None if quality_tolerance is None else parameter(quality_tolerance,'quality tolerance')
        self.time_limit = parameter(time_limit,'time limit')
        if not self.time_limit:
            raise ValueError('time limit must be positive.')

    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'budget')
        allocator = GlobalAllocator(predictions.quality,predictions.cost)
        if self.allocation=='fractional':
            weights = allocator.policy(value)
            return _result(predictions,'G',value,weights,'infeasible' if weights is None else 'optimal',
                           allocation='fractional',solver='concave_hull',absolute_quality_gap=0. if weights is not None else None)
        from .integer import integer_policy
        tolerance = 1/len(predictions.query_ids) if self.quality_tolerance is None else self.quality_tolerance
        weights,upper,solver_status = integer_policy(allocator,value,self.time_limit,quality_tolerance=tolerance)
        if weights is None:
            return _result(predictions,'G',value,None,'infeasible',allocation='integer',quality_tolerance=tolerance)
        lower = float((weights*predictions.quality).sum()/len(predictions.query_ids))
        gap = max(0.,upper-lower)
        status = 'optimal' if gap<=1e-12 else ('certified' if gap<=tolerance else 'uncertified')
        return _result(predictions,'G',value,weights,status,allocation='integer',quality_lower_bound=lower,
                       quality_upper_bound=upper,absolute_quality_gap=gap,quality_tolerance=tolerance,
                       time_limit_seconds=self.time_limit,solver_status=solver_status)
