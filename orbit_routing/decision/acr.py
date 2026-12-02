"""ACR decisions from predicted quality and cost."""
from .._validation import parameter
from .fractional import ACRAllocator
from ..schemas import Decision, Predictions
from ._common import decision_result


class ACRDecision:
    """Batch mean-budget routing, fractional or certified integer allocation."""
    def __init__(self, *, allocation='integer', quality_tolerance=None, time_limit=.5):
        if allocation not in {'integer','fractional'}:
            raise ValueError('ACR allocation must be integer or fractional.')
        self.allocation = allocation
        self.quality_tolerance = None if quality_tolerance is None else parameter(quality_tolerance,'quality tolerance')
        self.time_limit = parameter(time_limit,'time limit')
        if not self.time_limit:
            raise ValueError('time limit must be positive.')

    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'budget')
        allocator = ACRAllocator(predictions.quality,predictions.cost)
        if self.allocation=='fractional':
            weights = allocator.policy(value)
            return decision_result(predictions,'ACR',value,weights,'infeasible' if weights is None else 'optimal',
                           allocation='fractional',solver='concave_hull',absolute_quality_gap=0. if weights is not None else None)
        from .integer import integer_policy
        tolerance = 1/len(predictions.query_ids) if self.quality_tolerance is None else self.quality_tolerance
        weights,upper,solver_status = integer_policy(allocator,value,self.time_limit,quality_tolerance=tolerance)
        if weights is None:
            return decision_result(predictions,'ACR',value,None,'infeasible',allocation='integer',quality_tolerance=tolerance)
        lower = float((weights*predictions.quality).sum()/len(predictions.query_ids))
        gap = max(0.,upper-lower)
        status = 'optimal' if gap<=1e-12 else ('certified' if gap<=tolerance else 'uncertified')
        return decision_result(predictions,'ACR',value,weights,status,allocation='integer',quality_lower_bound=lower,
                       quality_upper_bound=upper,absolute_quality_gap=gap,quality_tolerance=tolerance,
                       time_limit_seconds=self.time_limit,solver_status=solver_status)
