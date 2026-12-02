"""MCR decisions from predicted quality and cost."""
from .._validation import one_hot, parameter
from .fractional import mcr_choices
from ..schemas import Decision, Predictions
from ._common import decision_result


class MCRDecision:
    def solve(self, predictions: Predictions, value: float) -> Decision:
        value = parameter(value,'lambda')
        selected = mcr_choices(predictions.quality,predictions.cost,value)
        return decision_result(predictions,'MCR',value,one_hot(selected,len(predictions.model_ids)),
                       'optimal',tie_break='lowest_cost_then_model_order')
