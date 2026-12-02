"""Aligned, identity-carrying contracts for the prediction and decision layers."""
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from ._validation import matrices
from .modes import MODES


def _ids(values, count, name):
    values = tuple(values)
    if len(values) != count or any(not isinstance(v,str) or not v for v in values) or len(set(values)) != count:
        raise ValueError(f'{name} must contain {count} distinct nonempty string identifiers.')
    return values


@dataclass(frozen=True)
class Predictions:
    quality: np.ndarray
    cost: np.ndarray
    query_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    raw_cost: np.ndarray | None = None

    def __post_init__(self):
        q,c = matrices(self.quality,self.cost)
        object.__setattr__(self,'quality',q)
        object.__setattr__(self,'cost',c)
        object.__setattr__(self,'query_ids',_ids(self.query_ids,len(q),'query_ids'))
        object.__setattr__(self,'model_ids',_ids(self.model_ids,q.shape[1],'model_ids'))
        if self.raw_cost is not None:
            raw = np.asarray(self.raw_cost,dtype=np.float64)
            if raw.shape != q.shape or not np.isfinite(raw).all():
                raise ValueError('Raw cost predictions must be finite and align with quality predictions.')
            object.__setattr__(self,'raw_cost',raw)


@dataclass(frozen=True)
class GroundTruth:
    quality: np.ndarray
    cost: np.ndarray
    query_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    cost_unit: str = 'normalized'
    physical_cost_scale: float = 1.

    def __post_init__(self):
        q,c = matrices(self.quality,self.cost)
        object.__setattr__(self,'quality',q)
        object.__setattr__(self,'cost',c)
        object.__setattr__(self,'query_ids',_ids(self.query_ids,len(q),'query_ids'))
        object.__setattr__(self,'model_ids',_ids(self.model_ids,q.shape[1],'model_ids'))
        if not isinstance(self.cost_unit,str) or not self.cost_unit:
            raise ValueError('cost_unit must be explicit.')
        if not np.isfinite(self.physical_cost_scale) or self.physical_cost_scale <= 0:
            raise ValueError('physical_cost_scale must be finite and positive.')

    def check_alignment(self, predictions):
        if self.query_ids != predictions.query_ids or self.model_ids != predictions.model_ids:
            raise ValueError('Predictions and ground truth must have identical ordered query and model IDs.')


@dataclass(frozen=True)
class Decision:
    mode: str
    parameter: float
    query_ids: tuple[str, ...]
    model_ids: tuple[str, ...]
    weights: np.ndarray | None
    status: str
    certificate: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError('Decision mode must be MCR, ICR or ACR.')
        if not np.isfinite(self.parameter) or self.parameter < 0:
            raise ValueError('Decision parameter must be finite and nonnegative.')
        if self.weights is None:
            if self.status != 'infeasible':
                raise ValueError('Missing allocations must be explicitly infeasible.')
            return
        weights = np.asarray(self.weights,dtype=np.float64)
        if weights.shape != (len(self.query_ids),len(self.model_ids)) or not np.isfinite(weights).all():
            raise ValueError('Assignment matrix must align with the ordered identities and be finite.')
        if np.any(weights < 0) or np.any(weights > 1) or not np.allclose(weights.sum(axis=1),1,rtol=0,atol=1e-12):
            raise ValueError('Every request must have a probability distribution over models.')
        object.__setattr__(self,'weights',weights)

    @property
    def integer(self):
        return self.weights is not None and bool(np.all((self.weights==0)|(self.weights==1)))

    @property
    def choices(self):
        if not self.integer:
            raise ValueError('Model indices are defined only for complete integer decisions.')
        return self.weights.argmax(axis=1)
