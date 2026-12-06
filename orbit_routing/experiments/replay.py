"""Replay a portable prediction artifact, preserving every complete allocation."""
from dataclasses import asdict, dataclass
from pathlib import Path
import importlib.metadata
import json
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..decision import ICRDecision, ACRDecision, MCRDecision
from .._artifacts import transactional_output
from ..modes import MODE_SCHEMA_VERSION
from ..decision.fractional import ACRAllocator
from ..metrics import integrated_preference_regret, normalized_pir, prediction_metrics, score_decision


@dataclass(frozen=True)
class EvaluationConfig:
    lambdas: tuple[float,...]
    budgets: tuple[float,...]
    acr_allocation: str = 'integer'
    absolute_quality_tolerance: float | None = None
    solver_time_limit: float = .5
    icr_fallback: str = 'cheapest'
    icr_tie_break: str = 'model_order'
    pir_definition: str = 'uniform_alpha_minmax_raw_cost'
    protocol_version: str = 'cost-routing-v2'

    def __post_init__(self):
        for name in ['lambdas','budgets']:
            values = np.asarray(getattr(self,name),dtype=float)
            if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or (values<0).any() or np.any(np.diff(values)<=0):
                raise ValueError(f'{name} must be a nonempty strictly increasing finite nonnegative grid.')
        if self.pir_definition not in {'uniform_alpha_minmax_raw_cost','uniform_discrete_lambda'}:
            raise ValueError('Select an explicit PIR definition.')


@transactional_output
def evaluate_run(predictions, truth, metadata, config, output):
    truth.check_alignment(predictions)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    makers = {'MCR':MCRDecision(),
              'ICR':ICRDecision(fallback=config.icr_fallback,tie_break=config.icr_tie_break),
              'ACR':ACRDecision(allocation=config.acr_allocation,quality_tolerance=config.absolute_quality_tolerance,
                                 time_limit=config.solver_time_limit)}
    errors = prediction_metrics(predictions,truth)
    if config.pir_definition=='uniform_alpha_minmax_raw_cost' and predictions.raw_cost is None:
        raise ValueError('Uniform-alpha PIR requires raw, uncensored predicted costs; no clipped-cost fallback is allowed.')
    oracle = ACRAllocator(truth.quality,truth.cost)
    records = []
    schema = pa.schema([('mode',pa.string()),('point_index',pa.int64()),('parameter',pa.float64()),
                        ('status',pa.string()),('request_index',pa.list_(pa.int32())),
                        ('model_index',pa.list_(pa.int32())),('probability',pa.list_(pa.float64())),
                        ('certificate_json',pa.string())])
    started = perf_counter()
    with pq.ParquetWriter(output/'assignments.parquet',schema,compression='zstd') as writer:
        for mode,maker in makers.items():
            grid = config.lambdas if mode=='MCR' else config.budgets
            for index,value in enumerate(grid):
                start = perf_counter()
                decision = maker.solve(predictions,float(value))
                elapsed = perf_counter()-start
                if decision.status=='uncertified':
                    raise RuntimeError(f'ACR point {index} exceeds the requested quality-gap tolerance: {decision.certificate}')
                row = score_decision(decision,truth,predictions=predictions,acr_oracle=oracle)
                row.update(point_index=index,decision_seconds=elapsed,**errors)
                row.update({f'certificate_{key}':value for key,value in decision.certificate.items()})
                records.append(row)
                if decision.weights is None:
                    requests,models,probability = [],[],[]
                else:
                    requests,models = np.nonzero(decision.weights)
                    probability = decision.weights[requests,models].tolist()
                    requests,models = requests.tolist(),models.tolist()
                allocation = dict(mode=mode,point_index=index,parameter=float(value),status=decision.status,
                                  request_index=requests,model_index=models,probability=probability,
                                  certificate_json=json.dumps(decision.certificate,allow_nan=False))
                writer.write_table(pa.Table.from_pylist([allocation],schema=schema))
    points = pd.DataFrame(records)
    points.to_parquet(output/'operating_points.parquet',index=False)
    points.to_csv(output/'operating_points.csv',index=False)
    primary = {'MCR':['regret','OA'],'ICR':['IBVR','IBVM','FQR','FSE'],'ACR':['AOG','ABV','ABU']}
    summaries = []
    for mode,keys in primary.items():
        block = points[points['mode'].eq(mode)]
        record = dict(mode=mode,**errors,points=len(block),assigned_points=int(block.assigned.sum()))
        for key in keys:
            valid = block[key].dropna()
            record[key] = float(valid.mean()) if len(valid) else None
            record[key+'_defined_points'] = len(valid)
        if mode=='MCR':
            record['PIR_lambda'] = integrated_preference_regret(block.regret.to_numpy())
            if predictions.raw_cost is not None:
                record['PIR_alpha'] = float(normalized_pir(predictions.quality,predictions.raw_cost,truth.quality,truth.cost))
            record['PIR'] = record['PIR_alpha' if config.pir_definition=='uniform_alpha_minmax_raw_cost' else 'PIR_lambda']
        summaries.append(record)
    pd.DataFrame(summaries).to_csv(output/'metrics.csv',index=False)
    manifest = dict(schema_version=2,mode_schema_version=MODE_SCHEMA_VERSION,run=metadata,protocol=asdict(config),query_ids=list(truth.query_ids),
                    model_ids=list(truth.model_ids),cost_unit=truth.cost_unit,physical_cost_scale=truth.physical_cost_scale,
                    assignment_format='Sparse row/model/probability coordinates for every parameter; reconstruct dense (N,M) by setting listed entries.',
                    elapsed_seconds=perf_counter()-started,python=platform.python_version(),
                    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','pyarrow']})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    (output/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')
    return summaries
