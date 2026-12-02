"""Compute energy and carbon labels from output tokens and explicit model mappings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .._artifacts import transactional_output
from .archive import sha256


def energy_costs(frame, mapping, profiles, *, carbon_intensity=400.0, scale=None):
    """Normalize by the complete retained dataset's maximum energy, or a supplied scale."""
    if frame.empty:
        raise ValueError('Energy input must contain at least one row.')
    if mapping.benchmark_model_id.duplicated().any() or profiles.energy_profile.duplicated().any():
        raise ValueError('Model IDs and energy profile IDs must be unique.')
    if not mapping.match.isin(['same_model', 'proxy']).all():
        raise ValueError('Energy mappings must declare same_model or proxy.')
    if not mapping.energy_profile.isin(profiles.energy_profile).all():
        raise ValueError('An energy mapping references an unknown profile.')
    catalog = mapping.merge(profiles, on='energy_profile', validate='many_to_one', sort=False)
    direct = catalog.match.eq('same_model')
    if not catalog.loc[direct, 'full_model_id'].str.casefold().equals(
            catalog.loc[direct, 'measurement_model_id'].str.casefold()):
        raise ValueError('A same_model mapping must refer to the exact measured model.')
    coefficients = pd.to_numeric(catalog.j_per_output_token, errors='coerce').to_numpy(float)
    if not np.isfinite(coefficients).all() or np.any(coefficients <= 0):
        raise ValueError('Energy coefficients must be finite and positive.')
    catalog['j_per_output_token'] = coefficients
    factors = frame.model_id.map(catalog.set_index('benchmark_model_id').j_per_output_token)
    if factors.isna().any():
        raise ValueError('Every input model must have an explicit energy mapping.')
    tokens = pd.to_numeric(frame.completion_tokens, errors='coerce').to_numpy(float)
    if not np.isfinite(tokens).all() or np.any(tokens <= 0) or np.any(tokens != np.floor(tokens)):
        raise ValueError('Completion tokens must be finite positive integers.')
    if not np.isfinite(carbon_intensity) or carbon_intensity <= 0:
        raise ValueError('Carbon intensity must be finite and positive.')
    energy = tokens * factors.to_numpy(float)
    if not np.isfinite(energy).all():
        raise ValueError('Computed energy exceeds the supported numeric range.')
    scale = float(energy.max()) if scale is None else float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Energy normalization scale must be finite and positive.')
    result = frame.copy()
    result['energy_j'] = energy
    result['carbon_g'] = energy / 3600000 * carbon_intensity
    result['cost'] = energy / scale
    result['physical_cost'] = result['cost'] * scale
    return result, scale


@transactional_output
def write_energy_costs(source, output, *, mapping, profiles, carbon_intensity=400.0, scale=None):
    """Write a labeled Parquet table and the coefficient provenance used to compute it."""
    source, output, mapping, profiles = map(Path, (source, output, mapping, profiles))
    frame, scale = energy_costs(pd.read_parquet(source), pd.read_csv(mapping), pd.read_csv(profiles),
                               carbon_intensity=carbon_intensity, scale=scale)
    output.mkdir(parents=True, exist_ok=False)
    target = output / 'costs.parquet'
    frame.to_parquet(target, index=False)
    manifest = dict(schema_version=1, cost_unit='J', physical_cost_scale=scale,
                    carbon_intensity_gco2e_per_kwh=carbon_intensity,
                    energy_label='completion_tokens * j_per_output_token',
                    carbon_label='energy_j / 3600000 * carbon_intensity_gco2e_per_kwh',
                    normalization='energy_j / physical_cost_scale',
                    source_sha256=sha256(source), mapping_sha256=sha256(mapping),
                    profiles_sha256=sha256(profiles), artifact_hashes={'costs.parquet': sha256(target)})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(output=str(output), rows=len(frame), physical_cost_scale=scale)
