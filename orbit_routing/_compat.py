"""Read historical P/B/G artifacts without changing their stored bytes.

Only input adapters use these aliases. Decisions and new artifacts use the
canonical names defined in modes.py.
"""
import re

from .modes import MODES

_OLD_MODES = {'P': 'MCR', 'B': 'ICR', 'G': 'ACR'}
_OLD_FIELDS = {
    'global_allocation': 'acr_allocation',
    'budget_fallback': 'icr_fallback',
    'budget_tie_break': 'icr_tie_break',
    'B_union': 'ICR_union',
    'G_union': 'ACR_union',
    'BG_union': 'ICR_ACR_union',
    'G_all_assigned': 'ACR_all_assigned',
    'G_all_GOG_defined': 'ACR_all_AOG_defined',
    'average_global_budget': 'average_aggregate_budget',
}
_OLD_METRICS = {'BVR': 'IBVR', 'BVM': 'IBVM', 'GOG': 'AOG', 'GBV': 'ABV', 'BU': 'ABU'}
_METRIC_ALIAS = re.compile(r'(?<![A-Za-z0-9])(BVR|BVM|GOG|GBV|BU)(?![A-Za-z0-9])')


def _read_metric_names(value):
    return _METRIC_ALIAS.sub(lambda match: _OLD_METRICS[match.group()], value)


def read_mode(value):
    """Normalize a serialized mode at an input boundary."""
    name = str(value).upper()
    name = _OLD_MODES.get(name, name)
    if name not in MODES:
        raise ValueError(f'Unknown routing mode {value!r}; choose MCR, ICR or ACR.')
    return name


def read_evaluation_config(values):
    result = dict(values)
    for old, new in _OLD_FIELDS.items():
        if old in result:
            if new in result and result[new] != result[old]:
                raise ValueError(f'Conflicting configuration fields: {old} and {new}.')
            result[new] = result.pop(old)
    if result.get('protocol_version') in ('orbit-pbg-v1', 'orbit-routing-v2'):
        result['protocol_version'] = 'cost-routing-v2'
    return result


def read_mode_frame(frame):
    """Adapt old table labels in memory; never overwrite the input table."""
    frame = frame.rename(columns=lambda name: _read_metric_names(_OLD_FIELDS.get(name, name))).copy()
    if 'mode' in frame:
        frame['mode'] = frame['mode'].map(read_mode)
    return frame


def read_study_manifest(manifest):
    """Normalize the protocol label copied into newly trained study manifests."""
    manifest = dict(manifest)
    if manifest.get('protocol_version') in ('orbit-pooled-bg-v1', 'orbit-study-v2'):
        manifest['protocol_version'] = 'cost-routing-study-v2'
    return manifest


def read_mode_description(text):
    """Adapt the scenario descriptions in historical result metadata."""
    return _read_metric_names(re.sub(r'\b[PBG]\b', lambda match: _OLD_MODES[match.group()], text))


def read_analysis_metadata(metadata):
    metadata = dict(metadata)
    if 'parameter_grids' in metadata:
        metadata['parameter_grids'] = {
            seed: {read_mode(mode): grid for mode, grid in grids.items()}
            for seed, grids in metadata['parameter_grids'].items()
        }
    for field in ('budget_rule', 'oracle_curve', 'oracle_metric'):
        if field in metadata:
            metadata[field] = read_mode_description(metadata[field])
    return metadata
