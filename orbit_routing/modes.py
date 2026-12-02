"""Canonical names shared by routing decisions and result writers."""

MODES = ('MCR', 'ICR', 'ACR')
MODE_SCHEMA_VERSION = 2
MODE_LABELS = {
    'MCR': 'Marginal-Cost Routing',
    'ICR': 'Individual-Cost Routing',
    'ACR': 'Aggregate-Cost Routing',
}
