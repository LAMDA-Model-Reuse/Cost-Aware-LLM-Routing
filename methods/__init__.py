"""Router classes loaded on demand; importing a registry does not load models."""
from importlib import import_module

_EXPORTS = {
    'BaseRouter':'base', 'MLPRouter':'mlp', 'Avengers':'Avengers',
    'AvengersPro':'AvengersPro', 'MIRT':'MIRT', 'NIRT':'NIRT',
    'GraphRouter':'GraphRouter', 'RouterDC':'RouterDC', 'HybridLLM':'HybridLLM',
    'Eagle':'Eagle', 'EmbedLLM':'EmbedLLM', 'kNNRouter':'kNNRouter',
    'SVMRouter':'SVMRouter', 'RouteLLM_SWRanking':'RouteLLM',
    'RouteLLM_MF':'RouteLLM', 'RouteLLM_BERT':'RouteLLM', 'OmniRouter':'OmniRouter',
    'RMSoftmax':'CausalRouter', 'RMClassification':'CausalRouter', 'RMInterval':'CausalRouter',
    'EquiRouter':'EquiRouter', 'OracleRouter':'oracle', 'TRouter':'TRouter',
    'UniRoute':'UniRoute', 'InferenceDynamics':'InferenceDynamics', 'ModelSAT':'ModelSAT',
    'ProfileRouter':'ProfileRouter', 'CarrotRouter':'CarrotRouter',
    'EARAMRouter':'EARAMRouter', 'RouteFMRouter':'RouteFM', 'SaveRouter':'SaveRouter',
    'LMCircuitRouter':'LMCircuit',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(import_module(f'{__name__}.{_EXPORTS[name]}'), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
