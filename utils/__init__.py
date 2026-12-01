"""Compatibility exports without eager dataset, encoder or training dependencies."""
from importlib import import_module

_EXPORTS = {
    **dict.fromkeys(['BaseDatasetLoader','RouterbenchLoader','MixinstructLoader',
                    'MMRBenchLoader','RouterEvalLoader','LLMRouterBenchLoader',
                    'XRouteBenchLoader','MMRBenchV2Loader','R2BenchLoader','VLRouterBenchLoader',
                    'register_loader','get_loader','download_dataset','safe_extract_tar','safe_extract_zip'], 'data'),
    **dict.fromkeys(['MLP','MIRTNet','NIRTNet','PosLinear','KMeansWrapper','EdgeGNN','irt2pl','init_model'], 'build_model'),
    **dict.fromkeys(['Embedder','EmbedderRegistry','TEXT_EMBEDDERS','IMAGE_EMBEDDERS','JOINT_EMBEDDERS',
                    'CreateTextEmbedder','CreateImageEmbedder','CreateOpenLLM_MiniLM_L6_V2',
                    'CreateLongformerBase4096','CreateBGEBaseEnV15','CreateQwen3_Embedding_8B',
                    'CreateQwen3_Embedding_0_6B','CreateCLIP_ViT_B_16_text','CreateCLIP_ViT_B_16_image'], 'embedding'),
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
