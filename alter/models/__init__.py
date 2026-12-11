from importlib import import_module
from omegaconf import DictConfig
_MODELS = {
    "GraphTransformer": ".transformer",
    "BrainNetCNN": ".brainnetcnn",
    "FBNETGEN": ".fbnetgen",
    "BrainNetworkTransformer": ".LRBGT",
    "BrainNetworkBallTransformer": ".GBGT",
    "BrainHGT": ".BrainHGT",
    "MWGBGT": ".MWGBGT",
}


def __getattr__(name):
    # GBGT experiments should not require unrelated baseline dependencies.
    if name not in _MODELS:
        raise AttributeError(name)
    value = getattr(import_module(_MODELS[name], __name__), name)
    globals()[name] = value
    return value


def model_factory(config: DictConfig):
    if config.model.name in ["LogisticRegression", "SVC"]:
        return None
    import torch
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    return __getattr__(config.model.name)(config).to(device)
