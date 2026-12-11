# Adapted from https://github.com/foundation-model-research/Kairos (Apache License 2.0).
# Modified by the pythia authors.
from transformers import AutoConfig, AutoModel

from .configuration_kairos import KairosConfig
from .modeling_kairos import KairosModel

AutoConfig.register("kairos", KairosConfig)
AutoModel.register(KairosConfig, KairosModel)

__all__ = ["KairosModel", "KairosConfig"]
