"""AAAC: Activation-Aware Adaptive Codebooks for 4-bit LLM weight quantization."""

__version__ = "1.0.0"
__all__ = ["aaac_nvfp4", "aaac_int4", "AAACResult"]


def __getattr__(name):          # keep ``import aaac`` light (no Triton / transformers import)
    if name in __all__:
        from . import core
        return getattr(core, name)
    raise AttributeError(name)
