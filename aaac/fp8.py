"""W4A8 simulation: per-tensor FP8-E4M3 activation quantization.

A forward pre-hook on *every* ``nn.Linear`` (lm_head included) quantizes the layer's input
with a dynamic per-tensor scale amax/448.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn


def quantize_act_fp8(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().max().clamp(min=1e-12) / 448.0
    return ((x / scale).to(torch.float8_e4m3fn).float() * scale).to(x.dtype)


@contextmanager
def fp8_activations(model, module_types=(nn.Linear,)):
    hooks = [m.register_forward_pre_hook(lambda mod, inp: (quantize_act_fp8(inp[0]),) + inp[1:])
             for m in model.modules() if isinstance(m, module_types)]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
