"""Model loading and weight snapshot / restore."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import iter_quant_linears


def default_dtype(layout: str):
    """BF16 for the NVFP4 layout, FP16 for INT4 (AutoAWQ's dtype)."""
    return torch.bfloat16 if layout == "nvfp4" else torch.float16


def load(model_name: str, dtype=torch.bfloat16, device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=device)
    model.eval()
    return model


def load_tok(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def snapshot_weights(model, device="cpu"):
    """Copy of every quantizable linear weight (kept on ``device``)."""
    return {n: m.weight.data.to(device, copy=True) for n, m in iter_quant_linears(model)}


def restore_weights(model, snap):
    for n, m in iter_quant_linears(model):
        if n in snap:
            m.weight.data.copy_(snap[n])
