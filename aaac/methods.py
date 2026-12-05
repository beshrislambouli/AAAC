"""Per-layer quantization methods, by name.

Every method maps (W, I, X) -> W^, where I is the per-input-channel activation importance
sum_t x_t^2 and X the raw calibration inputs of the layer (only AWQ needs X).

NVFP4 layout, groups of 16:
    nvfp4_rtn      NVFP4 round-to-nearest
    if4            IF4: per group, FP4 or scaled INT4, lower MSE wins
    awq            AWQ per-channel scaling, then NVFP4 RTN
    aaac           AAAC with two 15-entry tables, selection group S = 16

INT4 layout (asymmetric, groups of 128):
    int4_rtn       INT4 RTN (AutoAWQ convention)
    aaac_s128      AAAC with two 16-entry tables, S = 128 (sigma stored in the scale's sign)
    aaac_s16       AAAC, S = 16 (+1/16 bit per weight); also aaac_s32, aaac_s64
    (the official AutoAWQ baseline is scripts/autoawq_baseline.py)
"""

from __future__ import annotations

from . import core, formats
from .awq import awq_grid

CALIBRATION_FREE = ("full", "nvfp4_rtn", "if4", "int4_rtn")


def get_method(name: str, n_outer: int = 10, n_inner: int = 30):
    """Return ``(fn(W, I, X) -> W^, needs_inputs)``."""
    def aaac16(W, I):
        return core.aaac_nvfp4(W, I, n_outer=n_outer, n_inner=n_inner).W_hat

    def aaac128(S):
        return lambda W, I: core.aaac_int4(W, I, S=S, n_outer=n_outer, n_inner=n_inner).W_hat

    table = {
        "nvfp4_rtn": (lambda W, I, X: formats.nvfp4_rtn(W), False),
        "if4": (lambda W, I, X: formats.if4(W), False),
        "awq": (lambda W, I, X: awq_grid(W, X, formats.nvfp4_rtn), True),
        "aaac": (lambda W, I, X: aaac16(W, I), False),
        "int4_rtn": (lambda W, I, X: formats.int4_rtn(W), False),
    }
    for S in (16, 32, 64, 128):
        table[f"aaac_s{S}"] = (lambda W, I, X, S=S: aaac128(S)(W, I), False)
    if name not in table:
        raise KeyError(f"unknown method {name}; choose from {sorted(table) + ['full']}")
    return table[name]


def gap_recovery(full: float, rtn: float, method: float) -> float:
    """Share of the RTN perplexity gap closed: (PPL_RTN - PPL_method) / (PPL_RTN - PPL_full) * 100."""
    return (rtn - method) / (rtn - full) * 100 if rtn != full else float("nan")
