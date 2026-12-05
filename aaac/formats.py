"""4-bit weight formats: NVFP4 (groups of 16, FP8 group scales) and asymmetric INT4 (groups of 128).

NVFP4 group setup (``NVFP4Groups``), used by AAAC in the NVFP4 layout
  ts  = max|W| / (480 * 6)                 per-tensor FP32 scale
  W~  = W / ts, grouped by 16 along the input dimension
  sc  = round_to_E4M3(max|group| / 6)      per-group scale (positive)
  w~  = W~ / sc   in [-6, 6]               normalized weights

  The scale grid is the E4M3 value set with all exponent codes (largest value 480);
  ``e4m3_max=448`` restricts it to OCP E4M3.

INT4 group setup (``INT4Groups``): AutoAWQ's asymmetric zero-point scheme
  s = (max - min).clamp(1e-5) / 15,  z = clamp(-round(min / s), 0, 15)
  w~ = W / s + z  in [0, 15]  (continuous, before rounding)
  RTN:  w^ = (clamp(round(W/s) + z, 0, 15) - z) * s

Baselines
  nvfp4_rtn   NVFP4 round-to-nearest ("static 6" scale rule, as in the fouroversix package)
  if4         IF4: per group of 16, FP4 (E2M1) or a scaled INT4 grid, lower MSE wins
  int4_rtn    INT4-g128 asymmetric RTN (AutoAWQ's pseudo-quantization)
"""

from __future__ import annotations

import torch
import torch.nn as nn

FP4_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3_grid(max_val: float = 480.0) -> torch.Tensor:
    """Positive FP8 E4M3 values (subnormals included) up to ``max_val``."""
    n_exp, n_man = 4, 3
    bias = 2 ** (n_exp - 1) - 1
    vals = set()
    for m in range(2 ** n_man):
        vals.add((2.0 ** (1 - bias)) * (m / 2 ** n_man))
    for e in range(1, 2 ** n_exp):
        for m in range(2 ** n_man):
            vals.add((2.0 ** (e - bias)) * (1.0 + m / 2 ** n_man))
    return torch.tensor(sorted(v for v in vals if 0 < v <= max_val), dtype=torch.float32)


def nearest(x: torch.Tensor, cb: torch.Tensor, return_idx=False):
    """Nearest entry of the ascending table ``cb`` for every element (lowest index on ties)."""
    M = cb.numel()
    i = torch.bucketize(x, (cb[1:] + cb[:-1]) * 0.5)
    best = i
    bd = (x - cb[i]).abs()
    for off in (-1, 1):
        j = (i + off).clamp_(0, M - 1)
        dj = (x - cb[j]).abs()
        better = (dj < bd) | ((dj == bd) & (j < best))
        best = torch.where(better, j, best)
        bd = torch.where(better, dj, bd)
    return best.to(torch.uint8) if return_idx else cb[best]


def round_to_grid(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Nearest value of the ascending ``grid``."""
    return nearest(x, grid.to(x.device, x.dtype))


# ─────────────────────────────── NVFP4 ───────────────────────────────

class NVFP4Groups:
    """Normalized view of a weight matrix in the NVFP4 layout."""

    def __init__(self, W: torch.Tensor, group_size: int = 16, e4m3_max: float = 480.0):
        N, K = W.shape
        Wf = W.float()
        grid = e4m3_grid(e4m3_max).to(W.device)
        self.ts = max(Wf.abs().max().item() / (grid.max().item() * 6.0), 1e-12)
        Ws = Wf / self.ts
        self.pad = (group_size - K % group_size) % group_size
        if self.pad:
            Ws = nn.functional.pad(Ws, (0, self.pad))
        self.N, self.K, self.g = N, K, group_size
        self.Wg = Ws.reshape(N, -1, group_size)                          # tensor-scaled weights
        self.sc = round_to_grid((self.Wg.abs().amax(-1) / 6.0).clamp(min=grid[0].item()), grid)
        self.Wn = self.Wg / self.sc.unsqueeze(-1).clamp(min=1e-12)      # normalized, in [-6, 6]

    def to_weight(self, Wg_hat: torch.Tensor, dtype) -> torch.Tensor:
        W = Wg_hat.reshape(self.N, -1) * self.ts
        if self.pad:
            W = W[:, :self.K]
        return W.to(dtype)


def nvfp4_rtn(W: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest NVFP4 ("static 6" scale rule), BF16 output.

    The same operations as the PyTorch reference of the ``fouroversix`` package
    (``quantize_to_fp4`` with ``ScaleRule.static_6`` followed by ``dequantize``), bit for bit:
      amax = max|W|,  group scale = E4M3(max|group| / 6 * 2688 / amax),
      values = E2M1 rounding of W / (scale * amax / 2688)  (round half to even),
      W^ = values * scale * amax / 2688.
    """
    s = W.shape
    x = W.reshape(-1, s[-1]).to(torch.bfloat16)
    pad = (-x.shape[1]) % 16
    if pad:
        x = nn.functional.pad(x, (0, pad))
    amax = x.abs().max().float()
    if amax == 0:
        return torch.zeros_like(W)
    blocks = x.reshape(-1, 16).float()
    full = torch.tensor(6.0 * 448.0, dtype=torch.float32, device=x.device)
    encode = full / amax
    scales = (blocks.abs().amax(-1) / torch.tensor(6.0, device=x.device) * encode).to(torch.float8_e4m3fn)
    decode = 1 / (full / amax)
    sf = scales.float().unsqueeze(1)
    scaled = torch.where(sf != 0, blocks * (1 / (decode * sf)), 0.0)
    a = scaled.abs()
    q = scaled.sign() * torch.where(a < 2, torch.round(2 * a) / 2,
                                    torch.where(a < 4, torch.round(a), 2 * torch.round(a / 2)))
    out = q.to(torch.float16) * scales.to(torch.float16).unsqueeze(1)
    out = (out.float() * amax / (6 * 448)).to(torch.bfloat16)
    out = out.reshape(x.shape)[:, : s[-1]]
    return out.reshape(s).to(W.dtype)


def fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest FP4 E2M1 value; exact midpoints go to the smaller magnitude."""
    vals = torch.tensor(FP4_POS, device=x.device, dtype=x.dtype)
    bounds = (vals[1:] + vals[:-1]) / 2
    sign = torch.where(x < 0, -1.0, 1.0).to(x.dtype)
    return sign * vals[torch.bucketize(x.abs(), bounds)]


def _nvfp4_native_parts(W: torch.Tensor, group_size: int = 16):
    N, K = W.shape
    Wf = W.float()
    alpha = Wf.abs().max().clamp(min=1e-12) / (6.0 * 448.0)
    Ws = Wf / alpha
    pad = (group_size - K % group_size) % group_size
    if pad:
        Ws = nn.functional.pad(Ws, (0, pad))
    Wg = Ws.reshape(N, -1, group_size)
    delta = (Wg.abs().amax(-1).clamp(min=1e-12) / 6.0).to(torch.float8_e4m3fn).float()
    Wn = Wg / delta.unsqueeze(-1).clamp(min=1e-12)
    return Wf, alpha, pad, Wg, delta, Wn


def nvfp4_native(W: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Pure-PyTorch NVFP4 RTN (OCP E4M3 tensor scale, float8 group scale, nearest E2M1)."""
    N, K = W.shape
    Wf, alpha, pad, Wg, delta, Wn = _nvfp4_native_parts(W, group_size)
    Wq = fp4_e2m1(Wn) * delta.unsqueeze(-1) * alpha
    return Wq.reshape(N, -1)[:, :K].to(W.dtype)


def if4(W: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """IF4 (Cook et al., 2026).

    On the NVFP4 group setup of ``nvfp4_native``, every group of 16 is quantized both with
    FP4 E2M1 and with the scaled INT4 grid (round(w~ * 7/6) clamped to [-7, 7], times 6/7);
    the one with the lower (unweighted) squared error is kept.
    """
    N, K = W.shape
    Wf, alpha, pad, Wg, delta, Wn = _nvfp4_native_parts(W, group_size)
    Worig = nn.functional.pad(Wf, (0, pad)).reshape(N, -1, group_size) if pad else Wf.reshape(N, -1, group_size)
    a = fp4_e2m1(Wn) * delta.unsqueeze(-1) * alpha
    b = torch.clamp(torch.round(Wn * (7.0 / 6.0)), -7, 7) * (6.0 / 7.0) * delta.unsqueeze(-1) * alpha
    use_int = ((b - Worig) ** 2).sum(-1) < ((a - Worig) ** 2).sum(-1)
    Wq = torch.where(use_int.unsqueeze(-1), b, a).reshape(N, -1)[:, :K]
    return Wq.to(W.dtype)


# ─────────────────────────────── INT4 (asymmetric) ───────────────────────────────

class INT4Groups:
    """AutoAWQ-style asymmetric INT4 groups of size g (default 128)."""

    def __init__(self, W: torch.Tensor, group_size: int = 128):
        N, K = W.shape
        assert K % group_size == 0, f"K={K} not divisible by {group_size}"
        Wf = W.float()
        self.N, self.K, self.g = N, K, group_size
        self.Wg = Wf.reshape(N, K // group_size, group_size)
        mx = self.Wg.amax(-1, keepdim=True)
        mn = self.Wg.amin(-1, keepdim=True)
        self.scales = (mx - mn).clamp(min=1e-5) / 15
        self.zeros = (-torch.round(mn / self.scales)).clamp_(0, 15)
        self.Wn = self.Wg / self.scales + self.zeros


def int4_rtn(W: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """INT4-g128 asymmetric RTN (identical to AutoAWQ's ``pseudo_quantize_tensor``)."""
    G = INT4Groups(W, group_size)
    q = torch.clamp(torch.round(G.Wg / G.scales) + G.zeros, 0, 15)
    return ((q - G.zeros) * G.scales).reshape(G.N, G.K).to(W.dtype)
