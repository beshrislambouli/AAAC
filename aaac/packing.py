"""Packed AAAC storage.

Per layer we store
  * 4-bit codes, two per byte
  * one scale per group (FP8 E4M3 for NVFP4, fp16 for INT4)
  * INT4 only: one 4-bit zero point per group (two per byte, as in AutoAWQ)
  * two BF16 tables of 15/16 entries (≤ 64 bytes)
  * the selection bits σ:
      S == g  ->  stored in the sign bit of the (always positive) scale: 0 extra bits
      S <  g  ->  bit-packed separately, 1/S extra bits per weight
"""

from __future__ import annotations

import torch

from .core import AAACResult


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    flat = codes.reshape(-1, codes.shape[-1])
    return ((flat[:, 1::2] << 4) | flat[:, 0::2]).to(torch.uint8).reshape(
        codes.shape[:-1] + (codes.shape[-1] // 2,))


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    lo, hi = packed & 0x0F, (packed >> 4) & 0x0F
    return torch.stack([lo, hi], -1).reshape(packed.shape[:-1] + (packed.shape[-1] * 2,))


def pack_bits(bits: torch.Tensor) -> torch.Tensor:
    N, n = bits.shape
    pad = (-n) % 8
    b = torch.nn.functional.pad(bits.to(torch.uint8), (0, pad)).reshape(N, -1, 8)
    w = (1 << torch.arange(8, device=bits.device)).to(torch.uint8)
    return (b * w).sum(-1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, n: int) -> torch.Tensor:
    b = torch.stack([(packed >> i) & 1 for i in range(8)], -1)
    return b.reshape(packed.shape[0], -1)[:, :n]


def _signed_scales(scale: torch.Tensor, sigma_per_group: torch.Tensor, as_fp8: bool):
    sgn = torch.where(sigma_per_group.bool(), -1.0, 1.0).to(scale.device)
    v = scale.float() * sgn
    return v.to(torch.float8_e4m3fn) if as_fp8 else v.to(torch.float16)


def pack(res: AAACResult) -> dict:
    m = res.meta
    codes = res.codes
    N = codes.shape[0]
    out = {"layout": m["layout"], "K": m["K"], "g": m["g"], "S": m["S"],
           "codebooks": torch.stack([cb.to(torch.bfloat16) for cb in res.codebooks]).cpu()}
    if m["layout"] == "nvfp4":
        assert m["S"] == m["g"], "NVFP4 packing implemented for S == g"
        out.update(codes=pack_nibbles(codes.reshape(N, -1, m["g"])).cpu(),
                   scales=_signed_scales(m["sc"], res.sigma, True).cpu(),
                   tensor_scale=float(m["ts"]), pad=m["pad"])
    else:
        g, S = m["g"], m["S"]
        z = m["zeros"].to(torch.uint8)                            # integers in [0, 15]
        if z.shape[-1] % 2:
            z = torch.nn.functional.pad(z, (0, 1))
        out.update(codes=pack_nibbles(codes.reshape(N, -1, g)).cpu(),
                   zeros=pack_nibbles(z).cpu(), n_groups=m["zeros"].shape[-1])
        if S == g:
            out["scales"] = _signed_scales(m["scales"], res.sigma, False).cpu()
        else:
            out["scales"] = m["scales"].half().cpu()
            out["sigma_bits"] = pack_bits(res.sigma).cpu()
    return out


def unpack(p: dict, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
    """Dequantize a packed layer back to a dense [N, K] weight."""
    cbs = p["codebooks"].float().to(device)
    codes = unpack_nibbles(p["codes"].to(device)).long()          # [N, n_groups, g]
    N, ng, g = codes.shape
    sc = p["scales"].to(device).float()
    if p["layout"] == "nvfp4" or p["S"] == g:
        sigma = (sc < 0).long()                                   # σ from the sign bit
        sc = sc.abs()
        sigma = sigma.unsqueeze(-1).expand(N, ng, g)
    else:
        S = p["S"]
        sigma = unpack_bits(p["sigma_bits"].to(device), p["K"] // S).long()
        sigma = sigma.reshape(N, ng, g // S, 1).expand(N, ng, g // S, S).reshape(N, ng, g)
    vals = torch.where(sigma.bool(), cbs[1][codes], cbs[0][codes])
    if p["layout"] == "nvfp4":
        W = (vals * sc.unsqueeze(-1)).reshape(N, -1) * p["tensor_scale"]
        W = W[:, :p["K"]]
    else:
        z = unpack_nibbles(p["zeros"].to(device))[:, :p["n_groups"]].float().unsqueeze(-1)
        W = ((vals - z) * sc.unsqueeze(-1)).reshape(N, -1)
    return W.to(dtype)


def packed_bits_per_weight(p: dict) -> float:
    n_w = p["codes"].numel() * 2
    bits = p["codes"].numel() * 8 + p["scales"].numel() * p["scales"].element_size() * 8
    bits += p["codebooks"].numel() * 16
    if "zeros" in p:
        bits += p["n_groups"] * p["codes"].shape[0] * 4
    if "sigma_bits" in p:
        bits += p["sigma_bits"].numel() * 8
    return bits / n_w
