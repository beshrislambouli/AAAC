"""AWQ per-channel scale search, used by the NVFP4 "AWQ" baseline.

    s = mean_t |x_t|^alpha,  alpha in linspace(0, 1, 20),  W^ = Q(W * s) / s,
    alpha* = argmin || X W^T - X W^T_q ||^2      (per layer, no weight clipping)

The INT4-g128 AWQ baseline uses the official AutoAWQ package instead
(``scripts/autoawq_baseline.py``).
"""
import torch


@torch.no_grad()
def awq_alpha(W, X, quant_fn, n_grid: int = 20):
    """Best alpha and the corresponding per-input-channel scale s (in W's dtype)."""
    Xf = X.float()
    Y = Xf @ W.float().T
    sx = Xf.abs().mean(0).clamp(min=1e-12)
    best, best_a = float("inf"), 0.0
    for a in torch.linspace(0, 1, n_grid):
        a = a.item()
        s = sx.pow(a).to(W.dtype)
        Wq = (quant_fn(W * s.unsqueeze(0)).float() / s.float().unsqueeze(0)).to(W.dtype)
        err = (Xf @ Wq.float().T - Y).pow(2).sum().item()
        if err < best:
            best, best_a = err, a
    return best_a, sx.pow(best_a).to(W.dtype)


@torch.no_grad()
def awq_grid(W, X, quant_fn, n_grid: int = 20):
    _, s = awq_alpha(W, X, quant_fn, n_grid)
    return (quant_fn(W * s.unsqueeze(0)).float() / s.float().unsqueeze(0)).to(W.dtype)
