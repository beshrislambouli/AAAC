"""AAAC: Activation-Aware Adaptive Codebooks.

One learner serves both layouts:

    reconstruction   w^ = (T_sigma[c] - z) * s
    importance       I_k = sum_t x_{t,k}^2                         (per input channel)
    selection        sigma_j = argmin_r sum_k I_jk (w_jk - w^_jk(T_r))^2
    table update     T_r[i] <- sum_{V_ri} I w~ / sum_{V_ri} I      (activation-weighted 1-D k-means)

* NVFP4 (g=16):  w~ = W/(ts*sc) in [-6,6], z = 0, s = sc*ts, two 15-entry tables,
                 selection group S = g = 16, so sigma fits in the sign bit of sc.
* INT4  (g=128): w~ = W/s + z in [0,15] (AutoAWQ scale/zero), two 16-entry tables,
                 selection group S in {16, ..., 128}; with S = 128 sigma fits in the sign of s.

The tables start from quantiles of a strided subsample of <= 3M normalized weights (T1 shifted
by half a quantile step).  Each outer iteration assigns every selection group to the table with
the lowest weighted reconstruction error, then runs ``n_inner`` k-means steps per table on the
weights assigned to it (weighted by I; empty cells keep their value).  The final tables are
rounded to BF16 and sigma is recomputed with the rounded tables.

1-D k-means is done on sorted data: the cells of an ascending table are contiguous ranges of
the sorted weights, so a k-means step only needs the cell boundaries (binary search) and prefix
sums of w and v*w.  The weights of a layer are sorted once; the prefix sums are rebuilt per
table in every outer iteration.  On a GPU the per-weight passes and the k-means loop run as
Triton kernels (``aaac/kernels.py``); on a CPU the same steps run in PyTorch.  Results are
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn

from .formats import NVFP4Groups, INT4Groups, nearest
from . import kernels

MAX_INIT = 3_000_000


@dataclass
class AAACResult:
    W_hat: torch.Tensor              # dequantized weight [N, K] (model dtype)
    codebooks: List[torch.Tensor]    # BF16-rounded tables (float32 tensors), each [M], ascending
    sigma: torch.Tensor              # selection bits [N, n_sel] (uint8)
    codes: torch.Tensor              # 4-bit indices [N, n_sel, S] (uint8)
    meta: dict


def init_tables(Wn: torch.Tensor, n_values: int, n_codebooks: int = 2) -> List[torch.Tensor]:
    """T0 = evenly spaced quantiles over the full range, T_r shifted by r/n_codebooks of a
    quantile step."""
    flat = Wn.reshape(-1)
    if flat.numel() > MAX_INIT:
        step = flat.numel() // MAX_INIT
        flat = flat[::step][:MAX_INIT]
    srt = flat.sort().values
    n_s = srt.numel()
    step_size = (n_s - 1) / (n_values - 1)
    tables = []
    for r in range(n_codebooks):
        shift = int(step_size * r / n_codebooks)
        idx = torch.linspace(shift, n_s - 1, n_values).long().clamp(0, n_s - 1).to(Wn.device)
        tables.append(srt[idx].clone())
    return tables


def _cell_bounds(v: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """For ascending tables ``cb`` [R, M] and ascending values ``v`` [n], the index in ``v``
    of every cell boundary ([R, M-1]): v[b[r, i]:] is nearest to an entry > i (lowest index on
    ties).  The midpoint search is exact up to float rounding at the midpoint, which the check
    of the two neighbouring values corrects."""
    lo, hi = cb[:, :-1], cb[:, 1:]
    n = v.numel()
    b = torch.searchsorted(v, (lo + hi) * 0.5, right=True)
    p = v[(b - 1).clamp(min=0)]                       # last value of the lower cell
    move_l = (b > 0) & ((p - hi).abs() < (p - lo).abs())
    q = v[b.clamp(max=n - 1)]                         # first value of the upper cell
    move_r = (b < n) & ~((q - hi).abs() < (q - lo).abs())
    return torch.where(move_l, torch.searchsorted(v, p, right=False),
                       torch.where(move_r, torch.searchsorted(v, q, right=True), b))


def weighted_kmeans_1d(v, cw, cvw, cpos, cb, n_iter):
    """Activation-weighted 1-D k-means of R tables at once on ascending values ``v`` [n].

    ``cw`` / ``cvw`` (float64) and ``cpos`` (int): [R, n+1] prefix sums, each row starting with
    0, of w, of v*w and of the number of elements with w > 0, over table r's elements
    (``SortedLayer.prefix``).  ``cb`` is [R, M] ascending.  A cell is updated iff it holds an
    element with w > 0.  Returns the [R, M] sorted tables.
    """
    if kernels.HAVE_TRITON and v.is_cuda:
        return kernels.kmeans_sorted(v, cw, cvw, cpos, cb, n_iter)
    R = cb.shape[0]
    n = v.numel()
    zero = torch.zeros(R, 1, dtype=torch.long, device=v.device)
    last = torch.full((R, 1), n, dtype=torch.long, device=v.device)
    for _ in range(n_iter):
        e = torch.cat([zero, _cell_bounds(v, cb), last], 1)
        c = cw.gather(1, e[:, 1:]) - cw.gather(1, e[:, :-1])
        s = cvw.gather(1, e[:, 1:]) - cvw.gather(1, e[:, :-1])
        k = cpos.gather(1, e[:, 1:]) - cpos.gather(1, e[:, :-1])
        upd = (k > 0) & (c > 0)
        cb = torch.where(upd, (s / torch.where(upd, c, 1.0)).float(), cb)
    return cb.sort(-1).values


class SortedLayer:
    """Normalized weights of one layer sorted once, with their importance and group id."""

    def __init__(self, Wn: torch.Tensor, imp: torch.Tensor):
        self.v, perm = Wn.reshape(-1).sort()
        self.S = Wn.shape[-1]
        if imp.dim() == 3 and imp.stride(0) == 0:     # same importance for every row
            base = imp[0].reshape(-1)
            self.w = base[perm % base.numel()].float()
        else:
            self.w = imp.expand_as(Wn).reshape(-1)[perm].float()
        self.grp = (perm // self.S).to(torch.int32)
        del perm

    def prefix(self, asg: torch.Tensor, R: int):
        """``asg``: table of every selection group.  Returns the prefix sums used by
        ``weighted_kmeans_1d`` and the number of weights assigned to every table."""
        asg = asg.reshape(-1).to(torch.uint8).contiguous()
        if kernels.HAVE_TRITON and self.v.is_cuda:
            cw, cvw, cpos, cnt = kernels.prefix(self.v, self.w, self.grp, asg, R)
            return cw, cvw, cpos, cnt * self.S
        a = asg[self.grp.long()]
        n = self.v.numel()
        w64, vw = self.w.double(), (self.v * self.w).double()
        cw = torch.zeros(R, n + 1, dtype=torch.float64, device=self.v.device)
        cvw = torch.zeros_like(cw)
        cpos = torch.zeros(R, n + 1, dtype=torch.int64, device=self.v.device)
        cnt = []
        for r in range(R):
            keep = a == r
            torch.cumsum(torch.where(keep, w64, 0.0), 0, out=cw[r, 1:])
            torch.cumsum(torch.where(keep, vw, 0.0), 0, out=cvw[r, 1:])
            torch.cumsum((keep & (self.w > 0)).long(), 0, out=cpos[r, 1:])
            cnt.append(keep.sum())
        return cw, cvw, cpos, torch.stack(cnt)


def _group_errors_torch(Wn, T, s, z, imp, tables, err_factors=()):
    errs, deqs = [], []
    for cb in tables:
        d = (nearest(Wn, cb) - z) * s
        e = (T - d).pow(2) * imp
        for f in err_factors:
            e = e * f
        errs.append(e.sum(-1))
        deqs.append(d)
    return torch.stack(errs, -1), deqs


def group_errors(Wn, T, s, z, imp, tables, err_factors=()):
    """[N, n_sel, R]: activation-weighted reconstruction error of every selection group with
    every table.  ``err_factors``: scalars multiplied into the error before the group sum (the
    NVFP4 layout uses (ts, ts), i.e. the error in the original weight units)."""
    if kernels.usable(Wn, imp):
        return kernels.group_errors(Wn, T, s, z, imp, tables, err_factors)
    return _group_errors_torch(Wn, T, s, z, imp, tables, err_factors)[0]


def learn_tables(Wn, T, s, z, imp, n_values, n_codebooks=2, n_outer=10, n_inner=30,
                 tables: Optional[List[torch.Tensor]] = None, callback=None, err_factors=()):
    """Alternating optimisation of the tables.

    All tensors are in the selection-group view [N, n_sel, S]: ``Wn`` normalized weights, ``T``
    the target weights, ``s``/``z`` broadcastable scale / zero point, ``imp`` importance (an
    expanded view is fine).  ``callback(outer_idx, tables)`` is called after every outer
    iteration.
    """
    if tables is None:
        tables = init_tables(Wn, n_values, n_codebooks)
    TB = torch.stack([t.sort().values for t in tables])
    L = SortedLayer(Wn, imp)
    for t in range(n_outer):
        asg = group_errors(Wn, T, s, z, imp, list(TB), err_factors).argmin(-1)   # assignment
        cw, cvw, cpos, cnt = L.prefix(asg, n_codebooks)                         # table update
        new = weighted_kmeans_1d(L.v, cw, cvw, cpos, TB, n_inner)
        TB = torch.where((cnt >= n_values).unsqueeze(1), new, TB)
        del cw, cvw, cpos
        if callback is not None:
            callback(t + 1, list(TB))
    return list(TB)


def finalize(Wn, T, s, z, imp, tables, err_factors=()):
    """Round the tables to BF16, recompute sigma, build codes and W^."""
    tables = [cb.to(torch.bfloat16).float().sort().values for cb in tables]
    if kernels.usable(Wn, imp):
        sigma = kernels.group_errors(Wn, T, s, z, imp, tables, err_factors).argmin(-1)
        codes, W_hat = kernels.apply_selection(Wn, s, z, tables, sigma)
        return tables, sigma.to(torch.uint8), codes, W_hat
    errs, deqs = _group_errors_torch(Wn, T, s, z, imp, tables, err_factors)
    sigma = errs.argmin(-1)
    W_hat = torch.zeros_like(deqs[0])
    codes = torch.zeros(Wn.shape, dtype=torch.uint8, device=Wn.device)
    for r, cb in enumerate(tables):
        m = sigma == r
        W_hat[m] = deqs[r][m]
        if m.any():
            codes[m] = nearest(Wn[m], cb, return_idx=True)
    return tables, sigma.to(torch.uint8), codes, W_hat


def _sel_importance(importance: torch.Tensor, n_cols: int, S: int, device) -> torch.Tensor:
    I = importance.float().to(device)
    if I.numel() < n_cols:
        I = nn.functional.pad(I, (0, n_cols - I.numel()))
    return I.reshape(n_cols // S, S)


# ───────────────────────────── public API ─────────────────────────────

@torch.no_grad()
def aaac_nvfp4(W: torch.Tensor, importance: Optional[torch.Tensor], n_outer=10, n_inner=30,
               n_codebooks=2, group_size=16, e4m3_max=480.0, callback=None) -> AAACResult:
    """AAAC in the NVFP4 layout (g = S = 16, 15-entry tables).

    ``W``: [N, K] weight; ``importance``: [K] per-input-channel sum of squared activations
    (None = uniform)."""
    G = NVFP4Groups(W, group_size, e4m3_max)
    N, ng, S = G.Wn.shape
    if importance is None:
        imp = torch.ones(ng, S, device=W.device)
    else:
        imp = _sel_importance(importance, ng * S, S, W.device)
    imp = imp.unsqueeze(0).expand(N, ng, S)
    s = G.sc.unsqueeze(-1)
    z = torch.zeros((), device=W.device)
    tables = learn_tables(G.Wn, G.Wg, s, z, imp, n_values=15, n_codebooks=n_codebooks,
                          n_outer=n_outer, n_inner=n_inner, callback=callback, err_factors=(G.ts, G.ts))
    tables, sigma, codes, Wg_hat = finalize(G.Wn, G.Wg, s, z, imp, tables, err_factors=(G.ts, G.ts))
    return AAACResult(G.to_weight(Wg_hat, W.dtype), tables, sigma, codes,
                      dict(layout="nvfp4", ts=G.ts, sc=G.sc, pad=G.pad, K=G.K, g=group_size,
                           S=group_size, e4m3_max=e4m3_max))


@torch.no_grad()
def aaac_int4(W: torch.Tensor, importance: Optional[torch.Tensor], S: int = 16, n_outer=10,
              n_inner=30, n_codebooks=2, group_size=128, callback=None) -> AAACResult:
    """AAAC in the asymmetric INT4 layout (g=128, 16-entry tables, selection group S).

    ``W``: [N, K] weight; ``importance``: [K] per-input-channel sum of squared activations
    (None = uniform)."""
    G = INT4Groups(W, group_size)
    assert group_size % S == 0
    N, K = G.N, G.K
    n_sel = K // S
    Wn = G.Wn.reshape(N, n_sel, S)
    T = G.Wg.reshape(N, n_sel, S)
    rep = group_size // S
    s = G.scales.unsqueeze(-1).expand(N, K // group_size, rep, 1).reshape(N, n_sel, 1)
    z = G.zeros.unsqueeze(-1).expand(N, K // group_size, rep, 1).reshape(N, n_sel, 1)
    if importance is None:
        imp = torch.ones(n_sel, S, device=W.device)
    else:
        imp = _sel_importance(importance, K, S, W.device)
    imp = imp.unsqueeze(0).expand(N, n_sel, S)
    tables = learn_tables(Wn, T, s, z, imp, n_values=16, n_codebooks=n_codebooks,
                          n_outer=n_outer, n_inner=n_inner, callback=callback)
    tables, sigma, codes, W_hat = finalize(Wn, T, s, z, imp, tables)
    return AAACResult(W_hat.reshape(N, K).to(W.dtype), tables, sigma, codes,
                      dict(layout="int4", scales=G.scales.squeeze(-1), zeros=G.zeros.squeeze(-1),
                           K=K, g=group_size, S=S))
