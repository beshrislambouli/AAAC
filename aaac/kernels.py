"""Fused Triton kernels for the two per-weight passes of AAAC.

* ``group_errors``: for every selection group and every table r, the activation-weighted
  error  sum_k I_k (T_k - (T_r[c_k] - z) s)^2  with c_k the nearest entry (one read of
  the weights for all tables, nothing materialized per weight).
* ``apply_selection``: codes and dequantized weights for the selected table of every group.

The nearest-entry search scans the table with a strict ``<``, i.e. the lowest index wins
ties, like ``formats.nearest``; the per-weight arithmetic follows ``core._group_errors_torch``,
the PyTorch version used on a CPU.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                                   # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _group_errors_kernel(Wn, T, s, z, imp, cb, out, n_groups, n_sel, f1, f2,
                             S: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                             HAS_Z: tl.constexpr, BLOCK: tl.constexpr):
        g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        gm = g < n_groups
        k = tl.arange(0, S)
        offs = g.to(tl.int64)[:, None] * S + k[None, :]
        x = tl.load(Wn + offs, mask=gm[:, None], other=0.0)
        t = tl.load(T + offs, mask=gm[:, None], other=0.0)
        w = tl.load(imp + (g % n_sel)[:, None] * S + k[None, :], mask=gm[:, None], other=0.0)
        sc = tl.load(s + g, mask=gm, other=0.0)[:, None]
        if HAS_Z:
            zz = tl.load(z + g, mask=gm, other=0.0)[:, None]
        for r in tl.static_range(R):
            best_v = tl.zeros_like(x) + tl.load(cb + r * M)
            best_d = tl.abs(x - best_v)
            for m in tl.static_range(1, M):
                c = tl.load(cb + r * M + m)
                dm = tl.abs(x - c)
                upd = dm < best_d
                best_d = tl.where(upd, dm, best_d)
                best_v = tl.where(upd, c, best_v)
            if HAS_Z:
                d = (best_v - zz) * sc
            else:
                d = best_v * sc
            e = (t - d) * (t - d) * w
            e = e * f1
            e = e * f2
            tl.store(out + g * R + r, tl.sum(e, axis=1), mask=gm)

    @triton.jit
    def _apply_kernel(Wn, s, z, cb, sel, codes, deq, n_groups,
                      S: tl.constexpr, M: tl.constexpr, HAS_Z: tl.constexpr, BLOCK: tl.constexpr):
        g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        gm = g < n_groups
        k = tl.arange(0, S)
        offs = g.to(tl.int64)[:, None] * S + k[None, :]
        x = tl.load(Wn + offs, mask=gm[:, None], other=0.0)
        r = tl.load(sel + g, mask=gm, other=0).to(tl.int32)[:, None]
        best_v = tl.load(cb + r * M) + tl.zeros_like(x)
        best_d = tl.abs(x - best_v)
        best_i = tl.zeros([BLOCK, S], dtype=tl.int32)
        for m in tl.static_range(1, M):
            c = tl.load(cb + r * M + m)
            dm = tl.abs(x - c)
            upd = dm < best_d
            best_d = tl.where(upd, dm, best_d)
            best_v = tl.where(upd, c, best_v)
            best_i = tl.where(upd, m, best_i)
        sc = tl.load(s + g, mask=gm, other=0.0)[:, None]
        if HAS_Z:
            zz = tl.load(z + g, mask=gm, other=0.0)[:, None]
            d = (best_v - zz) * sc
        else:
            d = best_v * sc
        tl.store(codes + offs, best_i.to(tl.uint8), mask=gm[:, None])
        tl.store(deq + offs, d, mask=gm[:, None])


def _block(S):
    return max(1, 2048 // S)


def usable(Wn, imp):
    """Kernels need CUDA, a power-of-two group size and an importance that is the same
    for every row (an expanded [n_sel, S] view), which is how core.py builds it."""
    S = Wn.shape[-1]
    return (HAVE_TRITON and Wn.is_cuda and S & (S - 1) == 0 and Wn.is_contiguous()
            and imp.dim() == 3 and imp.stride(0) == 0)


def _per_group(x, Wn):
    """broadcastable scale / zero -> contiguous [n_groups] float32 (None if scalar 0)."""
    N, n_sel, S = Wn.shape
    if x.dim() == 0:
        return None
    return x.expand(N, n_sel, 1).reshape(-1).float().contiguous()


def group_errors(Wn, T, s, z, imp, tables, err_factors=()):
    """[N, n_sel, R] activation-weighted error of every table (see core.group_errors)."""
    N, n_sel, S = Wn.shape
    R, M = len(tables), tables[0].numel()
    cb = torch.stack([t.float() for t in tables]).contiguous()
    sg = _per_group(s, Wn)
    zg = _per_group(z, Wn) if z.dim() else None
    f = [float(x) for x in err_factors] + [1.0, 1.0]
    out = torch.empty(N * n_sel, R, device=Wn.device, dtype=torch.float32)
    ng = N * n_sel
    B = _block(S)
    _group_errors_kernel[(triton.cdiv(ng, B),)](
        Wn, T.contiguous(), sg, zg if zg is not None else sg, imp[0].contiguous(), cb, out,
        ng, n_sel, f[0], f[1], S=S, M=M, R=R, HAS_Z=zg is not None, BLOCK=B)
    return out.view(N, n_sel, R)


def apply_selection(Wn, s, z, tables, sel):
    """codes (uint8) and dequantized weights of the selected table per group."""
    N, n_sel, S = Wn.shape
    M = tables[0].numel()
    cb = torch.stack([t.float() for t in tables]).contiguous()
    sg = _per_group(s, Wn)
    zg = _per_group(z, Wn) if z.dim() else None
    codes = torch.empty(Wn.shape, dtype=torch.uint8, device=Wn.device)
    deq = torch.empty(Wn.shape, dtype=torch.float32, device=Wn.device)
    ng = N * n_sel
    B = _block(S)
    _apply_kernel[(triton.cdiv(ng, B),)](
        Wn, sg, zg if zg is not None else sg, cb, sel.reshape(-1).to(torch.int32).contiguous(),
        codes, deq, ng, S=S, M=M, HAS_Z=zg is not None, BLOCK=B)
    return codes, deq


# ───────────────────────── sorted 1-D k-means, whole loop in one kernel ─────────────────────────

if HAVE_TRITON:
    @triton.jit
    def _search(v, x, n, valid, RIGHT: tl.constexpr, STEPS):
        """vectorized searchsorted on ascending v[0:n]: #elements <= x (RIGHT) or < x."""
        lo = tl.zeros(x.shape, tl.int64)
        hi = tl.zeros(x.shape, tl.int64) + n
        for _ in range(STEPS):
            act = (lo < hi) & valid
            m = (lo + hi) // 2
            val = tl.load(v + m, mask=act, other=0.0)
            if RIGHT:
                go = val <= x
            else:
                go = val < x
            lo = tl.where(act & go, m + 1, lo)
            hi = tl.where(act & ~go, m, hi)
        return lo

    @triton.jit
    def _kmeans_kernel(v, cw, cvw, cpos, cb_in, cb_out, scratch_f, scratch_i, n, n_iter, STEPS,
                       M: tl.constexpr, BM: tl.constexpr):
        r = tl.program_id(0)
        i = tl.arange(0, BM)
        inm = i < M
        isb = i < M - 1                                   # lane i <-> boundary between i, i+1
        cb = tl.load(cb_in + r * M + i, mask=inm, other=0.0)
        sf = scratch_f + r * BM
        si = scratch_i + r * (BM + 1)
        cwr = cw + r * (n + 1)
        cvwr = cvw + r * (n + 1)
        cposr = cpos + r * (n + 1)
        for _ in range(n_iter):
            tl.store(sf + i, cb, mask=inm)
            tl.debug_barrier()
            hi_v = tl.load(sf + i + 1, mask=isb, other=0.0)
            lo_v = cb
            mid = (lo_v + hi_v) * 0.5
            b = _search(v, mid, n, isb, True, STEPS)
            # exact argmin rule at the boundary (float rounding of the midpoint)
            p = tl.load(v + tl.maximum(b - 1, 0), mask=isb, other=0.0)
            move_l = isb & (b > 0) & (tl.abs(p - hi_v) < tl.abs(p - lo_v))
            q = tl.load(v + tl.minimum(b, n - 1), mask=isb, other=0.0)
            move_r = isb & (b < n) & ~(tl.abs(q - hi_v) < tl.abs(q - lo_v))
            if tl.sum((move_l | move_r).to(tl.int32)) > 0:
                bl = _search(v, p, n, move_l, False, STEPS)
                br = _search(v, q, n, move_r & ~move_l, True, STEPS)
                b = tl.where(move_l, bl, tl.where(move_r, br, b))
            # cell i = [start_i, end_i): start_0 = 0, end_{M-1} = n
            tl.debug_barrier()
            tl.store(si + 1 + i, b, mask=isb)
            tl.store(si + i * 0, tl.zeros(i.shape, tl.int64), mask=i == 0)
            tl.store(si + M + i * 0, tl.zeros(i.shape, tl.int64) + n, mask=i == 0)
            tl.debug_barrier()
            st = tl.load(si + i, mask=inm, other=0)
            en = tl.load(si + 1 + i, mask=inm, other=0)
            c = tl.load(cwr + en, mask=inm, other=0.0) - tl.load(cwr + st, mask=inm, other=0.0)
            s = tl.load(cvwr + en, mask=inm, other=0.0) - tl.load(cvwr + st, mask=inm, other=0.0)
            k = tl.load(cposr + en, mask=inm, other=0) - tl.load(cposr + st, mask=inm, other=0)
            upd = inm & (k > 0) & (c > 0)
            cb = tl.where(upd, (s / tl.where(upd, c, 1.0)).to(tl.float32), cb)
            tl.debug_barrier()
        tl.store(cb_out + r * M + i, cb, mask=inm)


def kmeans_sorted(v, cw, cvw, cpos, cb, n_iter):
    """core.weighted_kmeans_1d_sorted in one kernel launch (one program per table)."""
    R, M = cb.shape
    n = v.numel()
    BM = triton.next_power_of_2(M)
    out = torch.empty_like(cb)
    sf = torch.empty(R * BM, dtype=torch.float32, device=v.device)
    si = torch.empty(R * (BM + 1), dtype=torch.int64, device=v.device)
    steps = max(1, int(n).bit_length())
    _kmeans_kernel[(R,)](v, cw, cvw, cpos, cb.contiguous(), out, sf, si, n, n_iter, steps,
                         M=M, BM=BM, num_warps=1)
    return out.sort(-1).values


# ───────────────────── per-table prefix sums (fused gather + mask + scan) ─────────────────────

if HAVE_TRITON:
    @triton.jit
    def _prefix_pass1(v, w, grp, asg, bsf, bsi, n, R: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(v + offs, mask=m, other=0.0)
        ww = tl.load(w + offs, mask=m, other=0.0)
        a = tl.load(asg + tl.load(grp + offs, mask=m, other=0), mask=m, other=255).to(tl.int32)
        w64 = ww.to(tl.float64)
        vw = (x * ww).to(tl.float64)
        for r in tl.static_range(R):
            k = m & (a == r)
            tl.store(bsf + (pid * R + r) * 2, tl.sum(tl.where(k, w64, 0.0), axis=0))
            tl.store(bsf + (pid * R + r) * 2 + 1, tl.sum(tl.where(k, vw, 0.0), axis=0))
            tl.store(bsi + pid * R + r, tl.sum((k & (ww > 0)).to(tl.int32), axis=0))

    @triton.jit
    def _prefix_pass2(v, w, grp, asg, off_f, off_i, cw, cvw, cpos, n, R: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(v + offs, mask=m, other=0.0)
        ww = tl.load(w + offs, mask=m, other=0.0)
        a = tl.load(asg + tl.load(grp + offs, mask=m, other=0), mask=m, other=255).to(tl.int32)
        w64 = ww.to(tl.float64)
        vw = (x * ww).to(tl.float64)
        for r in tl.static_range(R):
            k = m & (a == r)
            base = r * (n + 1) + 1 + offs
            cs_w = tl.cumsum(tl.where(k, w64, 0.0), axis=0) + tl.load(off_f + (pid * R + r) * 2)
            cs_vw = tl.cumsum(tl.where(k, vw, 0.0), axis=0) + tl.load(off_f + (pid * R + r) * 2 + 1)
            cs_p = tl.cumsum((k & (ww > 0)).to(tl.int32), axis=0) + tl.load(off_i + pid * R + r)
            tl.store(cw + base, cs_w, mask=m)
            tl.store(cvw + base, cs_vw, mask=m)
            tl.store(cpos + base, cs_p, mask=m)


def prefix(v, w, grp, asg, R, BLOCK=4096):
    """Per-table prefix sums over the sorted weights: w, v·w (float64) and the number of
    elements with w > 0 (int32), each [R, n+1] with a leading 0, plus the size of every
    table.  ``grp``: group id of every sorted weight, ``asg``: table of every group (uint8)."""
    n = v.numel()
    nb = triton.cdiv(n, BLOCK)
    bsf = torch.empty(nb, R, 2, dtype=torch.float64, device=v.device)
    bsi = torch.empty(nb, R, dtype=torch.int32, device=v.device)
    _prefix_pass1[(nb,)](v, w, grp, asg, bsf, bsi, n, R=R, BLOCK=BLOCK)
    # exclusive scan of the block sums, one contiguous 1-D scan per column (a scan along
    # dim 0 of a narrow [nb, k] tensor is nearly sequential in PyTorch)
    off_f = torch.empty_like(bsf)
    off_i = torch.empty_like(bsi)
    for j in range(R):
        for q in range(2):
            col = bsf[:, j, q].contiguous()
            off_f[:, j, q] = col.cumsum(0) - col
        col = bsi[:, j].contiguous()
        off_i[:, j] = col.cumsum(0, dtype=torch.int32) - col
    cw = torch.empty(R, n + 1, dtype=torch.float64, device=v.device)
    cvw = torch.empty_like(cw)
    cpos = torch.empty(R, n + 1, dtype=torch.int32, device=v.device)
    cw[:, 0] = 0
    cvw[:, 0] = 0
    cpos[:, 0] = 0
    _prefix_pass2[(nb,)](v, w, grp, asg, off_f, off_i, cw, cvw, cpos, n, R=R, BLOCK=BLOCK)
    cnt = torch.stack([(asg == r).sum() for r in range(R)])        # groups per table
    return cw, cvw, cpos, cnt
