import torch

from aaac import formats
from conftest import cuda, heavy_tailed


def test_e4m3_grid():
    g = formats.e4m3_grid()
    assert g.max().item() == 448.0 and g.min().item() == 2.0 ** -9
    assert torch.equal(g, g.to(torch.float8_e4m3fn).float())        # every value is an OCP E4M3 value
    assert torch.all(g[1:] > g[:-1])


def test_fp4_rounding_ties_go_to_smaller_magnitude():
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -5.0, 7.0, 0.26])
    want = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, -0.0, -4.0, 6.0, 0.5])
    assert torch.equal(formats.fp4_e2m1(x), want)


def test_nearest_lowest_index_on_ties():
    torch.manual_seed(0)
    cb = torch.tensor([-6.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 6.0])
    x = torch.cat([torch.randn(100_000) * 3, (cb[1:] + cb[:-1]) / 2, cb])
    idx = (x.unsqueeze(-1) - cb).abs().argmin(-1)                # argmin picks the lowest index
    assert torch.equal(formats.nearest(x, cb, return_idx=True).long(), idx)
    assert torch.equal(formats.nearest(x, cb), cb[idx])


def test_int4_rtn_matches_autoawq_formula():
    W, _ = heavy_tailed(64, 512)
    Wg = W.reshape(-1, 128)
    mx, mn = Wg.amax(1, keepdim=True), Wg.amin(1, keepdim=True)
    s = (mx - mn).clamp(min=1e-5) / 15
    z = (-torch.round(mn / s)).clamp(0, 15)
    ref = ((torch.clamp(torch.round(Wg / s) + z, 0, 15) - z) * s).reshape(W.shape)
    assert torch.equal(formats.int4_rtn(W), ref)


def test_if4_never_worse_than_fp4_per_group():
    W, _ = heavy_tailed(64, 256)
    err = lambda Wq: (W - Wq).pow(2).reshape(64, -1, 16).sum(-1)  # noqa: E731
    assert torch.all(err(formats.if4(W)) <= err(formats.nvfp4_native(W)) + 1e-12)


def test_nvfp4_rtn_values_on_the_grid():
    W, _ = heavy_tailed(128, 400, dtype=torch.bfloat16)        # 400: not a multiple of 16
    Wq = formats.nvfp4_rtn(W)
    assert Wq.shape == W.shape and Wq.dtype == W.dtype
    G = W.float().reshape(128, -1, 16)
    Gq = Wq.float().reshape(128, -1, 16)
    assert (Gq.abs().amax(-1) <= G.abs().amax(-1) * 1.07 + 1e-6).all()      # scale rounding only
    assert torch.unique(Gq[0, 0].abs()).numel() <= 8                         # at most 8 magnitudes
    # close to the independent native implementation (they differ only in rounding details)
    b = formats.nvfp4_native(W).float()
    assert ((Wq.float() - b).norm() / (W.float() - b).norm()).item() < 0.2
