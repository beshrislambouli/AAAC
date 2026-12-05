import pytest
import torch

from aaac import core, formats, packing
from conftest import cuda, heavy_tailed, wsse

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def run(layout, W, I, S=16, n_outer=4, n_inner=10):
    if layout == "nvfp4":
        return core.aaac_nvfp4(W, I, n_outer=n_outer, n_inner=n_inner)
    return core.aaac_int4(W, I, S=S, n_outer=n_outer, n_inner=n_inner)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout,S", [("nvfp4", 16), ("int4", 128), ("int4", 16)])
def test_aaac_beats_rtn(device, layout, S):
    W, I = heavy_tailed(256, 1024, device=device)
    rtn = formats.nvfp4_native(W) if layout == "nvfp4" else formats.int4_rtn(W)
    assert wsse(W, run(layout, W, I, S).W_hat, I) < 0.97 * wsse(W, rtn, I)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout,S", [("nvfp4", 16), ("int4", 128)])
def test_more_iterations_do_not_hurt(device, layout, S):
    W, I = heavy_tailed(256, 1024, device=device)
    e = [wsse(W, run(layout, W, I, S, n_outer=n, n_inner=30).W_hat, I) for n in (0, 1, 10)]
    assert e[1] < e[0] and e[2] <= e[1] * 1.01


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout,S", [("nvfp4", 16), ("int4", 128)])
def test_deterministic(device, layout, S):
    W, I = heavy_tailed(512, 2048, device=device, dtype=torch.bfloat16)
    a, b = run(layout, W, I, S), run(layout, W, I, S)
    assert torch.equal(a.W_hat, b.W_hat) and torch.equal(a.codes, b.codes)


@cuda
def test_gpu_matches_cpu():
    W, I = heavy_tailed(256, 1024)
    a = core.aaac_nvfp4(W, I, n_outer=4, n_inner=10)
    b = core.aaac_nvfp4(W.cuda(), I.cuda(), n_outer=4, n_inner=10)
    assert torch.equal(a.W_hat, b.W_hat.cpu())


def test_cell_bounds_follow_nearest():
    torch.manual_seed(0)
    cb = torch.tensor([[-2.0, -1.0, 0.0, 0.5, 2.0], [-3.0, -0.25, 0.25, 1.0, 1.5]])
    v = torch.cat([torch.randn(20_000), ((cb[:, 1:] + cb[:, :-1]) / 2).reshape(-1)]).sort().values
    b = core._cell_bounds(v, cb)
    for r in range(2):
        idx = (v.unsqueeze(-1) - cb[r]).abs().argmin(-1)
        assert torch.equal(b[r], torch.searchsorted(idx, torch.arange(1, 5), right=False))


@pytest.mark.parametrize("device", DEVICES)
def test_importance_none_is_uniform(device):
    W, _ = heavy_tailed(64, 256, device=device)
    a = core.aaac_nvfp4(W, None, n_outer=2, n_inner=5)
    b = core.aaac_nvfp4(W, torch.ones(256, device=device), n_outer=2, n_inner=5)
    assert torch.equal(a.W_hat, b.W_hat)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout,S,bpw", [("nvfp4", 16, 5.0), ("int4", 128, 4.25), ("int4", 16, 4.31)])
def test_pack_roundtrip(device, layout, S, bpw):
    W, I = heavy_tailed(256, 1024, device=device, dtype=torch.bfloat16 if layout == "nvfp4" else torch.float16)
    r = run(layout, W, I, S)
    p = packing.pack(r)
    Wu = packing.unpack(p, device=device, dtype=W.dtype)
    tol = 0 if layout == "nvfp4" else 1e-3          # INT4 scales/zeros are stored as fp16
    assert ((Wu.float() - r.W_hat.float()).norm() / r.W_hat.float().norm()).item() <= tol
    assert abs(packing.packed_bits_per_weight(p) - bpw) < 0.02
    assert len(r.codebooks) == 2 and all(cb.numel() == (15 if layout == "nvfp4" else 16) for cb in r.codebooks)


@pytest.mark.parametrize("device", DEVICES)
def test_unaligned_columns_nvfp4(device):
    W, I = heavy_tailed(32, 200, device=device)            # 200 is not a multiple of 16
    r = core.aaac_nvfp4(W, I, n_outer=2, n_inner=5)
    assert r.W_hat.shape == W.shape and torch.isfinite(r.W_hat).all()
    assert torch.equal(packing.unpack(packing.pack(r), device=device, dtype=W.dtype), r.W_hat)
