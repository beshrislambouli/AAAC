import os, sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def heavy_tailed(N, K, seed=0, device="cpu", dtype=torch.float32):
    """Heavy-tailed weights (Student-t) and positive, skewed per-channel importance."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    W = torch.distributions.StudentT(4.0).sample((N, K)) * 0.02
    I = torch.rand(K, generator=g).pow(4) * 100 + 1e-3
    return W.to(device, dtype), I.to(device)


def wsse(W, Wq, I):
    return ((W.float() - Wq.float()).pow(2) * I.float()).sum().item()
