"""Quick environment check: GPU, Triton, fouroversix, AAAC kernels, dataset access."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

ok = True
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if not torch.cuda.is_available():
    sys.exit("A CUDA GPU is required.")
try:
    import triton
    from aaac import core, formats, kernels
    print("triton", triton.__version__, "| AAAC kernels usable:", kernels.HAVE_TRITON)
    W = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    I = torch.rand(512, device="cuda")
    e = lambda Wq: ((W.float() - Wq.float()).pow(2) * I).sum().item()  # noqa: E731
    r = core.aaac_nvfp4(W, I, n_outer=2, n_inner=5)
    print(f"AAAC (NVFP4) weighted error / RTN: {e(r.W_hat) / e(formats.nvfp4_rtn(W)):.3f}  (expected < 1)")
except Exception as ex:
    ok = False; print("AAAC / fouroversix FAILED:", repr(ex))
try:
    from datasets import load_dataset
    print("C4 streaming:", next(iter(load_dataset("allenai/c4", "en", split="validation", streaming=True)))["text"][:40], "...")
    print("WikiText-2:", len(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")), "lines")
except Exception as ex:
    ok = False; print("dataset access FAILED:", repr(ex))
print("OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
