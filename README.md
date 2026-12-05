# AAAC: Activation-Aware Adaptive Codebooks

AAAC is a calibration-light 4-bit weight quantizer for LLMs. It keeps the standard 4-bit
storage layouts (NVFP4 with groups of 16, or asymmetric INT4 with groups of 128) but
replaces the fixed 4-bit value grid with **two small learned codebooks per layer**: 15 or 16
scalar entries each. Every group of weights selects the codebook that reconstructs it best. The selection
bit is stored in the sign of the group scale, so with the default settings AAAC adds **no
storage over RTN**.

The codebooks are learned by an activation-weighted 1-D k-means. Each input channel *k* is
weighted by its importance I_k = Σ_t x_{t,k}², measured on 4 × 2048 tokens of C4. The
learner alternates two steps:

1. **Assignment:** each group picks the codebook with the lowest weighted reconstruction error.
2. **Update:** each codebook entry moves to the weighted mean of the weights assigned to it.

Quantizing a whole 8B model takes a few seconds on one H100.

This repository contains the method, all baselines, and the scripts that produce every result
in `results/`.

Interactive demo: [AAAC on random layers](https://claude.ai/artifact/GSoHd7ratxvMrEUevr65sa), showing the output
error of round-to-nearest and of each step of AAAC.

## Installation

You need Python 3.10–3.12, an NVIDIA GPU, and a driver that supports CUDA 12.8. All results
were produced on H100 80GB GPUs.

```bash
git clone https://github.com/beshrislambouli/AAAC.git && cd AAAC
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt          # pinned versions (torch 2.10 + CUDA 12.8)
.venv/bin/python scripts/check_env.py               # GPU, Triton kernels, dataset access
.venv/bin/python -m pytest -q tests                 # unit tests (about a minute)
```

`requirements-lock.txt` lists the exact version of every package in the environment that
produced `results/`. With [uv](https://github.com/astral-sh/uv), use
`uv pip install -r requirements.txt --index-strategy unsafe-best-match` (needed for the
PyTorch CUDA index).

**AutoAWQ baseline (optional).** The INT4 AWQ baseline uses the official AutoAWQ package,
which needs older torch and transformers versions. Install it in a second environment:

```bash
python3.12 -m venv .venv_awq
.venv_awq/bin/pip install -r requirements-awq.txt
```

**Models and data.** Models and datasets are downloaded from the Hugging Face Hub.
- **Llama models:** `meta-llama/*` require accepting Meta's license on the Hub, then running
  `huggingface-cli login` (or setting `HF_TOKEN`). LLaMA-1 and LLaMA-2 are loaded from the
  `huggyllama/llama-*` and `NousResearch/Llama-2-*-hf` mirrors.
- **GPQA:** the downstream task `leaderboard_gpqa` also requires accepting its dataset terms.
- **Datasets:** C4 is streamed, so it is never downloaded in full.

## Quick start

Quantize one layer:

```python
import torch
from aaac import aaac_nvfp4, aaac_int4

W = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)    # a linear layer's weight
I = torch.rand(4096, device="cuda")                                 # sum_t x_t^2 per input channel

r = aaac_nvfp4(W, I)              # NVFP4 layout: groups of 16, two 15-entry codebooks
r.W_hat                           # dequantized weight, same shape and dtype as W
r.codebooks, r.sigma, r.codes     # the learned tables, per-group selection, 4-bit codes

r = aaac_int4(W.half(), I, S=128) # INT4 layout: groups of 128, two 16-entry codebooks
```

Quantize a whole model and measure perplexity:

```bash
.venv/bin/python scripts/run_ppl.py --layout nvfp4 --model meta-llama/Llama-3.2-1B \
    --methods full,nvfp4_rtn,aaac --save-dir checkpoints/
```

With `--save-dir`, the script also writes the packed checkpoint: 4-bit codes, scales with
the selection bit in their sign, and BF16 codebooks. `aaac/packing.py` loads it back
with `unpack()`.

## Reproducing the results

Every experiment is listed in `reproduce/experiments.sh`. Run the jobs one after another on
a single GPU:

```bash
bash reproduce/run_local.sh               # all perplexity, ablation and timing results
bash reproduce/run_local.sh downstream    # optional: lm-eval accuracies (much longer)
python scripts/make_tables.py             # results/*.json -> results/RESULTS.md
```

Or, on a Slurm cluster, as parallel lanes of chained jobs (see the header of the script for the
options):

```bash
SHORT_LANES=2 LONG_LANES=2 SBATCH_SHORT="--partition=short" SBATCH_LONG="--partition=long" \
    bash reproduce/run_slurm.sh
```

Runs are resumable: results are merged into `results/*.json`, and a re-run skips what is
already there. The main stage takes roughly 30 GPU-hours on H100s. Most of that is
evaluating the 14B–32B models; AAAC itself is a small fraction. The downstream stage takes
roughly 50 GPU-hours.

| experiment | script | models |
|---|---|---|
| NVFP4 layout (g=16): BF16, RTN, IF4, AWQ, AAAC | `run_ppl.py --layout nvfp4` | Llama-3.2-1B/3B, Llama-3.1-8B, Qwen3.5-2B/4B/9B/27B, Qwen2.5-0.5B/7B/14B/32B |
| INT4 layout (g=128), W4A16 and W4A8: FP16, RTN, AutoAWQ, AAAC (S=128, S=16) | `run_ppl.py --layout int4 --w4a8`, `autoawq_baseline.py` | Qwen2.5-0.5B/7B/14B, Llama-3.2-3B, Llama-3.1-8B |
| INT4 layout, LLaMA-1/2 | `run_ppl.py --layout int4` | LLaMA-7B/13B, Llama-2-7B/13B |
| layer output error of each step of AAAC (NVFP4) | `run_steps.py` | Llama-3.2-1B/3B, Qwen3.5-4B |
| iteration budget, calibration size | `run_ablation.py` | Qwen2.5-0.5B |
| downstream accuracy (BBH, MATH, MMLU, HellaSwag, ARC-C, PIQA, GPQA, MuSR) | `run_downstream.py` | Qwen3.5-9B/27B |

## Evaluation protocol

- **WikiText-2:** the full test split joined with `"\n\n"`, then split into non-overlapping
  2048-token segments (the GPTQ/AWQ protocol).
- **C4:** the first 256 non-overlapping 2048-token segments of the validation split.
- **Perplexity** is exp of the mean next-token loss over the segments.
- **Model precision:** BF16 for the NVFP4 layout and FP16 for the INT4 layout (AutoAWQ's dtype).
- **Which layers:** every linear layer except the embeddings and `lm_head` is quantized.
- **Calibration** (AAAC and the NVFP4 AWQ baseline): the first 4 × 2048 tokens of the C4 train
  split. AutoAWQ uses its own default calibration set (128 × 512 tokens of the Pile validation split).
- **AAAC settings:** 10 outer iterations × 30 k-means iterations; codebooks rounded to BF16.
- **W4A8:** additionally quantizes the input of every linear layer, including the output head,
  to FP8 (E4M3) with a dynamic per-tensor scale, for all methods.

Baselines:

- **RTN (NVFP4):** standard NVFP4 round-to-nearest with the "static 6" scale rule. It
  reproduces the PyTorch reference of the `fouroversix` package bit for bit.
- **IF4:** for every group of 16, the lower-MSE choice between FP4 and a scaled INT4 grid.
- **AWQ (NVFP4):** AWQ's per-channel scale search (α ∈ 20-point grid in [0, 1]), followed by
  NVFP4 RTN.
- **AutoAWQ (INT4):** the official AutoAWQ 0.2.9 package (zero point, g=128, GEMM kernels) with
  its default calibration data and settings.
- **RTN (INT4):** asymmetric round-to-nearest, identical to AutoAWQ's pseudo-quantization.

Downstream accuracy uses lm-evaluation-harness 0.4.11 with each task's default few-shot
setting:
- `acc_norm` for ARC-Challenge, HellaSwag and PIQA;
- `math_verify` for MATH (minerva_math);
- otherwise `acc_norm`, `acc` or `exact_match`.

## Implementation

```
aaac/core.py      AAAC: initialisation, alternating optimisation, BF16 rounding, final selection
aaac/kernels.py   Triton kernels (GPU) for the per-weight passes and the k-means loop
aaac/formats.py   NVFP4 / INT4 group layouts, RTN, IF4
aaac/packing.py   packed storage (codes, signed scales, codebooks) and bits-per-weight accounting
aaac/awq.py       AWQ scale search;  aaac/fp8.py  FP8 activation hooks (W4A8)
aaac/methods.py   method registry used by the scripts
aaac/data.py      calibration, WikiText-2 / C4 perplexity
scripts/          experiments (run_ppl, run_steps, run_ablation, run_downstream, autoawq_baseline),
                  make_tables, check_env
reproduce/        the experiment list and the local / Slurm launchers
tests/            unit tests
```

The codebooks are learned with a 1-D k-means on sorted data. The weights of a layer are sorted
once, so every codebook entry's cell is a contiguous range of the sorted weights, and a k-means
step reduces to a few binary searches plus differences of prefix sums. On a GPU the per-weight
passes and the k-means loop run as Triton kernels; on a CPU the same steps run in PyTorch.
Results are deterministic. `run_ppl.py` records the quantization time of every AAAC run in its
output JSON (`quant_time_s`).

## License

MIT, see `LICENSE`.
