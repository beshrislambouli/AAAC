"""Calibration and perplexity evaluation.

* Calibration: the first documents of the C4 ``train`` split (streamed), joined with "\\n\\n"
  and tokenized; the first ``n_samples`` x 2048 tokens go through the full-precision model, one
  2048-token sequence at a time.  The inputs of every quantizable ``nn.Linear`` (everything
  except embeddings, lm_head, norms and rotary modules) are recorded.
* WikiText-2: the full test split joined with "\\n\\n" (GPTQ / AWQ protocol), non-overlapping
  2048-token segments.
* C4: the ``validation`` split (streamed), documents joined until > 256 x 2048 x 6 characters,
  non-overlapping 2048-token segments, at most 256 of them.

Perplexity is exp of the mean next-token cross entropy over all segments.
"""

from __future__ import annotations

import gc
import math
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm

SEQ_LEN = 2048
C4_SEGMENTS = 256
SKIP_PATTERNS = ("embed", "lm_head", "norm", "rotary")


def quantizable(name: str) -> bool:
    return not any(p in name for p in SKIP_PATTERNS)


def iter_quant_linears(model):
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and quantizable(name):
            yield name, m


def _stream_text(ds: Iterable, target_chars: int, key: str = "text") -> str:
    texts, n = [], 0
    for item in ds:
        t = item.get(key, "")
        if t:
            texts.append(t)
            n += len(t)
        if n > target_chars:
            break
    return "\n\n".join(texts)


# ───────────────────────────── calibration ─────────────────────────────

def calib_ids(tok, n_samples: int = 4) -> torch.Tensor:
    """``n_samples`` x 2048 token ids from the start of the C4 train split."""
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    enc = tok(_stream_text(ds, n_samples * SEQ_LEN * 6), return_tensors="pt")
    n = min(enc.input_ids.size(1), n_samples * SEQ_LEN) // SEQ_LEN
    if n == 0:
        raise ValueError("not enough calibration tokens")
    return enc.input_ids[:, : n * SEQ_LEN].reshape(n, SEQ_LEN)


@torch.no_grad()
def collect_calibration(model, tok, n_samples: int = 4, keep_inputs: bool = False,
                        names: Optional[set] = None):
    """Run the calibration sequences through ``model``.

    Returns ``(importance, inputs)``:
      importance[name] : float32 [K], I_k = sum_t x_{t,k}^2
      inputs[name]     : the raw layer inputs [T, K] on CPU (only with ``keep_inputs``,
                         needed by AWQ's scale search); otherwise {}.
    AAAC itself only needs ``importance``: one vector per layer.
    """
    ids = calib_ids(tok, n_samples)
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    imp: Dict[str, torch.Tensor] = {}
    acts: Dict[str, list] = {}

    def hook(name):
        def h(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(dtype)
            sq = x.float().pow(2).sum(0)
            imp[name] = imp[name] + sq if name in imp else sq
            if keep_inputs:
                acts.setdefault(name, []).append(x.cpu())
        return h

    hooks = [m.register_forward_hook(hook(n)) for n, m in iter_quant_linears(model)
             if names is None or n in names]
    for i in tqdm(range(ids.shape[0]), desc="  calibration", leave=False):
        model(ids[i:i + 1].to(dev))
    for h in hooks:
        h.remove()
    return imp, {n: torch.cat(v, 0) for n, v in acts.items()}


# ───────────────────────────── perplexity ─────────────────────────────

def wikitext_ids(tok) -> torch.Tensor:
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]


def c4_ids(tok) -> torch.Tensor:
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    return tok(_stream_text(ds, C4_SEGMENTS * SEQ_LEN * 6), return_tensors="pt").input_ids[0]


@torch.no_grad()
def perplexity(model, input_ids: torch.Tensor, max_segments: Optional[int] = None, desc: str = "ppl") -> float:
    """Perplexity over non-overlapping 2048-token segments (loss of tokens 2..2048 of each)."""
    n = input_ids.numel() // SEQ_LEN
    if max_segments is not None:
        n = min(n, max_segments)
    dev = next(model.parameters()).device
    tot = 0.0
    for i in tqdm(range(n), desc=f"  {desc}", leave=False):
        seg = input_ids[i * SEQ_LEN:(i + 1) * SEQ_LEN].unsqueeze(0).to(dev)
        logits = model(seg).logits[:, :-1, :]
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), seg[:, 1:].reshape(-1))
        tot += loss.float().item()
        del logits
    return math.exp(tot / n)


class Evaluator:
    """Perplexity on WikiText-2 and C4, with the tokenized sets cached."""

    def __init__(self, tok):
        self.tok = tok
        self._ids = {}

    def _get(self, name):
        if name not in self._ids:
            self._ids[name] = {"wikitext2": wikitext_ids, "c4": c4_ids}[name](self.tok)
        return self._ids[name]

    def run(self, model, datasets=("wikitext2", "c4")) -> Dict[str, float]:
        return {d: perplexity(model, self._get(d), C4_SEGMENTS if d == "c4" else None, d) for d in datasets}


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
