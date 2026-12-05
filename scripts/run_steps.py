"""Layer output error of each step of AAAC (NVFP4 layout), on held-out text.

For every quantizable linear layer, with the inputs x of the full-precision model on held-out
WikiText-2 test text, the mean squared output error  mean (x W^T - x W^^T)^2  is measured for

  rtn    NVFP4 round-to-nearest (the format's fixed grid)
  step1  one learned grid per layer, plain k-means (no activation weighting)
  step2  one learned grid per layer, activation-weighted k-means
  step3  two activation-weighted grids, one choice per group of 16 (= AAAC)

and averaged over all layers.  Importance comes from the usual C4 calibration set.

  python scripts/run_steps.py --model meta-llama/Llama-3.2-1B
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from aaac import core, data, formats, modeling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ("rtn", "step1", "step2", "step3")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--eval-samples", type=int, default=4, help="held-out 2048-token WikiText-2 sequences")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.join(ROOT, "results", f"steps_nvfp4_{a.model.replace('/', '_')}.json")

    tok = modeling.load_tok(a.model)
    model = modeling.load(a.model, torch.bfloat16)
    imp, _ = data.collect_calibration(model, tok)

    W_hat = {}
    for n, mod in data.iter_quant_linears(model):
        W = mod.weight.data
        W_hat[n] = {
            "rtn": formats.nvfp4_rtn(W),
            "step1": core.aaac_nvfp4(W, None, n_codebooks=1).W_hat,
            "step2": core.aaac_nvfp4(W, imp[n], n_codebooks=1).W_hat,
            "step3": core.aaac_nvfp4(W, imp[n]).W_hat,
        }

    sq = {n: dict.fromkeys(STEPS, 0.0) for n in W_hat}
    cnt = dict.fromkeys(W_hat, 0)

    def hook(name):
        def h(mod, inp, outp):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            W = mod.weight.float()
            for k in STEPS:
                sq[name][k] += (x @ (W - W_hat[name][k].float()).T).pow(2).sum().item()
            cnt[name] += x.shape[0] * W.shape[0]
        return h

    hooks = [m.register_forward_hook(hook(n)) for n, m in data.iter_quant_linears(model)]
    ids = data.wikitext_ids(tok)
    with torch.no_grad():
        for i in range(a.eval_samples):
            model(ids[i * data.SEQ_LEN:(i + 1) * data.SEQ_LEN].unsqueeze(0).cuda())
    for h in hooks:
        h.remove()

    per_layer = {n: {k: sq[n][k] / cnt[n] for k in STEPS} for n in sq}
    res = {"model": a.model, "layout": "nvfp4", "eval": f"WikiText-2 test, {a.eval_samples} x {data.SEQ_LEN} tokens",
           "n_layers": len(per_layer),
           "mean_output_mse": {k: sum(v[k] for v in per_layer.values()) / len(per_layer) for k in STEPS},
           "per_layer": per_layer}
    for k in STEPS:
        print(f"  {k:6s} mean output MSE = {res['mean_output_mse'][k]:.6g}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
