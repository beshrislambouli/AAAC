"""AAAC sensitivity to the iteration budget and to the calibration set size (WikiText-2 PPL).

  --sweep iters : PPL and quantization time for each n_outer x n_inner budget; 0xN means the
                  quantile-initialised tables without any update.  Also reports how much of the
                  total improvement the first outer iteration achieves.
  --sweep calib : PPL vs the number of 2048-token C4 calibration sequences (10x30 iterations).

  python scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout nvfp4 --sweep iters
  python scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout int4 --S 16 --sweep calib
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from aaac import core, data, formats, modeling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def quantize(model, snap, imp, layout, S, n_outer, n_inner):
    modeling.restore_weights(model, snap)
    torch.cuda.synchronize(); t = time.time()
    for n, mod in data.iter_quant_linears(model):
        W = mod.weight.data
        if layout == "nvfp4":
            r = core.aaac_nvfp4(W, imp[n], n_outer=n_outer, n_inner=n_inner)
        else:
            r = core.aaac_int4(W, imp[n], S=S, n_outer=n_outer, n_inner=n_inner)
        mod.weight.data = r.W_hat
    torch.cuda.synchronize()
    return time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--layout", choices=["nvfp4", "int4"], default="nvfp4")
    p.add_argument("--S", type=int, default=16, help="selection group for the INT4 layout")
    p.add_argument("--sweep", choices=["iters", "calib"], required=True)
    p.add_argument("--budgets", default="0x30,1x30,2x30,3x30,5x30,10x30,20x30,1x10,3x10,10x10")
    p.add_argument("--samples", default="1,2,4,8,16")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    tag = f"{a.model.replace('/', '_')}_{a.layout}" + (f"_S{a.S}" if a.layout == "int4" else "")
    out = a.out or os.path.join(ROOT, "results", f"ablation_{a.sweep}_{tag}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    res.update({"model": a.model, "layout": a.layout, "S": a.S if a.layout == "int4" else 16, "sweep": a.sweep})
    res.setdefault("runs", {})

    def save():
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"), indent=1)

    tok = modeling.load_tok(a.model)
    ev = data.Evaluator(tok)
    wiki = lambda: ev.run(model, ["wikitext2"])["wikitext2"]  # noqa: E731
    model = modeling.load(a.model, modeling.default_dtype(a.layout))
    snap = modeling.snapshot_weights(model)
    if "rtn" not in res:
        res["full"] = wiki()
        rtn = formats.nvfp4_rtn if a.layout == "nvfp4" else formats.int4_rtn
        for n, mod in data.iter_quant_linears(model):
            mod.weight.data = rtn(snap[n].cuda())
        res["rtn"] = wiki()
        modeling.restore_weights(model, snap)
        save()
    print(f"full={res['full']:.4f} rtn={res['rtn']:.4f}", flush=True)

    if a.sweep == "iters":
        imp, _ = data.collect_calibration(model, tok)
        for cfg in a.budgets.split(","):
            if cfg in res["runs"]:
                continue
            qt = quantize(model, snap, imp, a.layout, a.S, *map(int, cfg.split("x")))
            res["runs"][cfg] = {"wikitext2": wiki(), "quant_time_s": qt}
            print(f"  {cfg:>6}: wiki={res['runs'][cfg]['wikitext2']:.4f}  quant={qt:.1f}s", flush=True)
            save()
        R = res["runs"]
        if "0x30" in R and "1x30" in R:
            best = min(v["wikitext2"] for v in R.values())
            p0, p1 = R["0x30"]["wikitext2"], R["1x30"]["wikitext2"]
            res["first_outer_share_of_improvement"] = (p0 - p1) / (p0 - best) if p0 != best else None
            if res["first_outer_share_of_improvement"] is not None:
                print(f"  first outer iteration: {100 * res['first_outer_share_of_improvement']:.1f}% "
                      f"of the improvement over the initial tables")
    else:
        for ns in a.samples.split(","):
            if ns in res["runs"]:
                continue
            modeling.restore_weights(model, snap)
            imp, _ = data.collect_calibration(model, tok, n_samples=int(ns))
            qt = quantize(model, snap, imp, a.layout, a.S, 10, 30)
            res["runs"][ns] = {"wikitext2": wiki(), "quant_time_s": qt}
            print(f"  {ns:>3} sequences: wiki={res['runs'][ns]['wikitext2']:.4f}", flush=True)
            save()
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
