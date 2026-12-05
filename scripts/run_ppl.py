"""Perplexity of one model under several quantization methods (WikiText-2 and C4).

  NVFP4 layout (groups of 16, BF16 model):
    python scripts/run_ppl.py --layout nvfp4 --model meta-llama/Llama-3.2-1B \
        --methods full,nvfp4_rtn,if4,awq,aaac

  INT4 layout (asymmetric, groups of 128, FP16 model); --w4a8 adds FP8-activation results:
    python scripts/run_ppl.py --layout int4 --model meta-llama/Llama-3.2-3B \
        --methods full,int4_rtn,aaac_s128,aaac_s16 --w4a8
  (the AutoAWQ baseline comes from scripts/autoawq_baseline.py)

Method names are listed in aaac/methods.py; "full" is the unquantized model.  Results are
merged into results/ppl_{layout}_{model}.json (several jobs can fill one file); methods already
there are skipped unless --redo is given.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from aaac import core, data, methods, modeling, packing
from aaac.fp8 import fp8_activations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def merge_json(path, results):
    """Merge ``results`` into the JSON at ``path`` (other jobs may write the same file)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = json.load(open(path)) if os.path.exists(path) else {}
    merged = {**old, **{k: v for k, v in results.items() if k != "methods"}}
    merged["methods"] = {**old.get("methods", {}), **results["methods"]}
    tmp = path + ".tmp"
    json.dump(merged, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--layout", choices=["nvfp4", "int4"], required=True)
    p.add_argument("--methods", default=None, help="comma-separated (default: the layout's main table)")
    p.add_argument("--n-outer", type=int, default=10, help="AAAC outer iterations")
    p.add_argument("--n-inner", type=int, default=30, help="AAAC k-means iterations per outer iteration")
    p.add_argument("--calib-samples", type=int, default=4, help="2048-token C4 calibration sequences")
    p.add_argument("--datasets", default="wikitext2,c4")
    p.add_argument("--w4a8", action="store_true", help="also evaluate with per-tensor FP8 activations")
    p.add_argument("--save-dir", default=None, help="also write packed AAAC checkpoints here")
    p.add_argument("--out", default=None)
    p.add_argument("--redo", action="store_true", help="re-run methods already in the output JSON")
    a = p.parse_args()

    mlist = (a.methods or ("full,nvfp4_rtn,if4,awq,aaac" if a.layout == "nvfp4"
                           else "full,int4_rtn,aaac_s128,aaac_s16")).split(",")
    for m in mlist:
        if m != "full":
            methods.get_method(m)                       # fail early on a typo
    dtype = modeling.default_dtype(a.layout)
    dsets = a.datasets.split(",")
    tag = a.model.replace("/", "_")
    out = a.out or os.path.join(ROOT, "results", f"ppl_{a.layout}_{tag}.json")

    done = {} if a.redo or not os.path.exists(out) else json.load(open(out))["methods"]
    todo = [m for m in mlist if not all(d in done.get(m, {}) for d in dsets)]
    for m in mlist:
        if m not in todo:
            print(f"{m}: already in {os.path.relpath(out, ROOT)} (--redo to re-run)", flush=True)
    if not todo:
        return
    print(f"model={a.model} layout={a.layout} dtype={dtype} methods={todo} "
          f"iters={a.n_outer}x{a.n_inner} gpu={torch.cuda.get_device_name()}", flush=True)

    tok = modeling.load_tok(a.model)
    ev = data.Evaluator(tok)
    model = modeling.load(a.model, dtype)

    need_calib = any(m not in methods.CALIBRATION_FREE for m in todo)
    need_inputs = any(methods.get_method(m)[1] for m in todo if m != "full")
    imp, acts, calib_s = {}, {}, 0.0
    if need_calib:
        t = time.time()
        imp, acts = data.collect_calibration(model, tok, a.calib_samples, keep_inputs=need_inputs)
        calib_s = time.time() - t
        print(f"calibration: {len(imp)} layers, {calib_s:.1f}s", flush=True)
    snap = modeling.snapshot_weights(model)
    header = {"model": a.model, "layout": a.layout, "dtype": str(dtype), "calib_samples": a.calib_samples,
              "c4_segments": data.C4_SEGMENTS}

    for meth in todo:
        print(f"\n▸ {meth}", flush=True)
        modeling.restore_weights(model, snap)
        res = {}
        if meth != "full":
            fn, _ = methods.get_method(meth, a.n_outer, a.n_inner)
            save = a.save_dir and (meth == "aaac" or meth.startswith("aaac_s"))
            packed = {}
            torch.cuda.synchronize(); t = time.time()
            for n, mod in data.iter_quant_linears(model):
                W, I = mod.weight.data, imp.get(n)
                X = acts[n].cuda() if n in acts else None
                if save:
                    r = (core.aaac_nvfp4(W, I, a.n_outer, a.n_inner) if meth == "aaac"
                         else core.aaac_int4(W, I, S=int(meth.split("_s")[1]), n_outer=a.n_outer, n_inner=a.n_inner))
                    packed[n], Wq = packing.pack(r), r.W_hat
                else:
                    Wq = fn(W, I, X)
                mod.weight.data = Wq.to(W.dtype)
                del X
            torch.cuda.synchronize(); qt = time.time() - t
            print(f"  quantization time: {qt:.1f}s", flush=True)
            res["quant_time_s"] = qt
            if meth not in methods.CALIBRATION_FREE:
                res["calib_time_s"] = calib_s
            if meth.startswith("aaac"):
                res["n_outer"], res["n_inner"] = a.n_outer, a.n_inner
            if packed:
                os.makedirs(a.save_dir, exist_ok=True)
                f = os.path.join(a.save_dir, f"{tag}_{meth}.pt")
                torch.save({"model": a.model, "method": meth, "layers": packed}, f)
                print(f"  saved {f}  ({packing.packed_bits_per_weight(next(iter(packed.values()))):.3f} bits/weight, first layer)")
        res.update(ev.run(model, dsets))
        if a.w4a8:
            with fp8_activations(model):
                res.update({f"{d}_w4a8": v for d, v in ev.run(model, dsets).items()})
        res["gpu"] = torch.cuda.get_device_name()
        print("  " + "  ".join(f"{k}={v:.3f}" for k, v in res.items() if k in dsets or k.endswith("_w4a8")), flush=True)
        M = merge_json(out, {**header, "methods": {meth: res}})["methods"]

    rtn = "nvfp4_rtn" if a.layout == "nvfp4" else "int4_rtn"
    print(f"\n{a.model} ({a.layout})")
    for m, r in M.items():
        rec = ""
        if "full" in M and rtn in M and m not in ("full", rtn) and "wikitext2" in r:
            rec = f"  gap recovery (wiki) {methods.gap_recovery(M['full']['wikitext2'], M[rtn]['wikitext2'], r['wikitext2']):+.1f}%"
        print(f"  {m:<18}" + "".join(f"  {d}={r[d]:.3f}" for d in r if d in ("wikitext2", "c4") or d.endswith("_w4a8")) + rec)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
