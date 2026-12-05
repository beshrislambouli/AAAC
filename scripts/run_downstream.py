"""Downstream accuracy with lm-evaluation-harness (NVFP4 layout, BF16 model).

Each task uses lm-eval's default few-shot setting.  Reported metric: acc_norm for ARC,
HellaSwag and PIQA, math_verify for minerva_math, otherwise acc_norm > acc > exact_match.
All raw lm-eval metrics are kept in the output JSON under "raw".

  python scripts/run_downstream.py --model Qwen/Qwen3.5-9B --methods full,nvfp4_rtn,if4,awq,aaac \
      --tasks bbh,math --batch-size 16 --out results/downstream_Qwen_Qwen3.5-9B_gen.json
"""
import argparse, json, os, sys, time
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on long batches
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from aaac import data, methods, modeling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_MAP = {"math": "minerva_math", "gpqa": "leaderboard_gpqa", "musr": "leaderboard_musr",
            "bbh": "leaderboard_bbh", "mmlu": "mmlu", "hellaswag": "hellaswag", "arc_c": "arc_challenge",
            "piqa": "piqa"}
METRIC = {"arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none", "piqa": "acc_norm,none",
          "minerva_math": "math_verify,none"}


def pick(task_result, task_name):
    """The reported accuracy (in %) of one lm-eval task result."""
    pref = METRIC.get(task_name)
    if pref and pref in task_result:
        return task_result[pref] * 100
    for k in ["acc_norm,none", "acc,none", "exact_match,strict-match", "exact_match,flexible-extract"]:
        if isinstance(task_result.get(k), (int, float)):
            return task_result[k] * 100
    return None


def main():
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--methods", default="full,nvfp4_rtn,if4,awq,aaac")
    p.add_argument("--tasks", default="bbh,math,mmlu,hellaswag,arc_c,piqa,gpqa,musr",
                   help=f"short names {sorted(TASK_MAP)} or any lm-eval task")
    p.add_argument("--batch-size", default="16")
    p.add_argument("--limit", type=float, default=None, help="examples per task (for a quick test)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    tasks = [TASK_MAP.get(t, t) for t in a.tasks.split(",")]
    mlist = a.methods.split(",")
    out = a.out or os.path.join(ROOT, "results", f"downstream_{a.model.replace('/', '_')}.json")
    done = json.load(open(out)) if os.path.exists(out) else {}
    todo = [m for m in mlist if m not in done]
    if not todo:
        print("all methods already done"); return

    tok = modeling.load_tok(a.model)
    model = modeling.load(a.model, torch.bfloat16)
    imp, acts = {}, {}
    if any(m not in methods.CALIBRATION_FREE for m in todo):
        imp, acts = data.collect_calibration(model, tok, keep_inputs=any(
            methods.get_method(m)[1] for m in todo if m != "full"))
    snap = modeling.snapshot_weights(model)

    for meth in todo:
        print(f"\n▸ {meth}", flush=True)
        modeling.restore_weights(model, snap)
        if meth != "full":
            fn, _ = methods.get_method(meth)
            for n, mod in data.iter_quant_linears(model):
                X = acts[n].cuda() if n in acts else None
                mod.weight.data = fn(mod.weight.data, imp.get(n), X).to(mod.weight.dtype)
                del X
        bs = a.batch_size if a.batch_size == "auto" else int(a.batch_size)
        kw = dict(model=HFLM(pretrained=model, tokenizer=tok, batch_size=bs), tasks=tasks, batch_size=bs)
        if a.limit is not None:
            kw["limit"] = int(a.limit) if a.limit > 1 else a.limit
        t = time.time()
        r = lm_eval.simple_evaluate(**kw)
        accs = {tn: v for tn, tr in r["results"].items() if (v := pick(tr, tn)) is not None}
        res = {"accs": accs, "eval_time_s": time.time() - t, "gpu": torch.cuda.get_device_name(),
               "raw": {k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float))}
                       for k, v in r["results"].items()}}
        for tn in tasks:
            print(f"  {tn}: {accs.get(tn, float('nan')):.2f}", flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        old = json.load(open(out)) if os.path.exists(out) else {}
        json.dump({**old, meth: res}, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
