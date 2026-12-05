"""Official AutoAWQ INT4-g128 baseline (needs the separate AutoAWQ environment, see README).

  AutoAWQForCausalLM.from_pretrained -> quantize(zero_point=True, q_group_size=128, w_bit=4, GEMM)
  -> save_quantized -> from_quantized(fuse_layers=False) -> FP16 perplexity

  python scripts/autoawq_baseline.py --model Qwen/Qwen2.5-0.5B --w4a8

--w4a8 attaches the per-tensor FP8 activation hook (aaac/fp8.py) to every nn.Linear and every
AutoAWQ WQLinear_GEMM layer.
"""
import argparse, json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from aaac import data
from aaac.fp8 import fp8_activations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--datasets", default="wikitext2,c4")
    p.add_argument("--w4a8", action="store_true")
    p.add_argument("--save-dir", default=None, help="keep the packed AutoAWQ model here")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from awq import AutoAWQForCausalLM
    from awq.modules.linear.gemm import WQLinear_GEMM
    from transformers import AutoTokenizer
    import awq, transformers

    out = a.out or os.path.join(ROOT, "results", f"autoawq_{a.model.replace('/', '_')}.json")
    dsets = a.datasets.split(",")
    if os.path.exists(out):
        old = json.load(open(out))
        if all(d in old for d in dsets) and (not a.w4a8 or all(f"{d}_w4a8" in old for d in dsets)):
            print(f"already in {out}"); return

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ev = data.Evaluator(tok)
    cfg = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    t = time.time()
    m = AutoAWQForCausalLM.from_pretrained(a.model)
    m.quantize(tok, quant_config=cfg)
    qt = time.time() - t
    d = a.save_dir or tempfile.mkdtemp(prefix="awq_")
    m.save_quantized(d)
    tok.save_pretrained(d)
    del m
    data.free()
    model = AutoAWQForCausalLM.from_quantized(d, fuse_layers=False).model.to("cuda").eval()

    res = {"model": a.model, "autoawq": awq.__version__, "transformers": transformers.__version__,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "quant_time_s": qt,
           "c4_segments": data.C4_SEGMENTS}
    res.update(ev.run(model, dsets))
    if a.w4a8:
        with fp8_activations(model, (nn.Linear, WQLinear_GEMM)):
            res.update({f"{k}_w4a8": v for k, v in ev.run(model, dsets).items()})
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
