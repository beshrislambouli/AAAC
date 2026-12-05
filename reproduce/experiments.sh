# Every experiment, as a list of jobs.  Sourced by run_local.sh and run_slurm.sh, which define
#   job NAME HOURS ENV SCRIPT [ARGS...]
# HOURS is a rough single-H100 estimate (model download not included), ENV is "main" or "awq".
# Stage "main" holds every perplexity / timing experiment; stage "downstream" the optional
# lm-eval accuracies, which take much longer.

NV="full,nvfp4_rtn,if4,awq,aaac"
I4="full,int4_rtn,aaac_s128,aaac_s16"

stage_main() {
    # tests
    job tests 0.2 main -m pytest -q tests

    # NVFP4 layout (groups of 16): full, RTN, IF4, AWQ, AAAC on WikiText-2 and C4
    for m in Qwen/Qwen2.5-0.5B meta-llama/Llama-3.2-1B Qwen/Qwen3.5-2B meta-llama/Llama-3.2-3B Qwen/Qwen3.5-4B; do
        job "nv-${m##*/}" 0.5 main scripts/run_ppl.py --layout nvfp4 --model $m --methods $NV
    done
    for m in Qwen/Qwen2.5-7B meta-llama/Llama-3.1-8B Qwen/Qwen3.5-9B; do
        job "nv-${m##*/}" 1 main scripts/run_ppl.py --layout nvfp4 --model $m --methods $NV
    done
    for m in Qwen/Qwen2.5-14B Qwen/Qwen3.5-27B Qwen/Qwen2.5-32B; do
        job "nv-${m##*/}" 3 main scripts/run_ppl.py --layout nvfp4 --model $m --methods $NV
    done

    # INT4 layout (groups of 128), W4A16 and W4A8, plus the official AutoAWQ baseline
    for m in Qwen/Qwen2.5-0.5B meta-llama/Llama-3.2-3B Qwen/Qwen2.5-7B meta-llama/Llama-3.1-8B Qwen/Qwen2.5-14B; do
        h=0.5; case $m in *7B|*8B) h=1;; *14B) h=2;; esac
        job "i4-${m##*/}" $h main scripts/run_ppl.py --layout int4 --model $m --methods $I4 --w4a8
        job "awq-${m##*/}" $h awq scripts/autoawq_baseline.py --model $m --w4a8
    done
    # INT4 layout, LLaMA-1/2
    for m in huggyllama/llama-7b NousResearch/Llama-2-7b-hf huggyllama/llama-13b NousResearch/Llama-2-13b-hf; do
        h=1; case $m in *13b*) h=2;; esac
        job "i4-${m##*/}" $h main scripts/run_ppl.py --layout int4 --model $m --methods $I4
        job "awq-${m##*/}" $h awq scripts/autoawq_baseline.py --model $m
    done

    # layer output error of each step of AAAC (NVFP4)
    for m in meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B Qwen/Qwen3.5-4B; do
        job "steps-${m##*/}" 0.2 main scripts/run_steps.py --model $m
    done

    # sensitivity: iteration budget and calibration size
    job abl-iters-nv   0.5 main scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout nvfp4 --sweep iters
    job abl-iters-s16  0.5 main scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout int4 --S 16 --sweep iters
    job abl-iters-s128 0.5 main scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout int4 --S 128 --sweep iters
    job abl-calib-nv   0.5 main scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout nvfp4 --sweep calib
    job abl-calib-s16  0.5 main scripts/run_ablation.py --model Qwen/Qwen2.5-0.5B --layout int4 --S 16 --sweep calib
}

stage_downstream() {
    # one job per model, method and task group (generation tasks at batch 16, log-likelihood at 4;
    # at 27B the log-likelihood tasks run at batch 1 to fit the logits next to the model on 80 GB)
    for m in Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
        t=${m//\//_}; g=1.5; l=1; lb=4; [ $m = Qwen/Qwen3.5-27B ] && { g=4; l=4; lb=1; }
        for meth in full nvfp4_rtn if4 awq aaac; do
            job "ds-${m##*/}-$meth-gen" $g main scripts/run_downstream.py --model $m --methods $meth \
                --tasks bbh,math --batch-size 16 --out results/downstream_${t}_gen.json
            job "ds-${m##*/}-$meth-ll" $l main scripts/run_downstream.py --model $m --methods $meth \
                --tasks mmlu,hellaswag,arc_c,piqa,gpqa,musr --batch-size $lb --out results/downstream_${t}_ll.json
        done
    done
}
