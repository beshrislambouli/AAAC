#!/bin/bash
# Submit the experiments to Slurm as parallel lanes of chained jobs (one GPU per job).
#
#   bash reproduce/run_slurm.sh [main|downstream]
#
# Jobs whose estimate is at most SHORT_MAX_HOURS go to the SHORT_LANES short lanes, the others
# to the LONG_LANES long lanes; within its class a job joins the lane with the least estimated
# work.  Each job runs after the previous job of its lane ends (whatever its outcome).
#
#   SHORT_LANES=2 LONG_LANES=2   number of lanes (GPUs in use at a time = sum)
#   SHORT_MAX_HOURS=1            estimate threshold between the classes
#   SBATCH_SHORT / SBATCH_LONG   extra sbatch arguments per class, e.g.
#                                "--partition=debug --gres=gpu:h100:1"
#   SHORT_TIME_LIMIT=2           hours, cap of the short lanes' --time
#   MEM                          memory per job (default 240G; the 27B/32B AWQ runs keep all layer inputs in RAM)
#   GPU_ARG                      how one GPU is requested (default --gpus=1), e.g. --gres=gpu:h100:1
#   PYTHON / PYTHON_AWQ          interpreters (default .venv/bin/python, .venv_awq/bin/python)
#   LANE_AFTER                   start lanes after given jobs, e.g. "s0=1234 l0=1235"
#   SKIP_JOBS                    regex of job names not to submit (e.g. already finished)
#   DRY=1                        print the sbatch commands only
#
# Each job gets --time = max(1 h, 2 x estimate), capped at SHORT_TIME_LIMIT on short lanes.
# The environment of this shell (HF_TOKEN, HF_HOME, ...) is passed to the jobs.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SHORT_LANES=${SHORT_LANES:-2}; LONG_LANES=${LONG_LANES:-2}
SHORT_MAX_HOURS=${SHORT_MAX_HOURS:-1}; SHORT_TIME_LIMIT=${SHORT_TIME_LIMIT:-2}
abspath() { case $1 in /*) echo "$1";; *) echo "$ROOT/$1";; esac; }
PY_main=$(abspath "${PYTHON:-.venv/bin/python}")
PY_awq=$(abspath "${PYTHON_AWQ:-.venv_awq/bin/python}")
GPU_ARG=${GPU_ARG:---gpus=1}
# wait (up to 5 min) until the allocated GPU accepts a CUDA context: a GPU can still be held
# for a moment by the previous job's exiting process
GPU_WAIT="for i in \$(seq 30); do $PY_main -c 'import torch; torch.zeros(1).cuda()' 2>/dev/null && break; sleep 10; done"
mkdir -p logs
declare -A LAST LOAD
for ((i = 0; i < SHORT_LANES; i++)); do LOAD[s$i]=0; done
for ((i = 0; i < LONG_LANES; i++)); do LOAD[l$i]=0; done
for kv in $LANE_AFTER; do LAST[${kv%%=*}]=${kv#*=}; done     # e.g. LANE_AFTER="s0=123 l0=456"

job() {
    local name=$1 hours=$2 env=$3; shift 3
    if [ -n "$SKIP_JOBS" ] && [[ $name =~ ^($SKIP_JOBS)$ ]]; then return; fi
    local cls=l n=$LONG_LANES extra=$SBATCH_LONG
    if awk "BEGIN{exit !($hours <= $SHORT_MAX_HOURS)}" && [ "$SHORT_LANES" -gt 0 ] || [ "$LONG_LANES" -eq 0 ]; then
        cls=s; n=$SHORT_LANES; extra=$SBATCH_SHORT
    fi
    local lane=$cls'0'
    for ((i = 1; i < n; i++)); do
        awk "BEGIN{exit !(${LOAD[$cls$i]} < ${LOAD[$lane]})}" && lane=$cls$i
    done
    LOAD[$lane]=$(awk "BEGIN{print ${LOAD[$lane]} + $hours}")
    local t; t=$(awk -v h="$hours" -v c="$cls" -v cap="$SHORT_TIME_LIMIT" \
        'BEGIN{m = 2*h*60; if (m < 60) m = 60; if (c == "s" && m > cap*60) m = cap*60; printf "%d", m}')
    local dep=""; [ -n "${LAST[$lane]}" ] && dep="--dependency=afterany:${LAST[$lane]}"
    local py=PY_$env
    local cmd=(sbatch --parsable --job-name="$name" --time="$t" $GPU_ARG --cpus-per-task=8 --mem=${MEM:-240G}
               --requeue --output="$ROOT/logs/%x-%j.out" $extra $dep
               --wrap="cd $ROOT && $GPU_WAIT && ${!py} $*")
    if [ -n "$DRY" ]; then echo "[$lane] ${cmd[*]}"; LAST[$lane]=DRY; return; fi
    LAST[$lane]=$("${cmd[@]}")
    echo "${LAST[$lane]} [$lane, ${hours}h] $name"
}
source reproduce/experiments.sh
"stage_${1:-main}"
echo "estimated hours per lane:"; for k in "${!LOAD[@]}"; do echo "  $k ${LOAD[$k]}"; done
echo "when all jobs have finished: python scripts/make_tables.py"
