#!/bin/bash
# Run the experiments one after another on the local GPU.
#
#   bash reproduce/run_local.sh              # stage "main" (all perplexity / timing results)
#   bash reproduce/run_local.sh downstream   # optional lm-eval accuracies (long)
#   DRY=1 bash reproduce/run_local.sh        # only print the commands
#
# PYTHON / PYTHON_AWQ select the interpreters of the main and AutoAWQ environments
# (default .venv/bin/python and .venv_awq/bin/python).  Logs go to logs/NAME.log.
# Finished results are skipped when a job is run again.
cd "$(dirname "$0")/.."
PY_main=${PYTHON:-.venv/bin/python}
PY_awq=${PYTHON_AWQ:-.venv_awq/bin/python}
mkdir -p logs
fail=0
job() {
    local name=$1 env=$3; shift 3
    local py=PY_$env
    if [ -n "$DRY" ]; then echo "${!py} $*"; return; fi
    echo "[$(date +%H:%M:%S)] $name"
    "${!py}" "$@" > "logs/$name.log" 2>&1 || { echo "  FAILED (see logs/$name.log)"; fail=1; }
}
source reproduce/experiments.sh
"stage_${1:-main}"
[ -z "$DRY" ] && python3 scripts/make_tables.py > /dev/null && echo "wrote results/RESULTS.md"
exit $fail
