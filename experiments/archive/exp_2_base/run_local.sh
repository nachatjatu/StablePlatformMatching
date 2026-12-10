#!/bin/bash
# Run exp_2_base locally: all 140 jobs, PARALLEL at a time, one solver thread each.
# Skips jobs whose results file already exists, so it can be stopped and restarted.
# Usage (from the repo root): bash experiments/archive/exp_2_base/run_local.sh [PARALLEL]
set -u
PARALLEL=${1:-12}
cd "$(dirname "$0")/../.."
source .venv/bin/activate
mkdir -p logs/exp_2_base_exact

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GUROBI_THREADS=1 PYTHONUNBUFFERED=1

run_job() {
    job=$1
    out="results/exp_2_base_exact/job_${job}/job_${job}.json.gz"
    if [ -f "$out" ]; then
        echo "skip job $job (done)"
        return 0
    fi
    start=$(date +%s)
    if python experiments/archive/exp_2_base/exp_2_base.py "$job" > "logs/exp_2_base_exact/local_job_${job}.log" 2>&1; then
        echo "done job $job in $(( $(date +%s) - start ))s"
    else
        echo "FAILED job $job (see logs/exp_2_base_exact/local_job_${job}.log)"
    fi
}
export -f run_job

# largest epsilon first (job = instance * 10 + epsilon index), so the slowest jobs start early
for eps in 9 8 7 6 5 4 3 2 1 0; do
    for inst in $(seq 0 13); do
        echo $(( inst * 10 + eps ))
    done
done | xargs -P "$PARALLEL" -I{} bash -c 'run_job {}'

n_done=$(ls results/exp_2_base_exact/job_*/job_*.json.gz 2>/dev/null | wc -l | tr -d ' ')
echo "finished: ${n_done}/140 jobs have results"
