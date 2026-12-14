#!/bin/bash
#SBATCH --job-name=css_method
#SBATCH --time=10:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/case_study_scaling_method/out/%x_%A_%a.out
#SBATCH --error=logs/case_study_scaling_method/err/%x_%A_%a.err
# One (instance, method) pair per array task, reusing the instance's saved VRP solution
# (case_study_scaling.py --method --routes-from). PAIRS is a text file with one "JOB_ID METHOD" per
# line; array index i runs line i + 1. Submit with --array=0-(lines - 1), e.g.
#   sbatch --array=0-$(( $(wc -l < pairs.txt) - 1 )) experiments/scaling/case_study_scaling_method.sbatch \
#       pairs.txt results/case_study_scaling_v5 results/case_study_scaling_v5_methods
# --time: the method's 8 h search limit + setup (~minutes) + margin. The method stops itself at 8 h
# and saves; the Slurm limit is a backstop (a task Slurm kills saves nothing, and shows as TIMEOUT).
# directives must stay contiguous

PAIRS=$1
ROUTES_FROM=$2
RESULTS=$3

ml gurobi/13.0.1
ml python/3.12
ml py-numpy/2.2.6
ml viz
ml py-matplotlib/3.10.3_py312
ml physics
ml py-pillow-simd/10.2.0
ml py-pyproj/3.7.2
ml py-scipy/1.16.0_py312

cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
echo "Using python: $(which python3) ($(python3 --version 2>&1))"
module list 2>&1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GUROBI_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0

read -r JOB METHOD <<< "$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$PAIRS")"
if [ -z "$JOB" ] || [ -z "$METHOD" ]; then
  echo "no pair on line $(( SLURM_ARRAY_TASK_ID + 1 )) of $PAIRS" >&2
  exit 1
fi
echo "pair: job $JOB, method $METHOD"

python3 experiments/scaling/case_study_scaling.py "$JOB" --method "$METHOD" \
  --routes-from "$ROUTES_FROM" --results "$RESULTS"
