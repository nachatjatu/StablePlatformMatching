#!/bin/bash
#SBATCH --job-name=bench_v2
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/bench_v2/out/%x_%A_%a.out
#SBATCH --error=logs/bench_v2/err/%x_%A_%a.err
# --time: 12 h is generous (3 methods x 3 h limit + exact VRPs); the paper B&B takes seconds on these days

# One array task per v2 day (index = sorted file order, 0 = 2020-05-02 .. 123 = 2021-04-29); it solves
# paper_bnb, paper_bnb_random and lagrangian_bnp at kappa = 1, eps_bar = 3 (bench_case_study.py),
# saving after each method; resubmitting a task resumes. Submit from the repo root:
#   mkdir -p logs/bench_v2/{out,err}
#   sbatch --array=0-123%25 experiments/case_study/bench_case_study.sbatch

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

python3 experiments/case_study/bench_case_study.py $SLURM_ARRAY_TASK_ID
