#!/bin/bash
#SBATCH --job-name=exp_17_uncapped
#SBATCH --array=0-139%20
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/exp_17_uncapped/out/%x_%A_%a.out
#SBATCH --error=logs/exp_17_uncapped/err/%x_%A_%a.err

# Usage: sbatch experiments/archive/exp_17/exp_17.sbatch A   (or B)
# One array task per instance; it solves every cell of the chosen grid, checkpointing
# after each cell, so resubmitting a timed-out task resumes where it stopped.
GRID=${1:?usage: sbatch exp_17.sbatch A|B}

# Load required modules
ml gurobi/11.0.2
ml python/3.12
ml py-numpy/2.2.6
ml viz
ml py-matplotlib/3.10.3_py312
ml physics
ml py-pillow-simd/10.2.0
ml py-pyproj/3.7.2
ml py-scipy/1.16.0_py312

# cd to repo root (wherever sbatch was submitted from)
cd $SLURM_SUBMIT_DIR

# activate the venv after loading modules, so its python comes first on PATH
source .venv/bin/activate
echo "Using python: $(which python3) ($(python3 --version 2>&1))"
module list 2>&1

# Keep all native libraries within the CPUs requested from SLURM
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export VECLIB_MAXIMUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export GUROBI_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

python3 experiments/archive/exp_17/exp_17.py $SLURM_ARRAY_TASK_ID $GRID
