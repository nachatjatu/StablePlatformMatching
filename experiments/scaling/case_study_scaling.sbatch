#!/bin/bash
#SBATCH --job-name=case_study_scaling
#SBATCH --array=0-99
#SBATCH --time=7-00:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/case_study_scaling/out/%x_%A_%a.out
#SBATCH --error=logs/case_study_scaling/err/%x_%A_%a.err
# instances: data/scaling_instances_v2 (make_scaling_instances.py; rsync, data/ is not in git)
# --time: 7 days, the QOS maximum; worst case ~147 h (one VRP 1 h + npm_capped ~2 h + 3 methods x 48 h); directives must stay contiguous

# Load required modules
# Gurobi licence from Sherlock's token server; the module version matches the venv's gurobipy (requirements.txt).
ml gurobi/13.0.1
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

# Optional but useful for your own code
export GUROBI_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
# fixed string hashing: set/dict iteration order (and so LP row order) repeats across runs
export PYTHONHASHSEED=0

# Run experiment for this array index; extra arguments (e.g. --mill mill_alt) are passed through
python3 experiments/scaling/case_study_scaling.py $SLURM_ARRAY_TASK_ID "$@"
