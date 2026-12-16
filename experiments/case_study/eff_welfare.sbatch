#!/bin/bash
#SBATCH --job-name=eff_welfare
#SBATCH --time=03:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/eff_welfare/out/%x_%A_%a.out
#SBATCH --error=logs/eff_welfare/err/%x_%A_%a.err

# Welfare range at y_eff for the inefficient instances of the main run (eff_welfare.py); one task per day,
# resumable. Days without inefficient instances exit before the VRP setup.
#   mkdir -p logs/eff_welfare/{out,err}
#   sbatch --array=0-123%50 experiments/case_study/eff_welfare.sbatch \
#          --src results/case_study_v2_mill_main --instances data/case_study_instances_v2_mills \
#          --mill mill_main --results results/case_study_v2_mill_main_eff_welfare --check-opt

# Licence setup only (the cluster's Gurobi token server). The solver is gurobipy 13.0.1 from the venv
# (requirements.txt); every result file records gurobi_library_version (12.0.3 for the v1.3 runs of 4d784e3).
# Gurobi licence from the cluster's token server; the module version matches the venv's gurobipy (requirements.txt).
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

python3 experiments/case_study/eff_welfare.py $SLURM_ARRAY_TASK_ID "$@"
