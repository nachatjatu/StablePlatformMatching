#!/bin/bash
#SBATCH --job-name=sens_v2
#SBATCH --time=03:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/sensitivity/out/%x_%A_%a.out
#SBATCH --error=logs/sensitivity/err/%x_%A_%a.err
# Sensitivity runs, one array task per day for ALL variants (keeps the job count at 124):
# task i solves day i (sorted order) of each variant on the slice kappa_dev = kappa_cost = 1,
# eps_bar = 1..9 (run_case_study.py --kappa1) -> results/sens_v2_<variant>/. Resubmitting a task
# resumes: finished scenarios are skipped.
#   mkdir -p logs/sensitivity/{out,err}
#   sbatch --array=0-123%25 experiments/case_study/run_sensitivity.sbatch
#   only some variants:  sbatch --array=0-123%25 experiments/case_study/run_sensitivity.sbatch rate hinge
# Variants and fingerprints (sha256sum data/case_study_instances_v2_<v>/MANIFEST.json | cut -c1-16):
#   rate 9814ad6e558cbbf9, hinge 0fbb58e1e09ce231, nolandcover c92feb39aceeddd6,
#   q080 cbaf5b7f6c84d9bb, q090 704f6e5732864585, q110 7876b68eefee9537
# The chosen v2 set's slice comes from the main run (results/case_study_v2). Summary:
#   python3 experiments/case_study/sensitivity.py chosen=results/case_study_v2 rate=results/sens_v2_rate ...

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

VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(rate hinge nolandcover q080 q090 q110)
status=0
for v in "${VARIANTS[@]}"; do
  echo "=== variant $v"
  python3 experiments/case_study/run_case_study.py $SLURM_ARRAY_TASK_ID --kappa1 \
    --instances data/case_study_instances_v2_$v --results results/sens_v2_$v || status=1
done
exit $status
