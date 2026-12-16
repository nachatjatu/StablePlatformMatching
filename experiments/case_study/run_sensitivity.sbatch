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
# Other mills (MILL=mill_main or mill_alt): the variants' multi-mill copies, data/case_study_instances_v2_<v>_mills
# (make_mill_sets.py --src data/case_study_instances_v2_<v>; the same 12 mills and travel costs as
# case_study_instances_v2_mills) -> results/sens_v2_<v>_<MILL>/:
#   sbatch --array=0-123%25 --job-name=sens_main --export=ALL,MILL=mill_main experiments/case_study/run_sensitivity.sbatch
#   sbatch --array=0-123%25 --job-name=sens_alt  --export=ALL,MILL=mill_alt  experiments/case_study/run_sensitivity.sbatch
#   fingerprints of the _mills copies: rate 0eb58961a266e74a, hinge 60d244d1d6e808aa,
#   nolandcover caaaf9cdf8e7a4a0, q080 5f78e0b2faf61536, q090 4b9084a3d634bbc7, q110 90b76ede2e62bae8
#   summary: chosen = that mill's main run, e.g.
#   python3 experiments/case_study/sensitivity.py chosen=results/case_study_v2_mill_main rate=results/sens_v2_rate_mill_main ... \
#       --out results/sensitivity_kappa1_mill_main.csv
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

RESULTS_ROOT=${RESULTS_ROOT:-results}  # e.g. --export=ALL,RESULTS_ROOT=results/bestfirst
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(rate hinge nolandcover q080 q090 q110)
status=0
for v in "${VARIANTS[@]}"; do
  echo "=== variant $v"
  if [ -z "$MILL" ]; then
    python3 experiments/case_study/run_case_study.py $SLURM_ARRAY_TASK_ID --kappa1 \
      --instances data/case_study_instances_v2_$v --results $RESULTS_ROOT/sens_v2_$v || status=1
  else
    python3 experiments/case_study/run_case_study.py $SLURM_ARRAY_TASK_ID --kappa1 --mill $MILL \
      --instances data/case_study_instances_v2_${v}_mills --results $RESULTS_ROOT/sens_v2_${v}_${MILL} || status=1
  fi
done
exit $status
