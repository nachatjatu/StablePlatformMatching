#!/bin/bash
#SBATCH --job-name=case_study_frac
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/case_study_frac/out/%x_%A_%a.out
#SBATCH --error=logs/case_study_frac/err/%x_%A_%a.err

# Fractional bound for the v1.3 case study (run_fractional.py): one array task per day, the same
# index as run_case_study.sbatch (index j = j-th file in sorted order, 0 = 2020-05-02 ..
# 123 = 2021-04-29). Each task solves all 144 scenarios and saves after each, so resubmitting a
# task resumes. Independent of the main run: the two can be queued at the same time.
#   instance set: 18.2 min/t, 3,742 farmers, 5,578.2 t; check on the cluster with
#   sha256sum data/case_study_instances_v13/MANIFEST.json | cut -c1-16   -> 62b75c700803ce0e  (124 days; 63f002fb53f53f54 = the 125-day set of the 4d784e3 runs)
#   mkdir -p logs/case_study_frac/out logs/case_study_frac/err
#   smoke test: sbatch --array=91,26 experiments/fractional_pctsp/run_fractional.sbatch
#   main run:   sbatch --array=0-123%25 experiments/fractional_pctsp/run_fractional.sbatch
# Defaults: --instances data/case_study_instances_v13 --results results/case_study_v13_frac
# (arguments after the script name are passed on). When both runs are done:
#   python experiments/fractional_pctsp/check_fractional.py results/case_study_v13_frac results/case_study_v13
# Variants with the place-level regularity rule (see run_case_study.sbatch for fingerprints):
#   sbatch --array=0-123%25 --job-name=frac_f2 experiments/fractional_pctsp/run_fractional.sbatch \
#          --instances data/case_study_instances_v13_f2 --results results/case_study_v13_f2_frac
#   sbatch --array=0-123%25 --job-name=frac_f2_ols experiments/fractional_pctsp/run_fractional.sbatch \
#          --instances data/case_study_instances_v13_f2_ols --results results/case_study_v13_f2_ols_frac
# Mill robustness (v2 multi-mill set, see run_case_study.sbatch); pass the same --mill as the main run:
#   sbatch --array=0-123%25 --job-name=frac_main experiments/fractional_pctsp/run_fractional.sbatch \
#          --instances data/case_study_instances_v2_mills --mill mill_main --results results/case_study_v2_mill_main_frac
#   sbatch --array=0-123%25 --job-name=frac_alt experiments/fractional_pctsp/run_fractional.sbatch \
#          --instances data/case_study_instances_v2_mills --mill mill_alt --results results/case_study_v2_mill_alt_frac
#   python experiments/fractional_pctsp/check_fractional.py results/case_study_v2_mill_main_frac results/case_study_v2_mill_main
#   python experiments/fractional_pctsp/check_fractional.py results/case_study_v2_mill_alt_frac results/case_study_v2_mill_alt

# Same environment as run_case_study.sbatch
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

python3 experiments/fractional_pctsp/run_fractional.py $SLURM_ARRAY_TASK_ID "$@"
