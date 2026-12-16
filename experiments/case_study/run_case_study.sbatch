#!/bin/bash
#SBATCH --job-name=case_study
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/case_study/out/%x_%A_%a.out
#SBATCH --error=logs/case_study/err/%x_%A_%a.err

# One array task per instance (index into the sorted files of --instances); it solves all 144
# scenarios, saving after each, so resubmitting a task resumes where it stopped. Arguments after
# the script name are passed to run_case_study.py. Earlier instance families (the 714 permuted
# instances and their 12-intermediary and capped variants) and their commands are under the git
# tag pre-cleanup-2026-12.
# Protocol v2 daily instances (124 days, all 14 intermediaries; fingerprint 8644f1a15255945a):
#   sbatch --array=0-123%25 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v2 --results results/case_study_v2
#   sensitivity (kappa = 1 slice of six variants, one 124-task array): experiments/case_study/run_sensitivity.sbatch
# Mill robustness: v2 with 12 candidate mills per file (make_mill_sets.py; fingerprint b35967e740e67b38);
# --mill picks one by id, same seeds as the v2 runs; mill_7 (the default) reproduces the v2 inputs exactly
# (= results/case_study_v2):
#   sbatch --array=0-123%25 --job-name=cs_main experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v2_mills --mill mill_main --results results/case_study_v2_mill_main
#   sbatch --array=0-123%25 --job-name=cs_alt experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v2_mills --mill mill_alt --results results/case_study_v2_mill_alt
# Restrictions to the day's active trucks at mill_main (--restrict match | match_stability | drop), with both
# active sets (--active covered: complete GPS, needs data/case_study_v2_coverage.json; --active collecting:
# trucks with farmers); see run_case_study.py and RUNS_2026-12.md:
#   for A in covered collecting; do for R in match match_stability drop; do
#     sbatch --array=0-123%25 --time=03:00:00 --job-name=cs_${R}_${A} experiments/case_study/run_case_study.sbatch \
#            --instances data/case_study_instances_v2_mills --mill mill_main --restrict $R --active $A \
#            --results results/case_study_v2_mill_main_${R}_${A}
#   done; done
# Protocol v1.3 daily instances (InstancePipeline; 124 observed days, one farmer per pickup;
# index j = j-th file in sorted order, 0 = 2020-05-02 .. 123 = 2021-04-29; MANIFEST.json is checked):
#   smoke test (smallest day, slowest setup):
#   sbatch --array=91,26 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13 --results results/case_study_v13
#   instance set: 18.2 min/t, 3,742 farmers, 5,578.2 t; check on the cluster with
#   sha256sum data/case_study_instances_v13/MANIFEST.json | cut -c1-16   -> 62b75c700803ce0e  (124 days; 63f002fb53f53f54 = the 125-day set of the 4d784e3 runs)
#   main run:
#   sbatch --array=0-123%25 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13 --results results/case_study_v13
# Variants of v1.3 with Dan's place-level regularity rule (F2: >= 2 dates and median gap > 4 days per place;
# still one farmer per pickup), same 124 days and the same index -> same seeds:
#   v1.3-f2     (18.2 min/t; 2,541 farmers, 4,094.3 t; fingerprint be0192be841316ff)
#   sbatch --array=0-123%25 --job-name=cs_f2 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13_f2 --results results/case_study_v13_f2
#   v1.3-f2-ols (tons = 0.692 t + 0.02398 t/min x dwell; 2,541 farmers, 3,853.2 t; fingerprint 1d7fa9485c442d8d)
#   sbatch --array=0-123%25 --job-name=cs_f2_ols experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13_f2_ols --results results/case_study_v13_f2_ols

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

python3 experiments/case_study/run_case_study.py $SLURM_ARRAY_TASK_ID "$@"
