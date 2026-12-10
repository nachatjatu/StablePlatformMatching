#!/bin/bash
#SBATCH --job-name=case_study
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/case_study/out/%x_%A_%a.out
#SBATCH --error=logs/case_study/err/%x_%A_%a.err

# One array task per instance (index into the sorted files of data/case_study_instances); it
# solves all 144 scenarios, saving after each, so resubmitting a task resumes where it stopped.
# Give the range at submission:
#   batch 1 (pilot, cycles 0-10):  sbatch --array=0-153%40   experiments/case_study/run_case_study.sbatch
#   batch 2 (cycles 11-20):        sbatch --array=154-293%40 experiments/case_study/run_case_study.sbatch
#   batch 3 / 4 / 5:               294-433, 434-573, 574-713
#   smoke test (3 instances):      sbatch --array=0,3,140 experiments/case_study/run_case_study.sbatch
# Arguments after the script name are passed to run_case_study.py, e.g. the 12-intermediary variant
# (instances from experiments/case_study/permuted/drop_inactive.py), throttled to 20 tasks at a time:
#   sbatch --array=0-713%20 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_12 --results results/case_study_12
# The routing tree spans the mill and farmers only (--tree farmers, the default). Runs up to
# results/case_study_12_cap spanned the intermediary bases too; add --tree all to reproduce them.
# Main run (12 intermediaries, capped, farmer-only tree):
#   sbatch --array=0-713%20 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_12_cap --results results/case_study_12_cap_farmtree
# Protocol v1.3 daily instances (InstancePipeline; 125 observed days, one farmer per pickup;
# index j = j-th file in sorted order, 0 = 2020-05-02 .. 124 = 2021-04-29; MANIFEST.json is checked):
#   smoke test (smallest day, slowest setup):
#   sbatch --array=91,26 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13 --results results/case_study_v13
#   instance set: 18.2 min/t, 3,742 farmers, 5,578.2 t; check on the cluster with
#   sha256sum data/case_study_instances_v13/MANIFEST.json | cut -c1-16   -> 63f002fb53f53f54
#   main run:
#   sbatch --array=0-124%25 experiments/case_study/run_case_study.sbatch \
#          --instances data/case_study_instances_v13 --results results/case_study_v13

# Licence setup only (Sherlock's token server). The solver is gurobipy 12.0.3 from the venv
# (requirements.txt); every result file records gurobi_library_version = 12.0.3.
ml gurobi/11.0.2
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
