#!/bin/bash
# Rerun every paper B&B result with best-first node selection (December 2026, branch best-first).
#
# Until 2026-12-15 paper_bnb* processed the node whose branching candidate had the largest violation;
# best-first (node_selection="best_bound", now the default) processes the node with the highest upper
# bound, as §4.1 describes. Both are exact, but every number has to come from one rule, so ALL
# B&B-based results are rerun. Everything goes to $ROOT (default results/bestfirst/<usual folder name>),
# so nothing old is overwritten.
#
# Submit from a SEPARATE checkout of branch best-first (running jobs keep their own code), with .venv
# and data symlinked from the main clone and modules loaded. Two waves, to stay under MaxSubmitPU 2000:
#   WAVE=1   scaling (paper_bnb, paper_bnb_random on all 100 instances; VRPs reused via ROUTES_FROM)
#            + main case study (mill_main, mill_alt, mill_7) + 6 restricted runs + 3 fractional runs
#            = 200 + 3x124 + 6x124 + 3x124 = 1,688 tasks
#   WAVE=2   sensitivity (6 variants x mill_7/mill_main/mill_alt, 3 arrays) + eff_welfare (main, alt)
#            = 5 x 124 = 620 tasks; needs wave 1's main case study for eff_welfare's --src
# Case-study arrays get nice 0, scaling NICE (default 100), so freed slots go to the short case-study tasks.
#
# Usage:
#   ROUTES_FROM=$SCRATCH/spm-git/results/case_study_scaling_v5 DRY_RUN=1 WAVE=1 bash experiments/submit_bestfirst_2026-12.sh
#   ROUTES_FROM=$SCRATCH/spm-git/results/case_study_scaling_v5 WAVE=1 bash experiments/submit_bestfirst_2026-12.sh
#   WAVE=2 bash experiments/submit_bestfirst_2026-12.sh
set -euo pipefail

WAVE=${WAVE:?set WAVE=1 or WAVE=2}
ROOT=${ROOT:-results/bestfirst}
NICE=${NICE:-100}
DRY_RUN=${DRY_RUN:-0}
SMOKE=${SMOKE:-0}
PYPATH=${PYPATH-$PWD/src}
I=data/case_study_instances_v2_mills

[ -f experiments/case_study/run_case_study.py ] || { echo "run from the repo root"; exit 1; }
grep -q 'node_selection: str = "best_bound"' src/stable_platform_matchings/optimization/options.py \
  || { echo "this checkout is not on best-first"; exit 1; }
mkdir -p "$ROOT" logs/case_study/{out,err} logs/case_study_frac/{out,err} logs/sensitivity/{out,err} \
         logs/case_study_scaling_method/{out,err} logs/eff_welfare/{out,err}
EXPORT="ALL"; [ -n "$PYPATH" ] && EXPORT="ALL,PYTHONPATH=$PYPATH"
SUBMITTED=()

# sub NAME NICE ARRAY EXTRA_EXPORT SBATCH_OPTS SCRIPT [ARGS...]
sub() {
  local name=$1 nice=$2 array=$3 extra=$4 opts=$5 script=$6; shift 6
  [ "$SMOKE" = 1 ] && array=0
  local cmd=(sbatch --parsable --array="$array" --job-name="bf_$name" --export="$EXPORT$extra" --nice=$nice)
  [ -n "$opts" ] && cmd+=($opts)
  cmd+=("$script" "$@")
  if [ "$DRY_RUN" = 1 ]; then echo "${cmd[*]}"; else
    local job; job=$("${cmd[@]}"); job=${job%%;*}
    echo "submitted bf_$name: $job (array $array, nice $nice)"; SUBMITTED+=("bf_$name=$job")
  fi
}

if [ "$WAVE" = 1 ]; then
  ROUTES_FROM=${ROUTES_FROM:?set ROUTES_FROM to the v5 scaling results (saved VRP solutions)}
  [ -f "$ROUTES_FROM/job_0/job_0.json.gz" ] || { echo "no saved routes in $ROUTES_FROM"; exit 1; }
  for M in mill_main mill_alt; do
    sub "cs_${M#mill_}" 0 0-123 "" "" experiments/case_study/run_case_study.sbatch \
        --instances "$I" --mill "$M" --results "$ROOT/case_study_v2_$M"
  done
  sub cs_v2 0 0-123 "" "" experiments/case_study/run_case_study.sbatch \
      --instances data/case_study_instances_v2 --results "$ROOT/case_study_v2"
  for A in covered collecting; do for R in match match_stability drop; do
    sub "cs_${R}_${A}" 0 0-123 "" "--time=03:00:00" experiments/case_study/run_case_study.sbatch \
        --instances "$I" --mill mill_main --restrict "$R" --active "$A" \
        --results "$ROOT/case_study_v2_mill_main_${R}_${A}"
  done; done
  for M in mill_main mill_alt; do
    sub "frac_${M#mill_}" 0 0-123 "" "" experiments/fractional_pctsp/run_fractional.sbatch \
        --instances "$I" --mill "$M" --results "$ROOT/case_study_v2_${M}_frac"
  done
  sub frac_v2 0 0-123 "" "" experiments/fractional_pctsp/run_fractional.sbatch \
      --instances data/case_study_instances_v2 --results "$ROOT/case_study_v2_frac"
  PAIRS=$ROOT/scaling_pairs.txt
  for j in $(seq 0 99); do for m in paper_bnb paper_bnb_random; do echo "$j $m"; done; done > "$PAIRS"
  sub css "$NICE" "0-$(( $(wc -l < "$PAIRS") - 1 ))" "" "" experiments/scaling/case_study_scaling_method.sbatch \
      "$PAIRS" "$ROUTES_FROM" "$ROOT/case_study_scaling_v5_methods"
elif [ "$WAVE" = 2 ]; then
  sub sens_v2 0 0-123 ",RESULTS_ROOT=$ROOT" "" experiments/case_study/run_sensitivity.sbatch
  for M in mill_main mill_alt; do
    sub "sens_${M#mill_}" 0 0-123 ",RESULTS_ROOT=$ROOT,MILL=$M" "" experiments/case_study/run_sensitivity.sbatch
    sub "eff_${M#mill_}" 0 0-123 "" "" experiments/case_study/eff_welfare.sbatch \
        --src "$ROOT/case_study_v2_$M" --instances "$I" --mill "$M" \
        --results "$ROOT/case_study_v2_${M}_eff_welfare" --check-opt
  done
else
  echo "WAVE must be 1 or 2"; exit 1
fi

if [ "$DRY_RUN" != 1 ]; then
  printf '%s\n' "${SUBMITTED[@]}" > "logs/submitted_bestfirst_wave${WAVE}_$(date +%Y%m%d_%H%M%S).txt"
  echo "job ids saved in logs/submitted_bestfirst_*; watch with: squeue -u \$USER -o '%.18i %.20j %.8T %.10M %R'"
fi
