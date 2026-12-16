#!/bin/bash
# Broken-relationships cap: robustness check for the response letter (December 2026).
# Protocol: InstancePipeline/PROTOCOL_Broken_Relationships.tex (v2).
#
# Grid: mill_main, the 124 v2 days, the kappa = 1 slice (--kappa1: kappa_dev = kappa_cost = 1,
# eps_bar = 1..9, the same seeds as the main run), tons weight, phi = 0, 0.1, ..., 0.9, plus phi = 1
# given explicitly (check B8: it must reproduce the best-first main run). One array of 124 tasks per phi;
# each task solves one day under its 9 scenarios and saves after each, so resubmitting resumes it.
# 11 x 124 = 1,364 tasks (under MaxSubmitPU 2000). Expected cost ~16 CPU-hours in total (the kappa = 1
# slice of the main run takes ~1.6 h per phi; the slowest day ~6 min per phi uncapped). Each routing MIP gets
# --vrp-time-limit 14400 s (4 h; the paper solves routing to a 1e-4 gap, and 2020-09-08 needed more than the
# default 1800 s), so --time is 8 h: far more than a day needs unless a routing MIP is unusually hard.
#
# Results: $ROOT/case_study_v2_mill_main_kappa1_phiPPP_<WEIGHT>, PPP = 100 phi zero-padded (phi000 .. phi100).
#
# WEIGHT=farmers counts broken relationships in farmers instead of tons (kept farmers >= ceil((1 - phi) |F|)).
# phi = 0 and phi = 1 are the same under both weights (every farmer kept / no cap), so the farmers default is
# phi = 0.1 .. 0.9 (9 x 124 = 1,116 tasks); the curves take phi = 0 and 1 from the tons folders.
#
# Submit from a checkout that has BOTH best-first node selection and the cap code (merged and committed,
# protocol step P2), with .venv and data in place and modules loaded:
#   DRY_RUN=1 bash experiments/submit_cap_2026-12.sh      # print the sbatch commands, submit nothing
#   SMOKE=1   bash experiments/submit_cap_2026-12.sh      # task 0 of every array (check the logs first)
#   bash experiments/submit_cap_2026-12.sh                # everything
# Knobs (environment variables):
#   WEIGHT=tons            what the cap counts: tons (default) or farmers
#   PHIS="0 0.1 ... 1"     the caps to submit (default: all eleven for tons, 0.1 .. 0.9 for farmers)
#   ROOT=results/cap       where the result folders go
#   TIME=08:00:00          per-task time limit
#   VRP_LIMIT=14400        time limit of each routing MIP (s)
#   PYPATH=$PWD/src        exported as PYTHONPATH to every job (set PYPATH= to not export it)
set -euo pipefail

WEIGHT=${WEIGHT:-tons}
case "$WEIGHT" in
  tons)    PHIS=${PHIS:-0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1} ;;
  farmers) PHIS=${PHIS:-0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9} ;;
  *) echo "WEIGHT must be tons or farmers"; exit 1 ;;
esac
ROOT=${ROOT:-results/cap}
TIME=${TIME:-08:00:00}
VRP_LIMIT=${VRP_LIMIT:-14400}
DRY_RUN=${DRY_RUN:-0}
SMOKE=${SMOKE:-0}
PYPATH=${PYPATH-$PWD/src}
I=data/case_study_instances_v2_mills

[ -f experiments/case_study/run_case_study.py ] || { echo "run from the repo root"; exit 1; }
[ -d "$I" ] || { echo "missing $I (rsync it first)"; exit 1; }
grep -q 'node_selection: str = "best_bound"' src/stable_platform_matchings/optimization/options.py \
  || { echo "this checkout does not have best-first node selection (merge best-first first)"; exit 1; }
grep -q 'max_broken_share' src/stable_platform_matchings/optimization/options.py \
  || { echo "this checkout does not have the cap code"; exit 1; }
grep -q '"vrp_gaps"' experiments/case_study/run_case_study.py \
  || { echo "this checkout does not log vrp_gaps (commit the logging first)"; exit 1; }
grep -q -- '--vrp-time-limit' experiments/case_study/run_case_study.py \
  || { echo "this checkout has no --vrp-time-limit (pull first)"; exit 1; }
[ -z "$(git status --porcelain -- src experiments/case_study)" ] \
  || { echo "uncommitted changes in src/ or experiments/case_study/: commit first (results record the commit)"; exit 1; }

mkdir -p "$ROOT" logs/case_study/{out,err}
EXPORT="ALL"; [ -n "$PYPATH" ] && EXPORT="$EXPORT,PYTHONPATH=$PYPATH"
SUBMITTED=()

for PHI in $PHIS; do
  P=$(printf '%03d' "$(python3 -c "print(round(100 * float('$PHI')))")")
  array="0-123"; [ "$SMOKE" = 1 ] && array=0
  J="cap_$P"; [ "$WEIGHT" = farmers ] && J="capf_$P"
  cmd=(sbatch --parsable --array="$array" --job-name="$J" --export="$EXPORT" --time="$TIME"
       experiments/case_study/run_case_study.sbatch
       --instances "$I" --mill mill_main --kappa1
       --max-broken-share "$PHI" --broken-weight "$WEIGHT" --vrp-time-limit "$VRP_LIMIT"
       --results "$ROOT/case_study_v2_mill_main_kappa1_phi${P}_${WEIGHT}")
  if [ "$DRY_RUN" = 1 ]; then
    echo "${cmd[*]}"
  else
    job=$("${cmd[@]}"); job=${job%%;*}
    echo "submitted $J: $job (array $array)"
    SUBMITTED+=("$J=$job")
  fi
done

if [ "$DRY_RUN" != 1 ]; then
  printf '%s\n' "${SUBMITTED[@]}" > "logs/submitted_cap_$(date +%Y%m%d_%H%M%S).txt"
  echo "job ids saved in logs/submitted_cap_*.txt; watch with: squeue -u \$USER -o '%.18i %.20j %.8T %.10M %R'"
fi
