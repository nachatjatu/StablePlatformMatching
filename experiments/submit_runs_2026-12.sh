#!/bin/bash
# Submit the December 2026 runs (RUNS_2026-12.md), shortest expected processing time first.
#
# Concurrency: Sherlock's QOS `normal` caps each user at 512 CPUs (checked 2026-12-12). Every task asks for
# 4 CPUs, so at most 128 tasks run at once across ALL your jobs, runs 1-2 included. Slurm enforces this
# itself, so the arrays carry no throttle and no dependencies. Whenever a slot frees, the scheduler starts
# the highest-priority pending task. Gurobi is not a limit (token server: 4096 uses).
#
# Order: arrays are submitted shortest first, and each later group gets a larger --nice (lower priority),
# so freed slots go to the shortest pending work. Expected per-task times come from earlier results:
#   group 0  runs 5-7  restricted, covered then collecting   6 x 124   ~5-10 min   (--time 3 h)
#   group 1  run 4     premium robustness, main then alt     2 x 124   ~12 min     (3 h)
#   group 2  run 3     fractional, main then alt             2 x 124   ~20 min, max ~110 min (6 h)
#   group 3  run 8     scaling                               1 x 100   hours, up to ~147 h (VRP 1 h + npm + 3 x 48 h; --time 7 days)
# Within an array, Slurm starts low indices first: scaling indices run T015 -> T150, which is also
# shortest first. Pending tasks from runs 1-2 are older and have nice 0, so they keep their place ahead.
# Ordering is approximate: backfill can start a lower-priority task early when that doesn't delay the
# others. Check the order with `sprio -u $USER`.
#
# Usage (from the repo root of the clone you submit from, modules loaded, venv active):
#   DRY_RUN=1 bash experiments/submit_runs_2026-12.sh          # print the sbatch commands, submit nothing
#   SMOKE=1   bash experiments/submit_runs_2026-12.sh          # task 0 of every array (check logs)
#   bash experiments/submit_runs_2026-12.sh                    # everything
# Knobs (environment variables):
#   ORDER=spt                             spt: shortest group first (minimises mean completion time; case-study
#                                         results arrive within hours). lpt: scaling first (minimises when the
#                                         LAST task ends, since the multi-day scaling tasks set the makespan)
#   NICE_STEP=50                          nice added per priority step (0, 50, 100, 150)
#   AFTER=<jobid[:jobid]>                 hold every array until these jobs end (afterany); normally unneeded
#   ONLY="restrict sens frac scaling"     submit only some groups (default: all four)
#   PYPATH=$PWD/src                       exported as PYTHONPATH to every job (the clone's own code;
#                                         set PYPATH= to not export it)
# Limits: MaxSubmitPU 2000 and array tasks count one by one. This queues 1,340 tasks, plus whatever is still
# queued from runs 1-2.
set -euo pipefail

NICE_STEP=${NICE_STEP:-50}
ORDER=${ORDER:-spt}
[[ $ORDER == spt || $ORDER == lpt ]] || { echo "ORDER must be spt or lpt"; exit 1; }
AFTER=${AFTER:-}
ONLY=${ONLY:-restrict sens frac scaling}
DRY_RUN=${DRY_RUN:-0}
SMOKE=${SMOKE:-0}
PYPATH=${PYPATH-$PWD/src}
I=data/case_study_instances_v2_mills

[ -f experiments/case_study/run_case_study.py ] || { echo "run from the repo root"; exit 1; }
for d in "$I" data/case_study_v2_coverage.json data/scaling_instances_v2 \
         data/case_study_instances_v2_{rate,hinge,nolandcover,q080,q090,q110}_mills; do
  [ -e "$d" ] || { echo "missing $d (rsync it first)"; exit 1; }
done
mkdir -p logs/case_study/{out,err} logs/case_study_frac/{out,err} logs/sensitivity/{out,err} \
         logs/case_study_scaling/{out,err}

EXPORT="ALL"; [ -n "$PYPATH" ] && EXPORT="ALL,PYTHONPATH=$PYPATH"
want() { [[ " $ONLY " == *" $1 "* ]]; }
SUBMITTED=()

# sub NAME GROUP EXTRA_EXPORT SBATCH_OPTS SCRIPT [SCRIPT ARGS...]; SBATCH_OPTS is one string ("" for none)
sub() {
  local name=$1 group=$2 extra=$3 opts=$4 script=$5; shift 5
  local array="0-123" dep=$AFTER nice=$((group * NICE_STEP))
  [ "$ORDER" = lpt ] && nice=$(((3 - group) * NICE_STEP))
  [ "$script" = experiments/scaling/case_study_scaling.sbatch ] && array="0-99"
  [ "$SMOKE" = 1 ] && { array=0; dep=""; }
  local cmd=(sbatch --parsable --array="$array" --job-name="$name" --export="$EXPORT$extra"
             --nice=$nice)
  [ -n "$dep" ] && cmd+=(--dependency="afterany:$dep")
  [ -n "$opts" ] && cmd+=($opts)
  cmd+=("$script" "$@")
  if [ "$DRY_RUN" = 1 ]; then
    echo "${cmd[*]}"
  else
    local job; job=$("${cmd[@]}"); job=${job%%;*}
    echo "submitted $name: $job (array $array, nice $nice${dep:+, after $dep})"
    SUBMITTED+=("$name=$job")
  fi
}

if want restrict; then  # group 0, runs 5-7
  for A in covered collecting; do
    for R in match match_stability drop; do
      sub "cs_${R}_${A}" 0 "" "--time=03:00:00" experiments/case_study/run_case_study.sbatch \
          --instances "$I" --mill mill_main --restrict "$R" --active "$A" \
          --results "results/case_study_v2_mill_main_${R}_${A}"
    done
  done
fi
if want sens; then      # group 1, run 4
  for M in mill_main mill_alt; do
    sub "sens_${M#mill_}" 1 ",MILL=$M" "" experiments/case_study/run_sensitivity.sbatch
  done
fi
if want frac; then      # group 2, run 3
  for M in mill_main mill_alt; do
    sub "frac_${M#mill_}" 2 "" "" experiments/fractional_pctsp/run_fractional.sbatch \
        --instances "$I" --mill "$M" --results "results/case_study_v2_${M}_frac"
  done
fi
if want scaling; then   # group 3, run 8
  sub css_main 3 "" "" experiments/scaling/case_study_scaling.sbatch
fi

if [ "$DRY_RUN" != 1 ]; then
  printf '%s\n' "${SUBMITTED[@]}" > "logs/submitted_$(date +%Y%m%d_%H%M%S).txt"
  echo "job ids saved in logs/submitted_*.txt; watch with: squeue -u \$USER -o '%.18i %.20j %.8T %.10M %Q %R'"
fi
