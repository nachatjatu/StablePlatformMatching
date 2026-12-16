#!/bin/bash
# Scaling runtimes on one processor type (December 2026).
#
# The scaling runs (results/case_study_scaling_v5*, results/bestfirst/case_study_scaling_v5_methods) ran on
# whatever nodes Slurm gave each task: five processor types, so per-day runtime ratios between methods
# mixed algorithm speed with up to ~2x hardware speed. This reruns the timed methods with every task
# pinned to one processor type (Slurm --constraint), reusing each day's saved VRP solution
# (--routes-from), so only the timed search is repeated. Results record the processor (cpu_model).
#
# Scope (250 tasks): all four methods (npm_capped, paper_bnb, paper_bnb_random, lagrangian_bnp) on the
# days with |T| <= 75 (jobs 0-49), where the exact methods finish or come close and the runtime
# ratios and the 8 h reach are decided; npm_capped alone on |T| >= 90 (jobs 50-99), where the heuristic's
# reach (|T| = 120 / 135) is decided. The three exact methods hit the 8 h limit on every |T| >= 90 day in
# every earlier run (150 of 150), so pinning cannot change those results; they are not rerun.
# The minimum-cost heuristic is timed inside every run (efficient_wall_time).
# Cost from the earlier runs: ~860 task-hours at 4 CPUs (~3,400 CPU-hours).
#
# Pairs are listed longest first (exact methods on the largest days), so the throttle packs well.
# The tasks run at --nice NICE (default 100): freed slots go to shorter jobs (e.g. the cap sweep) first.
#
# Submit from a clean checkout with .venv and data/ in place and modules loaded:
#   ROUTES_FROM=$SCRATCH/<clone with the v5 runs>/results/case_study_scaling_v5 DRY_RUN=1 bash experiments/submit_pinned_scaling_2026-12.sh
#   ROUTES_FROM=... SMOKE=1 bash experiments/submit_pinned_scaling_2026-12.sh   # 2 short tasks
#   ROUTES_FROM=... bash experiments/submit_pinned_scaling_2026-12.sh
# Knobs (environment variables):
#   CONSTRAINT=CPU_SKU:7502   Slurm feature every task requires (one processor type)
#   EXACT_JOBS=49             jobs 0..EXACT_JOBS get all four methods, the rest npm_capped only
#   THROTTLE=64               most tasks running at once (x 4 CPUs)
#   NICE=100                  Slurm nice value
#   ROOT=results/pinned       results go to $ROOT/case_study_scaling_v5_methods
#   PYPATH=$PWD/src           exported as PYTHONPATH (set PYPATH= to not export it)
set -euo pipefail

ROUTES_FROM=${ROUTES_FROM:?set ROUTES_FROM to the v5 scaling results (saved VRP solutions)}
CONSTRAINT=${CONSTRAINT:-CPU_SKU:7502}
EXACT_JOBS=${EXACT_JOBS:-49}
THROTTLE=${THROTTLE:-64}
NICE=${NICE:-100}
ROOT=${ROOT:-results/pinned}
DRY_RUN=${DRY_RUN:-0}
SMOKE=${SMOKE:-0}
PYPATH=${PYPATH-$PWD/src}
RESULTS=$ROOT/case_study_scaling_v5_methods

[ -f experiments/scaling/case_study_scaling.py ] || { echo "run from the repo root"; exit 1; }
[ -f "$ROUTES_FROM/job_0/job_0.json.gz" ] || { echo "no saved routes in $ROUTES_FROM"; exit 1; }
[ -d data/scaling_instances_v2 ] || { echo "missing data/scaling_instances_v2"; exit 1; }
grep -q 'node_selection: str = "best_bound"' src/stable_platform_matchings/optimization/options.py \
  || { echo "this checkout does not have best-first node selection"; exit 1; }
[ -z "$(git status --porcelain -- src experiments/scaling)" ] \
  || { echo "uncommitted changes in src/ or experiments/scaling/: commit first (results record the commit)"; exit 1; }
if command -v sinfo >/dev/null; then
  n=$(sinfo -h -N -o "%N %f" | sort -u | grep -c "${CONSTRAINT}\(,\|$\)" || true)
  [ "$n" -gt 0 ] || { echo "no node has feature $CONSTRAINT (see: sinfo -h -N -o '%N %f')"; exit 1; }
  echo "nodes with $CONSTRAINT: $n"
fi

mkdir -p "$RESULTS" logs/case_study_scaling_method/{out,err}
PAIRS=$ROOT/scaling_pairs_pinned.txt
[ "$SMOKE" = 1 ] && PAIRS=$ROOT/scaling_pairs_pinned_smoke.txt
{
  if [ "$SMOKE" = 1 ]; then
    printf '0 npm_capped\n0 paper_bnb\n'
  else
    for j in $(seq "$EXACT_JOBS" -1 0); do
      for m in lagrangian_bnp paper_bnb paper_bnb_random npm_capped; do echo "$j $m"; done
    done | sort -k1,1nr -s
    for j in $(seq 99 -1 $((EXACT_JOBS + 1))); do echo "$j npm_capped"; done
  fi
} > "$PAIRS"
N=$(wc -l < "$PAIRS")
echo "$N pairs in $PAIRS"

EXPORT="ALL"; [ -n "$PYPATH" ] && EXPORT="$EXPORT,PYTHONPATH=$PYPATH"
cmd=(sbatch --parsable --array="0-$((N - 1))%$THROTTLE" --job-name=pin_scal --constraint="$CONSTRAINT"
     --nice="$NICE" --export="$EXPORT" experiments/scaling/case_study_scaling_method.sbatch
     "$PAIRS" "$ROUTES_FROM" "$RESULTS")
if [ "$DRY_RUN" = 1 ]; then
  echo "${cmd[*]}"
else
  job=$("${cmd[@]}"); job=${job%%;*}
  echo "submitted pin_scal: $job ($N tasks, at most $THROTTLE at once, $CONSTRAINT)"
  echo "pin_scal=$job" > "logs/submitted_pinned_scaling_$(date +%Y%m%d_%H%M%S).txt"
fi
