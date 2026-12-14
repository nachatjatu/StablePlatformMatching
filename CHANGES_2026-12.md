# Code changes, 11–12 December 2026

What changed in the code and data for the mill robustness runs, the scaling experiment, the covered-truck restrictions and the VRP logging. Unless noted, default behaviour is unchanged: a run with the old command line solves the same problem as before.

## 1. Library (`src/stable_platform_matchings`)

### VRP solutions are saved with their diagnostics
- `optimization/solvers/lp_solvers.py`: every entry of `GurobiVRPSolver.solve_log` now also has `routes`: one record per truck, with the farmer ids, tons and cost. When the VRP hits its time limit, these are the incumbent routes that every routing cost comes from.
- This field is only added; existing keys (`status`, `proven_optimal`, `objective`, `best_bound`, `achieved_mip_gap`, ...) are unchanged.

### Efficient-matching time recorded at the B&B root
- `reporting/containers.py`: `InstanceSummary` has two new fields, `efficient_wall_time` and `efficient_cpu_time`. Each is the search time from the start until the efficient matching's payments are optimised.
- `optimization/solvers/search_strategies.py`: `record_efficient_time` sets them. `efficient` calls it, and so does the root of `paper_bnb`, `paper_bnb_random` and `paper_bnb_random_v2`.
  - The B&B root starts with exactly the `efficient` solve: set up the root, then solve the forced lower bound on its minimum-cost matching.
  - So one B&B run gives the efficient heuristic's profit (`forced_lower_bound`), its matching (`efficient_set`, `efficient_cost`) and its time.
  - Checked on a T = 15 scaling instance: the profit, matched set and cost equal those of a standalone `efficient` run. Times were 1.0–1.1 s from the root against 1.3 s standalone.
- `optimization/search_state.py`, `optimizer.py`: the search state keeps the CPU clock at the start of the search (`search_start_cpu`).

### Root restrictions for every case-study method
- `Optimizer.solve(..., forced_match=, forced_unmatch=)` used to accept restrictions only for the B&B strategies. It now also accepts them for `efficient`, `npm_uncapped` and `npm_capped`.
- NPM:
  - starts from the forced-in intermediaries;
  - never adds a forced-out one to its priority order;
  - solves every candidate with the forced-out set unmatched.
- Forced-out intermediaries stay in the market, so their deviations still constrain the payments.
- `is_root(optimizer, branch)`: a node is the root when its restrictions equal those passed to `solve`. Before, it was a node with no restrictions at all. This only differs for a restricted solve, where the efficient-matching fields were previously left empty.

## 2. Case study (`experiments/case_study`)

### Mill robustness (the multi-mill instance set)
- `make_mill_sets.py` (new) copies the 124 v2 days to `data/case_study_instances_v2_mills`.
  - Every file carries 12 candidate mills: `mill_7` (the v2 mill, first and unchanged), `mill_main`, `mill_alt` and `mill_c01`–`mill_c09`.
  - Each file also has `provenance.travel_cost_to_mills`: the one-way road travel cost from each intermediary to each mill.
  - Every other byte is unchanged, so index j keeps its seed. The new MANIFEST.json is checked by the runners.
  - Only mill ids and coordinates appear in the repository. The key to the real mills stays in the local pipeline (`mill_popularity.ipynb`).
- `case_costs.mill_travel_costs` reads the table for the loaded mill. It raises an error if that mill has none (no fallback to another mill). Single-mill files still use `travel_cost_to_mill`.
- `run_case_study.py --mill MILL_ID`:
  - picks the mill and records it in `constants.mill`;
  - refuses to resume a results folder solved with another mill;
  - defaults to the file's first mill (`mill_7`), which reproduces the v2 inputs.
- `run_fractional.py --mill` works the same way. `check_fractional.py` (F2) checks that the fractional and main runs used the same mill.

### Sensitivity (platform premium) at other mills
- The sensitivity check is the κ_dev = κ_cost = 1 slice, ε̄ = 1–9 (`--kappa1`), on the six pipeline variants: rate, hinge, nolandcover, q080, q090, q110. The premium needed is −mean Π\* at ε̄ = 9 (`sensitivity.py`).
- The variant sets had only `mill_7`. `data/case_study_instances_v2_<variant>_mills` are their multi-mill copies, built by `make_mill_sets.py --src data/case_study_instances_v2_<variant>`. They have the same 12 mills, coordinates and travel costs as `case_study_instances_v2_mills` (checked).
  - Fingerprints: rate `0eb58961a266e74a`, hinge `60d244d1d6e808aa`, nolandcover `caaaf9cdf8e7a4a0`, q080 `5f78e0b2faf61536`, q090 `4b9084a3d634bbc7`, q110 `90b76ede2e62bae8`.
- `run_sensitivity.sbatch` takes `MILL` from the environment (`--export=ALL,MILL=mill_main`). It then uses the `_mills` copies and writes `results/sens_v2_<variant>_<MILL>`. Without `MILL`, it behaves as before.
- The "chosen" row of `sensitivity.py` comes from that mill's main run (for example `results/case_study_v2_mill_main`).

### Covered-truck restrictions (`--restrict`)
- `build_coverage.py` (new) writes `data/case_study_v2_coverage.json`: each v2 day's covered trucks under their anonymised ids.
  - Covered = complete GPS that day, and the study-area step (S5) did not leave the truck-day out. These are the trucks the build counts for eligibility.
  - Source: the local pipeline outputs (`coverage.csv`, `report.json`), with names mapped to ids by the pipeline's verified mapping (`anon_mapping.py`).
  - Checks: every truck with farmers is covered, and the eligible-day counts at m = 8, 9, 10 match the build's.
  - Total: 1,194 covered truck-days, mean 9.63 per day.
- `run_case_study.py --restrict {none, match, match_stability, drop}`. Only v2 daily sets are supported. The default is `none`.

| mode | who may be matched | stability against | spreads (n̄ in ε_t, σ̄ in σ_t(κ_cost)) over |
|---|---|---|---|
| `none` | all 14 | all 14 | all 14 |
| `match` | covered | all 14 (uncovered trucks still poach, with ε_t) | all 14 |
| `match_stability` | covered | covered | all 14 |
| `drop` | covered | covered (covered trucks are the whole market) | covered |

- How the modes are implemented:
  - `match` passes the uncovered trucks as `forced_unmatch` to `paper_bnb`, `npm_uncapped` and `npm_capped`.
  - `match_stability` and `drop` give the solver only the covered trucks (`load_instance(..., keep_intermediaries=)`). An uncovered truck has no farmers, cannot be matched and has no deviation constraint, so it has no other role in the model.
- The one side effect of `match_stability` and `drop` is the VRP fleet cap (at most one truck per intermediary). `instance.fleet_bound_binding` records whether the cheapest fleet reached the cap.
- Each result file also records `constants.restrict`, `constants.coverage` and `instance.covered`. Per intermediary it records `matchable` and `stability`. A results folder solved under another mode is not resumed.
- Checks (3 days × 144 scenarios, `mill_main`):
  - `match_stability` ≥ `match` in every scenario, strictly in 70 of 432, by up to 519k IDR.
  - `drop` = `match_stability` in all 27 scenarios at κ = 1. They differ in 386 of the 405 at κ ≠ 1.
  - In `match`, every optimal matching uses only covered trucks.
  - The fleet cap never bound.

### Active set (`--active {covered, collecting}`)
- Sets which trucks `--restrict` treats as active that day:
  - `covered` (default): complete GPS that day, not left out by S5; read from the coverage file;
  - `collecting`: trucks with farmers in the instance. This is a subset of covered and needs no file.
- Under `drop`, the default spread base follows the active set (base = market).
- Recorded in `constants.active` and `instance.active`. A results folder solved with the other set is not resumed.
- Checked on 2020-09-13 (κ = 1, ε̄ = 1–9; 9 covered and 8 collecting trucks):
  - covered `match` reproduces the earlier run exactly;
  - collecting `match` gives the same profits as covered `match` on this day;
  - collecting `match_stability` = `drop` at κ = 1, as expected;
  - every optimal matching uses only collecting trucks.
- *Covered or collecting?* Covered depends only on GPS availability. Collecting conditions on an outcome: a truck may have collected nothing because none of its farmers were ready, and the platform could have used it. On the other hand, collecting captures availability: parked trucks may have been off.
  - The parked days are concentrated in two part-time trucks, come in multi-day streaks, and pile up on Thursdays and Fridays.
  - About a quarter of the non-collecting covered days show the truck working.

### Spread base (`--spread-base {all, covered, collecting}`)
- Sets which trucks the mean-preserving spreads average over: n̄ and the ε̄ mean in ε_t, and σ̄ in σ_t(κ_cost).
  - a, n̄ and σ̄ are fitted on that set, and the same formulas apply to every truck in the market.
  - With `collecting`, for example, a parked truck gets ε_t = max(0, a − (κ_dev − 1)·n̄).
  - The base trucks average exactly ε̄.
- The default is `all`, which is unchanged from before. `--restrict drop` defaults to `covered`; it can also take `collecting`, but not `all`.
- Any base can be combined with any `--restrict`. It is recorded in `constants.spread_base`, and a results folder solved with another base is not resumed.
- At κ_dev = κ_cost = 1 the base does not matter: identical profits on a test day.
- At κ ≠ 1 it can matter a lot. On 2020-09-13 at κ_dev = κ_cost = 0.5, ε̄ = 1, Π\* is 3.55M (all), 2.78M (covered) and 2.51M (collecting) IDR. At κ_dev = 1 the base only enters through σ̄, and the differences are under 1%.
- **Convention (decided 12 Dec 2026): the spread base is the market**, i.e. the trucks whose deviation constraints are in the problem.
  - *Why.* The spreads are a comparative-statics device (protocol §5: a is fitted per instance so that the instance's ε_t average ε̄). Changing κ should change only dispersion and hold the level fixed. That holds only when the base equals the market M.
    - *Base smaller than M* (e.g. covered while uncovered trucks still poach): the trucks outside the base have n_t = 0 < n̄. Their ε_t = max(0, a − (κ_dev − 1)·n̄) falls as κ_dev rises, so raising κ_dev also lowers the market's total poaching threat, and level and dispersion are confounded.
    - *Base larger than M:* trucks outside the market shift a, n̄ and σ̄ without being in the problem.
  - *The measurement problem.* An uncovered truck's n_t = 0 is missing data. That error belongs to the market definition (the main run assumes uncovered trucks were present and empty, already at κ = 1). Re-basing the spread while keeping those trucks in the market would keep that error and add the confound. The fix is to change the market, which is what the covered-truck runs do.
  - *The structural alternative,* reading n̄ as a population parameter estimated on covered trucks, would also need the uncovered trucks' true n_t, which we don't have. Its implementable version is `drop`.
  - *Assignments:*

  | run | market | base |
  |---|---|---|
  | main (any mill), fractional, sensitivity | all 14 | `all` |
  | `match` | all 14 | `all` |
  | `drop` | covered | `covered` |
  | `match_stability` | covered | `all`: deliberately **not** mean-preserving for its market. It is the fixed-parameters decomposition step. |
  | `collecting` | (no run) | coherent only for a collecting-only market; it would also treat parked trucks' true zeros as missing |

  - *The decomposition* `match` → `match_stability` → `drop`:
  - step 1 holds every truck's ε_t and σ_t fixed and removes only the uncovered trucks' stability constraints;
  - step 2 re-averages the spreads over the smaller market, which is zero at κ = 1.
- These are the code's defaults, so `--spread-base` needs no explicit value in any planned run.
- For the paper: "the spreads are mean-preserving over the intermediaries in the market".
- `sensitivity.py`, `run_fractional.py` and `resolve.py` always use `all`; they are κ = 1 runs, or compared against `all` runs.

### VRP logging
- `run_case_study.py`: no code change needed. The instance block already saves the full VRP log, so the routes come along.
- `check_runs.py` (C6): for each VRP not proven optimal, it now reports the gap and whether the routes were saved (older runs: "routes not saved").

## 3. Fractional runs (`experiments/fractional_pctsp/run_fractional.py`)
- `--mill` (see §2).
- The instance block now saves this run's own VRP log (`vrp_solves`, with routes). Before, it kept only a proven-optimal flag per scenario. Under a time limit, the fractional run's VRP incumbent can differ from the main run's. The schema version is unchanged, so existing results folders still resume.

## 4. Scaling experiment (`experiments/scaling`)

### Rename
`exp_18` is now `case_study_scaling`: `case_study_scaling.py` and `.sbatch`, with results in `results/case_study_scaling[_<mill>]` and logs in `logs/case_study_scaling`.

### Instances built once as files
- `make_scaling_instances.py` (new) writes `data/scaling_instances_v2`: 100 case-study-format instance files, T = 15, 30, …, 150 with 10 replicates each, plus a MANIFEST.json.
  - The current fingerprint is `e992218fa5f379c2`.
  - Every file lists all 12 case-study mills with their travel costs. These were checked against the mills set for all 12 mills × 14 trucks.
  - Seeds per job are `SeedSequence([20261129, j])`, as in exp_18.
  - Provenance records the calibration checksums, the rules, the seeds, each intermediary's type and the travel costs.
- `case_study_scaling.py` solves instance j:
  - with the case-study loader (`run_case_study.load_instance`) and costs (`case_costs.fixed_costs`), at κ = 1 and ε̄ = 3;
  - with `--mill` defaulting to `mill_main`;
  - with the optimizer seed stored in the file.

### Generator (`generation/instance_generator.py`) and its calibration
- **Farmers on the road network.** `support="road_nodes"`: candidate farmer locations are the road-graph nodes, each weighted by half the length of its incident edges. The old 250 m grid is still `support="grid"`.
- **No farmers at a base.** `base_exclusion_m=200`: no farmer within 200 m of any of the day's bases. This is the case study's rule S3(b) (`DEPOT_RADIUS_M`, any truck's base).
- **Refit.** `fit_alpha_sigma.py --support --base-exclusion-m` refits α and the clustering σ's on that support. Observed farmers are snapped to the nearest allowed node. The result is in `data/generator_v2_roads/`: α = 0.069, down from 0.272 on the grid.
- **Inactivity.** New option `coverage_csv_path`. The daily inactivity rate is drawn from the idle share among covered trucks.
  - `build_calibration_v2.py` writes `data/generator_v2/coverage_by_day.csv`: each day's covered trucks, collecting trucks, and idle share = 1 − collecting / covered.
  - Pooled over the 124 days: 1 − 978 / 1,194 = **18.1%**.
  - The old rule, the share of the 14 trucks with no farmers (43.7%), counted days without GPS as idle.
  - The derivation is also in `SOURCE.json`, the builder's comments and each instance's provenance (`rules.inactivity`).
- **Validation.** `notebooks/scaling_generator_validation.ipynb` (new) compares marginals, per-truck values, the map, road snapping, costs and size by T, and asserts 10 checks on the files. Observed per-intermediary quantities divide by the day's covered trucks.
  - Measured that way, the case study's fruit is 41% of capacity. The scaling instances give 37–42% at every T.
  - Figures are in `figures/case_study_scaling/validation/`.
- **Superseded sets**, kept for comparison: `data/scaling_instances_v2_grid` (grid support) and `data/scaling_instances_v2_inactive44` (road nodes, 43.7% inactivity).

### Methods and runtime
- The experiment runs four methods: `npm_capped`, `paper_bnb` (guided branching), `paper_bnb_random` (random branching) and `lagrangian_bnp`.
- The efficient heuristic is read from the two B&B roots (§1). `npm_uncapped`, `paper_bnb_random_v2` and the separate `efficient` run were dropped.
- `SCHEMA_VERSION = 4`.
- The VRP log with routes is saved under `timing.vrp_solves`.
- Per-method limit 8 h (was 6 h); sbatch `--time` is now 34 h (VRP 1 h + 4 × 8 h, plus 1 h margin), down from 46 h.
- Smoke test on job 0 (T = 15): all four methods reach the same profit, and the three exact ones prove it optimal.

## 5. Removed
- `experiments/case_study/bench_case_study.py` and `.sbatch` (the B&B benchmark on the 124 case-study days). `case_study_scaling` runs the same B&B variants on larger instances.

## 6. Data to copy to the cluster
- `data/case_study_instances_v2_mills/` (if not already there)
- `data/case_study_v2_coverage.json` (new)
- `data/case_study_instances_v2_{rate,hinge,nolandcover,q080,q090,q110}_mills/` (new)
- `data/scaling_instances_v2/` (fingerprint `e992218fa5f379c2`)

## 7. Tests
- Smoke tests: the case-study, fractional and scaling runners on one instance each, and `check_runs` on the existing `results/case_study_v2`.
- Full test suite (`pytest tests`): 35 passed (12 Dec 2026, 30 min), with all the library changes above in place.

## 8. One-method scaling jobs and the search time limit (15 December 2026)

Why: in scaling v5, `paper_bnb` ran about 22 h on an 8 h limit on the largest instances, and the four methods share one 36 h Slurm task, so methods 3–4 of tasks 78–96 could not finish. Default behaviour is otherwise unchanged; a solve that ends before its time limit gives exactly the same result as before (checked below).

### Time limit enforced inside a node (`optimization/optimizer.py`)
- Before, the search clock was read only between LP solves and separation rounds, so one long LP solve or one separation round (the route oracle for every intermediary and historical set) could run far past `SolverOptions.time_limit_seconds`.
- `_optimize_lp`: inside an interruptible search with a finite limit, Gurobi's `TimeLimit` is set to the time left. A solve that reaches it raises `SearchTimeLimit`, and its non-optimal solution is not used. The model's previous `TimeLimit` is restored afterwards. Outside an interruptible search, nothing changes.
- `_separate_stability_cuts`: checks the clock before every route-oracle call. The overrun is now at most one oracle call.
- An abandoned node is discarded as before; the incumbent and bound stay valid.

### Saved VRP solution (`optimization/options.py`, `optimizer.py`)
- `OptimizerParams.precomputed_routing` (capacity mode only): a `GurobiVRPSolver.solve_log` record with `routes`, `objective` and `best_bound`. It is used instead of solving the VRP.
- The routes are rebuilt from their farmer ids (tree order, as the VRP solver does). The optimizer raises an error if they do not cover every farmer exactly once, or do not reproduce the saved route costs and objective.
- The record is appended to the VRP log, flagged `precomputed`.

### One method per job (`experiments/scaling`)
- `case_study_scaling.py --method M --routes-from DIR`: runs only M, reusing the VRP solution saved in `DIR/job_<id>/job_<id>.json.gz`. The result goes to `job_<id>/job_<id>_<M>.json.gz`, with `timing.routes_from`. The routing times are copied from the source file.
- The source file's instance SHA-256, mill, VRP mode, tree terminals, ε̄ and fixed-cost factor must match.
- `case_study_scaling_method.sbatch PAIRS ROUTES_FROM RESULTS`: one "JOB_ID METHOD" line of PAIRS per array task, `--time=10:00:00`. The Slurm limit is only a backstop.
- `missing_pairs.py ROUTES_FROM METHODS_DIR [--overrun S]` lists the pairs not yet saved. With `--overrun`, it also lists runs that overran their limit by more than S seconds.

### Checks
- `tests/test_scaling_split.py` (slow, 4 tests):
  - Saved routes give the same routing state and identical results for all four methods.
  - Tampered costs or a missing farmer are rejected.
  - With the route oracle slowed to 0.2 s, a 1 s limit stops `paper_bnb` within one oracle call. Without the new check, it ran 2.8 s.
  - An LP started with no time left raises `SearchTimeLimit` and restores `TimeLimit`.
- Local equivalence on scaling tasks, compared field by field except timings (payments, bound trajectories, oracle calls, matched sets):
  - code before this change against this code;
  - the four-method job against one-method jobs from its saved routes.
