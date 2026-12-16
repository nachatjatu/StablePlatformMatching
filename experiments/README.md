# Experiments

Three solves. Run everything from the repo root (on a Slurm cluster, `sbatch …`). `data/` and `results/`
are not tracked by git: the instances hold exact farm locations and the repository is public, so
instance sets are copied to the cluster with rsync and checked against their `MANIFEST.json`.

| Folder | Solve | Results dir |
|---|---|---|
| `case_study/` | **Main solve.** v2 daily instances (124 observed days x 144 scenarios, of which the paper uses the 81 with κ_dev, κ_cost ∈ {0.5, 1, 2} (`experiments/paper/data.py` `KAPPAS`); `--mill mill_main` is the main run), whole farmers: exact B&B plus the two NPM heuristics per scenario. `run_case_study.py` (+ `.sbatch`); checks `check_runs.py RESULTS_DIR`; tables `build_tables.py --results RESULTS_DIR`. `case_costs.py` holds sigma_t, the travel costs and the master seed (also used by InstancePipeline's solver export). `--restrict {match, match_stability, drop}` (v2 days) restricts the match to the day's covered trucks: stability against all 14 / against covered trucks only / covered trucks are the whole market (spreads over them too); covered trucks from `build_coverage.py` (`data/case_study_v2_coverage.json`). | `bestfirst/case_study_v2_mill_main` (+ the other mills and restricted runs) |
| `fractional_pctsp/` | **Fractional solve.** The same (day, scenario) grid with fractional deviations, pro-rata payment and ambiguity charge: the lower bound Pi*_F. `run_fractional.py` (+ `.sbatch`); `check_fractional.py FRAC_DIR MAIN_DIR [--csv]` checks F1-F4 against the main run and reports the gap. `resolve.py`, `fractional_dp.py`, `pctsp_mip.py` are the fractional oracles. | `bestfirst/case_study_v2_mill_main_frac` |
| `scaling/` | **Scaling solve.** Four methods on 100 generated instances, T = 15..150 intermediaries: paper_bnb (guided branching), paper_bnb_random (random branching), npm_capped and lagrangian_bnp. The efficient-matching heuristic is the first step of the B&B root and is read from paper_bnb / paper_bnb_random (forced_lower_bound, efficient_set, efficient_wall_time). This also carries the B&B comparisons that bench_case_study (removed) ran on the case-study days. `make_scaling_instances.py` builds them once as case-study instance files with every case-study mill (`data/scaling_instances_v2/`, MANIFEST.json); `case_study_scaling.py` + `.sbatch` solves instance j with the case-study loader and costs, `--mill` (default `mill_main`). The generator is calibrated on the v2 instances: `build_calibration_v2.py` writes `data/generator_v2/`, `fit_alpha_sigma.py` fits alpha and the sigmas; `notebooks/scaling_generator_validation.ipynb` validates the generator and the instances (`validate_generator.py`: the earlier summary table). | `case_study_scaling_v5`, `case_study_scaling_v5_methods`, `bestfirst/case_study_scaling_v5_methods` |

The cluster commands are at the top of each `.sbatch` file.

## Results kept in `results/`

- `bestfirst/`: every B&B result behind the paper, rerun with best-first node selection (Dec 2026, branch
  `best-first`, `experiments/submit_bestfirst_2026-12.sh` wave 1): the case study on the three mills
  (`case_study_v2_mill_main`, `case_study_v2_mill_alt`, `case_study_v2` = mill_7), the six restricted runs,
  the three fractional runs (+ `*_frac_gaps.csv`) and the scaling B&B runs. All pass C1-C6 / F1-F4.
  Tables in `tables/bestfirst/<run>`.
  They reproduce the earlier max-violation runs exactly: the same Pi*, y*, y_ref and y_eff in all 160,704
  scenarios, welfare within 1e-7 V.
  Wave 2 (same script): the 18 pipeline-sensitivity runs `sens_v2_*` (+ `sensitivity_kappa1*.csv`, rebuilt
  with `experiments/case_study/sensitivity.py`, chosen = the best-first main run of that mill) and the three
  payments-only re-solves at y_eff `case_study_v2*_eff_welfare`. They also reproduce the earlier runs: the same
  y* and y_ref, Pi* within 5e-6 IDR, welfare at y_eff within 1e-7 V. On 2020-09-08 in
  `sens_v2_nolandcover` and `sens_v2_nolandcover_mill_alt` the VRP hit the 1,800 s limit at a 0.2% gap; both
  days were re-solved with a 14,400 s VRP limit (recorded in the files' constants), proved optimal, and
  give the same results (Pi* within 2e-7 IDR, same y*). All 18 folders now pass C1-C6.
- `case_study_scaling_v5` (VRP solutions; the old-rule B&B for the node-selection comparison) and
  `case_study_scaling_v5_methods` (npm_capped and lagrangian_bnp reruns): the scaling experiment.
- `paper/`: numbers.tex, numbers.json, robustness.csv and the exported tables.
- `archive/`: `maxviolation_2026-12/` (the superseded max-violation case-study runs and their tables),
  `v13/` (the v1.3 runs), `scaling_pre_v5/`.

## Data kept in `data/`

Folder names are the ones on the cluster, in the sbatch files, in `RUNS_2026-12.md` and in the saved
result metadata, so they are not renamed.

- `case_study_instances_v2_mills/` (+ `MANIFEST.json`): the 124 v2 days with every candidate mill;
  all case-study runs (`--mill mill_main`, the main run; `mill_7` and `mill_alt`, the robustness mills).
- `case_study_instances_v2_{rate,hinge,nolandcover,q080,q090,q110}_mills/`: the six pipeline variants
  (premium robustness, kappa = 1).
- `case_study_instances_v2/`: the v2 days with `mill_7` only, the source of the `_mills` sets
  (`case_study/make_mill_sets.py --src`) and of the generator calibration (`scaling/build_calibration_v2.py`).
- `case_study_v2_coverage.json`: covered trucks per v2 day (complete GPS, not left out by S5), anonymized
  ids only (`case_study/build_coverage.py`); used by `run_case_study.py --restrict`; rsync to the cluster.
- `graph_0-14960_00_new.pickle`: the road graph, used by every solve.
- `scaling_instances_v2/`: the 100 scaling instances (`make_scaling_instances.py`); rsync to the cluster.
- `generator_v2/` (farmers.csv, intermediaries.csv, coverage_by_day.csv, SOURCE.json): the scaling
  generator's calibration data (`build_calibration_v2.py`). coverage_by_day.csv gives each v2 day's covered
  trucks (complete GPS after S5) and collecting trucks; the generator's daily inactivity is drawn from
  idle_share = 1 - collecting / covered (pooled 1 - 978 / 1,194 = 18.1%), not from the share of the 14
  trucks with no farmers (43.7%, which counts no-GPS days as idle). alpha.json and sigmas.json for the
  road-node support are in `generator_v2_roads/` (`fit_alpha_sigma.py`).
- `precomputed_alpha.json`, `precomputed_sigmas.json`: read by `fit_alpha_sigma.py`.
- `case_study_instances_v13/` (+ `MANIFEST.json`): the archived v1.3 days, kept because the tests in
  `tests/` (and the broken-cap checks) solve them.
- `anon_all_instances/`: InstancePipeline's solver export; `InstancePipeline/pipeline/anon_mapping.py`
  reads it to re-verify the anonymization mapping.
- `default_mill.json` (local only): the location of the original mill (mill_7), read by
  `InstanceGenerator` when no mill is given. Mill locations are never committed.

`data/archive/` (moved there on 2026-12-16; nothing current reads it): the v1.3 variants
(`case_study_instances_v13_{ols,f2,f2_ols}`), the single-mill pipeline variants
(`case_study_instances_v2_{rate,hinge,nolandcover,q080,q090,q110}`, superseded by the `_mills` sets),
the superseded scaling sets (`scaling_instances_v2_grid`: 250 m grid support; `scaling_instances_v2_inactive44`:
road nodes with 43.7% inactivity), `daily_instances/static.json`, the original exp_18 calibration (`farmers.csv`, `farmers_14.csv`,
`intermediaries.csv`) and `case_study_instances_v2_coverage_counts.csv`.

## Archive

Everything else (exp_1-exp_19, the permuted 714-instance family and its variants, the robustness
experiments, fractional_check, the 350-pair whole-vs-fractional pilot, the old notebooks) is
under the git tag `pre-cleanup-2026-12`. Untracked results, data, figures and logs from that time
are in `Paper Revision/archive/StablePlatformMatching_2026-12/` (see its `INDEX.md`), including
`results/case_study_12_cap_farmtree`, the run behind the paper's current case-study numbers.
