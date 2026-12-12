# Experiments

Three solves. Run everything from the repo root (on Sherlock, `sbatch …`). `data/` and `results/`
are not tracked by git: the instances hold exact farm locations and the repository is public, so
instance sets are copied to the cluster with rsync and checked against their `MANIFEST.json`.

| Folder | Solve | Results dir |
|---|---|---|
| `case_study/` | **Main solve.** v1.3 daily instances (124 observed days x 144 scenarios), whole farmers: exact B&B plus the two NPM heuristics per scenario. `run_case_study.py` (+ `.sbatch`); checks `check_runs.py RESULTS_DIR`; tables `build_tables.py --results RESULTS_DIR`. `case_costs.py` holds sigma_t, the travel costs and the master seed (also used by InstancePipeline's solver export). `--restrict {match, match_stability, drop}` (v2 days) restricts the match to the day's covered trucks: stability against all 14 / against covered trucks only / covered trucks are the whole market (spreads over them too); covered trucks from `build_coverage.py` (`data/case_study_v2_coverage.json`). | `case_study_v13` |
| `fractional_pctsp/` | **Fractional solve.** The same (day, scenario) grid with fractional deviations, pro-rata payment and ambiguity charge: the lower bound Pi*_F. `run_fractional.py` (+ `.sbatch`); `check_fractional.py FRAC_DIR MAIN_DIR [--csv]` checks F1-F4 against the main run and reports the gap. `resolve.py`, `fractional_dp.py`, `pctsp_mip.py` are the fractional oracles. | `case_study_v13_frac` |
| `scaling/` | **Scaling solve.** Four methods on 100 generated instances, T = 15..150 intermediaries: paper_bnb (guided branching), paper_bnb_random (random branching), npm_capped and lagrangian_bnp. The efficient-matching heuristic is the first step of the B&B root and is read from paper_bnb / paper_bnb_random (forced_lower_bound, efficient_set, efficient_wall_time). This also carries the B&B comparisons that bench_case_study (removed) ran on the case-study days. `make_scaling_instances.py` builds them once as case-study instance files with every case-study mill (`data/scaling_instances_v2/`, MANIFEST.json); `case_study_scaling.py` + `.sbatch` solves instance j with the case-study loader and costs, `--mill` (default `mill_main`). The generator is calibrated on the v2 instances: `build_calibration_v2.py` writes `data/generator_v2/`, `fit_alpha_sigma.py` fits alpha and the sigmas; `notebooks/scaling_generator_validation.ipynb` validates the generator and the instances (`validate_generator.py`: the earlier summary table). | `case_study_scaling` |

The commands for Sherlock are at the top of each `.sbatch` file.

## Data kept in `data/`

- `case_study_instances_v13/` (+ `MANIFEST.json`) and `graph_0-14960_00_new.pickle`: main and fractional solves.
- `anon_all_instances/` and `daily_instances/static.json`: InstancePipeline's solver export (anonymization check and truck bases).
- `scaling_instances_v2/`: the 100 scaling instances (make_scaling_instances.py); rsync to the cluster.
- `case_study_v2_coverage.json`: covered trucks per v2 day (complete GPS, not left out by S5), anonymized ids only (experiments/case_study/build_coverage.py, from the local pipeline outputs); used by run_case_study.py --restrict; rsync to the cluster.
- `generator_v2/` (farmers.csv, intermediaries.csv, coverage_by_day.csv, SOURCE.json): the scaling generator's calibration data (build_calibration_v2.py). coverage_by_day.csv gives each v2 day's covered trucks (complete GPS after S5) and collecting trucks; the generator's daily inactivity is drawn from idle_share = 1 - collecting / covered (pooled 1 - 978 / 1,194 = 18.1%), not from the share of the 14 trucks with no farmers (43.7%, which counts no-GPS days as idle). alpha.json and sigmas.json for the road-node support are in `generator_v2_roads/` (fit_alpha_sigma.py).
- `scaling_instances_v2_grid/`, `scaling_instances_v2_inactive44/`: superseded scaling sets (250 m grid support; road nodes with 43.7% inactivity), kept for comparison. The older `farmers.csv`, `farmers_14.csv`, `intermediaries.csv`, `precomputed_*.json` are the original calibration (exp_18_gen).

## Archive

Everything else (exp_1-exp_19, the permuted 714-instance family and its variants, the robustness
experiments, fractional_check, the 350-pair whole-vs-fractional pilot, the old notebooks) is
under the git tag `pre-cleanup-2026-12`. Untracked results, data, figures and logs from that time
are in `Paper Revision/archive/StablePlatformMatching_2026-12/` (see its `INDEX.md`), including
`results/case_study_12_cap_farmtree`, the run behind the paper's current case-study numbers.
