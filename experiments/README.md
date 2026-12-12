# Experiments

Three solves. Run everything from the repo root (on Sherlock, `sbatch …`). `data/` and `results/`
are not tracked by git: the instances hold exact farm locations and the repository is public, so
instance sets are copied to the cluster with rsync and checked against their `MANIFEST.json`.

| Folder | Solve | Results dir |
|---|---|---|
| `case_study/` | **Main solve.** v1.3 daily instances (124 observed days x 144 scenarios), whole farmers: exact B&B plus the two NPM heuristics per scenario. `run_case_study.py` (+ `.sbatch`); checks `check_runs.py RESULTS_DIR`; tables `build_tables.py --results RESULTS_DIR`. `case_costs.py` holds sigma_t, the travel costs and the master seed (also used by InstancePipeline's solver export). | `case_study_v13` |
| `case_study/bench_case_study.py` | **B&B benchmark.** The 124 v2 days at kappa = 1, eps_bar = 3: paper_bnb vs paper_bnb_random, paper_bnb_random_v2 and lagrangian_bnp (§3.2's speedup claims; + `.sbatch`). | `bench_v2` |
| `fractional_pctsp/` | **Fractional solve.** The same (day, scenario) grid with fractional deviations, pro-rata payment and ambiguity charge: the lower bound Pi*_F. `run_fractional.py` (+ `.sbatch`); `check_fractional.py FRAC_DIR MAIN_DIR [--csv]` checks F1-F4 against the main run and reports the gap. `resolve.py`, `fractional_dp.py`, `pctsp_mip.py` are the fractional oracles. | `case_study_v13_frac` |
| `scaling/` | **Scaling solve.** Exact B&B vs the heuristics and the B&B benchmarks on generated instances, T = 15..150 intermediaries (`exp_18.py` + `.sbatch`). The generator is calibrated on the v2 instances: `build_calibration_v2.py` writes `data/generator_v2/`, `fit_alpha_sigma.py` fits alpha and the sigmas, `validate_generator.py` compares generated and v2 days. | `exp_18_v2` |

The commands for Sherlock are at the top of each `.sbatch` file.

## Data kept in `data/`

- `case_study_instances_v13/` (+ `MANIFEST.json`) and `graph_0-14960_00_new.pickle`: main and fractional solves.
- `anon_all_instances/` and `daily_instances/static.json`: InstancePipeline's solver export (anonymization check and truck bases).
- `generator_v2/` (farmers.csv, intermediaries.csv, alpha.json, sigmas.json, fit_log.json, SOURCE.json): the scaling generator's calibration. The older `farmers.csv`, `farmers_14.csv`, `intermediaries.csv`, `precomputed_*.json` are the original calibration (exp_18_gen).

## Archive

Everything else (exp_1-exp_19, the permuted 714-instance family and its variants, the robustness
experiments, fractional_check, the 350-pair whole-vs-fractional pilot, the old notebooks) is
under the git tag `pre-cleanup-2026-12`. Untracked results, data, figures and logs from that time
are in `Paper Revision/archive/StablePlatformMatching_2026-12/` (see its `INDEX.md`), including
`results/case_study_12_cap_farmtree`, the run behind the paper's current case-study numbers.
