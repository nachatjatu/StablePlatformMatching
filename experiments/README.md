# Experiments

Three solves. Run everything from the repo root (on Sherlock, `sbatch …`). `data/` and `results/`
are not tracked by git: the instances hold exact farm locations and the repository is public, so
instance sets are copied to the cluster with rsync and checked against their `MANIFEST.json`.

| Folder | Solve | Results dir |
|---|---|---|
| `case_study/` | **Main solve.** v1.3 daily instances (124 observed days x 144 scenarios), whole farmers: exact B&B plus the two NPM heuristics per scenario. `run_case_study.py` (+ `.sbatch`); checks `check_runs.py RESULTS_DIR`; tables `build_tables.py --results RESULTS_DIR`. `case_costs.py` holds sigma_t, the travel costs and the master seed (also used by InstancePipeline's solver export). | `case_study_v13` |
| `fractional_pctsp/` | **Fractional solve.** The same (day, scenario) grid with fractional deviations, pro-rata payment and ambiguity charge: the lower bound Pi*_F. `run_fractional.py` (+ `.sbatch`); `check_fractional.py FRAC_DIR MAIN_DIR [--csv]` checks F1-F4 against the main run and reports the gap. `resolve.py`, `fractional_dp.py`, `pctsp_mip.py` are the fractional oracles. | `case_study_v13_frac` |
| `scaling/` | **Scaling solve** (to be rerun). Exact B&B vs the heuristics on generated instances, T = 15..150 intermediaries (`exp_18.py` + `.sbatch`; inputs `data/farmers*.csv`, `data/intermediaries.csv`, `data/precomputed_*.json`). | `exp_18_gen` |

The commands for Sherlock are at the top of each `.sbatch` file.

## Data kept in `data/`

- `case_study_instances_v13/` (+ `MANIFEST.json`) and `graph_0-14960_00_new.pickle`: main and fractional solves.
- `anon_all_instances/` and `daily_instances/static.json`: InstancePipeline's solver export (anonymization check and truck bases).
- `farmers.csv`, `farmers_14.csv`, `intermediaries.csv`, `precomputed_alpha.json`, `precomputed_sigmas.json`: scaling.

## Archive

Everything else (exp_1-exp_19, the permuted 714-instance family and its variants, the robustness
experiments, fractional_check, the 350-pair whole-vs-fractional pilot, the old notebooks) is
under the git tag `pre-cleanup-2026-12`. Untracked results, data, figures and logs from that time
are in `Paper Revision/archive/StablePlatformMatching_2026-12/` (see its `INDEX.md`), including
`results/case_study_12_cap_farmtree`, the run behind the paper's current case-study numbers.
