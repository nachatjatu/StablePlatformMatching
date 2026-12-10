# Experiments

Run everything from the repo root, e.g. `sbatch experiments/case_study/run_case_study.sbatch` on
Sherlock. `results/` and `data/` are not tracked by git (instance data are copied to the cluster
with rsync). On the cluster `results/` is flat (`results/<results dir>`); locally, superseded and
robustness runs are moved under `results/archive/`. Notebooks are in `notebooks/` (active) or
`notebooks/archive/` (archived).

## Active

| Folder | What it does | Results dir |
|---|---|---|
| `case_study` | Case study on the v1.3 daily instances (125 observed days x 144 scenarios): `run_case_study.py` (+ `.sbatch`), checks `check_runs.py`, tables `build_tables.py`; `case_costs.py` holds sigma_t, the travel costs and the master seed (also used by InstancePipeline). `case_study/permuted/` is the earlier 714-instance permuted family (generator, checks, the 12-intermediary and capped variants) | `case_study_v13` |
| `fractional_pctsp` | Whole vs fractional farmers: `run_fractional.py` (+ `.sbatch`) solves the fractional bound for every case-study (day, scenario), `check_fractional.py` compares it with the main run; `robustness_v13.py` is the earlier 350-pair sample; `resolve.py`, `fractional_dp.py`, `pctsp_mip.py` are the fractional oracles | `case_study_v13_frac` |
| `fractional_check` | Would fractional deviations break stored case-study solutions? Worst-case whole vs fractional deviation profit at the stored payments (pro rata) | (local `output/`) |

## Archived: `archive/`

Paths inside the archived scripts point at `experiments/archive/...`, so they still run from the
repo root and write to the flat `results/<name>`.

`archive/gps_routes/build_anon_routes.py` is still used: InstancePipeline's solver export
(`pipeline/solver_export.py`) imports its `load_mapping`, the real-name -> pseudonym mapping that
anonymizes the instances. Do not delete it.

| Experiment | What it does | Results dir | Notebook |
|---|---|---|---|
| `exp_1` | Intermediary match rates, profits and prices vs. deviation potential and costs; no pay vs. pay (exact VRP) | `exp_1_exact` | `exp_1_exact_results` |
| `exp_2` | Platform profit and welfare vs. a common ε = 1..9, paired within instance; day j mod 14 (14 instances per day) | `exp_2_sweep_mod` | `exp_2_sweep_results` |
| `exp_2_base` | exp_2's solves on the 14 observed days, unperturbed (the "observed" line in exp_2's figures) | `exp_2_base_exact` | `exp_2_sweep_results` |
| `exp_8` | NPM heuristic performance on empirical instances (exp_1_exact's instances, exact VRP) | `exp_8_exact` | `exp_8_exact_results` |
| `exp_17` | Intermediary heterogeneity: mean-preserving spreads of ε (network) and fixed costs, and when the platform leaves the efficient matching | `exp_17_uncapped` | `exp_17_results` |
| `exp_18` | Computational scaling of exact B&B vs. two heuristics on generated instances, T = 15..150 intermediaries | `exp_18_gen` | — |
| `exp_19` | The paper's B&B vs. the Lagrangian branch-and-price benchmark, and guided vs. random branching (§4.1) | `exp_19` | `exp_19_results` |
| `daily_instances` | First daily-instance pipeline (superseded by InstancePipeline v1.3) | — | — |
| `gps_routes` | Anonymized GPS routes and the truck-name mapping (`load_mapping`, still used, see above) | — | — |

Superseded runs of these experiments (locally under `results/archive/superseded/`):
`exp_17_capped` (ε capped at truck capacity), `exp_2_sweep_random_days` (exp_1_exact's run-0
instances, days drawn at random), and the older `exp_1`, `exp_2`, `exp_2_exact`, `exp_2_base`,
`exp_8` and `*_pre_d60016a` runs.

### `archive/robustness/`


Synthetic robustness checks, kept for reference. Most used heuristic (not exact) VRPs. Paths
inside these scripts point at `experiments/archive/robustness/...`, so they still run from the
repo root; they still write to the flat `results/<name>` (archived locally under
`results/archive/robustness/`).

| Experiment | What it does | Results dir |
|---|---|---|
| `exp_3` | Welfare and profit vs. number of historical sets, fixed ε | `exp_3` |
| `exp_4` | Computational scaling, exact vs. heuristics (merged days) | `exp_4_exact`, `exp_4_heuristic` |
| `exp_5` | Welfare and profit vs. ε, varying the number of historical sets | `exp_5` |
| `exp_6` | Counterfactual profit lost by not calibrating ε | `exp_6` |
| `exp_7` | High-type match rate vs. ε_h sweep (general instances) | `exp_7` |
| `exp_9` | NPM heuristic performance on synthetic (generated) instances | `exp_9` |
| `exp_10` | Pre-saturation inefficient regime on designed two-type instances (road network) | `exp_10` |
| `exp_11` | exp_10 with linear collection costs that match the stylized model (§3.2) | `exp_11` |
| `exp_12` | Pre-saturation inefficient regime on compact-window designed instances (road network) | `exp_12` |
| `exp_13` | exp_12 with linear collection costs that match the stylized model (§3.2) | `exp_13` |
| `exp_14` | Is keeping the high types matched costlier than pricing them out? (exp_10–13 instances; also deviation and swap diagnostics) | `exp_14` |
| `exp_15` | exp_2 with ε proportional to intermediary size, ε_t = ζ · n_t | `exp_15` |

`exp_16` (farmer welfare vs. ε_h on exp_10's instances) has no script here; it exists only as a
notebook and results under `archive/robustness/`. `results/archive/robustness/double_switchbacks`
has no script or notebook.
