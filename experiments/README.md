# Experiments

Run everything from the repo root, e.g. `sbatch experiments/exp_2/exp_2.sbatch` on Sherlock or
`python experiments/exp_2/exp_2.py JOB_ID`. Each script writes to `results/<results dir>/job_<j>/`.

`results/` is not tracked by git. On the cluster it is flat (`results/<results dir>`); locally,
superseded and robustness runs are moved under `results/archive/`. Notebooks for each experiment
are in `notebooks/` (active) or `notebooks/archive/` (archived).

## Active

| Experiment | What it does | Results dir | Notebook | Status |
|---|---|---|---|---|
| `exp_1` | Intermediary match rates, profits and prices vs. deviation potential and costs; no pay vs. pay (exact VRP) | `exp_1_exact` | `exp_1_exact_results` | paper |
| `exp_2` | Platform profit and welfare vs. a common ε = 1..9, paired within instance; day j mod 14 (14 instances per day) | `exp_2_sweep_mod` | `exp_2_sweep_results` | paper |
| `exp_2_base` | exp_2's solves on the 14 observed days, unperturbed (the "observed" line in exp_2's figures) | `exp_2_base_exact` | `exp_2_sweep_results` | paper |
| `exp_8` | NPM heuristic performance on empirical instances (exp_1_exact's instances, exact VRP) | `exp_8_exact` | `exp_8_exact_results` | paper |
| `exp_17` | Intermediary heterogeneity: mean-preserving spreads of ε (network) and fixed costs, and when the platform leaves the efficient matching | `exp_17_uncapped` | `exp_17_results` | active |
| `exp_18` | Computational scaling of exact B&B vs. two heuristics on generated instances, T = 15..150 intermediaries | `exp_18_gen` | — | running |
| `exp_19` | The paper's B&B vs. the Lagrangian branch-and-price benchmark, and guided vs. random branching (§4.1) | `exp_19` | `exp_19_results` | active |

Superseded runs of active experiments (locally under `results/archive/superseded/`):
`exp_17_capped` (ε capped at truck capacity), `exp_2_sweep_random_days` (exp_1_exact's run-0
instances, days drawn at random), and the older `exp_1`, `exp_2`, `exp_2_exact`, `exp_2_base`,
`exp_8` and `*_pre_d60016a` runs.

## Archived: `archive/robustness/`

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
