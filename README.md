# Stable platform matching

Code for the paper's algorithms and computational results: the exact branch-and-bound for the
platform's stable matching problem (§4.1), the minimum-cost and network-prioritized heuristics, the
branch-and-price benchmark, the case study (§5) and the scaling experiment (§5.4).

## Layout

| Folder | Content |
|---|---|
| `src/stable_platform_matchings/` | The library. `domain/` holds farmers, intermediaries (trucks), routes, matchings and instances; `optimization/` holds the solver: branch-and-bound over intermediary sets (`optimizer.py`, `branch.py`), the LP and dynamic-programming oracles (`solvers/`) and the search strategies; `graphs/` builds travel costs on a road graph; `generation/` generates synthetic instances. |
| `experiments/case_study/` | The case study. `run_case_study.py` solves every (day, parameter setting) of a set of daily instances; `case_costs.py` holds the fixed and travel costs; `check_runs.py` and `check_broken.py` check the stored results; `build_tables.py` and `sensitivity.py` summarize them. |
| `experiments/fractional_pctsp/` | The fractional relaxation (farmers may be split in deviations), used as a bound in the case study. |
| `experiments/scaling/` | The scaling experiment. `make_scaling_instances.py` generates the 100 synthetic days (10 per number of intermediaries, \|T\| = 15, 30, ..., 150) from a generator calibrated on the case-study days (`build_calibration_v2.py`, `fit_alpha_sigma.py`); `case_study_scaling.py` solves one day with one method. |
| `experiments/paper/` | Turns stored results into the paper's numbers (`stats.py`, `scaling.py`, written to `numbers.tex` as one LaTeX macro per number) and figures (`figures.py`). |
| `notebooks/` | The results, with outputs: `paper.ipynb` (case study, in paper order), `robustness.ipynb` (the same numbers on every robustness variant), `scaling_results.ipynb` (§5.4), `broken_cap_results.ipynb` (a cap on the share of tons moved away from their status-quo truck). |
| `figures/paper/` | The figures as produced by the notebooks. |
| `tests/` | Consistency checks of the solver (exact methods agree with each other and with brute force; oracles agree), and a regression test against stored case-study results. |

## Data

The case-study instances are not included. They are built from a year of GPS traces of the
collection trucks that serve one mill, and they hold the exact locations of farms and of the
trucks' bases; they cannot be made public. For the same reason the road graph, the generator's
calibration data (which are drawn from those days) and the solver's result files are not included.

The instances were built by a separate pipeline that is not part of this repository. From the raw
GPS pings it detects stops (speed below 5 km/h for at least 3 minutes), classifies them as mill,
base or pickup visits, groups pickups into places, and turns each pickup into one farmer, with a
location and a quantity estimated from the stop's duration (18.2 minutes per ton, fitted on labelled
tracks). A truck's own pickups that day form its status-quo route. Truck, farmer and mill
identifiers are replaced by anonymous ids (`mill_main`, `mill_alt`, `mill_7`, ...) before the
instances reach this code. Days are kept when at least 8 of the 14 trucks have complete GPS
coverage (124 days).

Everything under `data/` and `results/` is read from those private files, so the experiment scripts
and the tests (which skip when the data are missing) cannot be run from this repository alone. The
notebooks keep their outputs, so every number and figure can be traced to the code that computes it.

## Installation

Python 3.11 or later and Gurobi 13 (a licence is needed to solve):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions used for the paper (gurobipy 13.0.1).

## Running

With the data in place, from the repository root:

```bash
python experiments/case_study/run_case_study.py --help     # case study: one day, all parameter settings
python experiments/scaling/case_study_scaling.py --help    # scaling: one day, one method
python -m pytest                                           # fast tests; add -m slow for the re-solves
```

The case study and scaling runs were run as job arrays on a computing cluster, one task per day
(case study) or per (day, method) pair (scaling). The scaling runs all used AMD EPYC 7502 processors
with 4 threads and an 8-hour limit per run. The notebooks then read the result files and write the
numbers and figures.
