"""
Regression test: re-solve a sample of the main case-study scenarios and compare with the saved
results in results/case_study_12_cap_farmtree (the run behind the paper's case-study numbers).

The scenarios are set up exactly as experiments/case_study/run_case_study.py does (its own
functions are imported: ambiguity levels, cost spreads, het costs, solver options), on three
instances chosen for small setup time and a mix of efficient and inefficient scenarios. For each
scenario the test compares the outcomes that are unique in theory:

  - termination status of the exact solve (paper_bnb);
  - Pi* (platform profit) and the extreme welfare values over optimal solutions;
  - Pi^eff and y^eff (the minimum-cost matching);
  - Pi of both NPM variants and their candidate index k;
  - y* (the matched set at the optimum; unique in these scenarios, flagged separately if not).

Farmer payments are not compared: they are not unique and vary with LP threading (see the
solver-nondeterminism note). Money is compared with an absolute tolerance of 1e-7 of the
scenario's fruit value V, except the welfare extremes (1e-5 V): they are optimized over
solutions within the re-optimization slack of Pi* (Tolerances.primary_objective), and move by
up to ~2000x a change in that slack (the saved run used 1 Rp, now 1e-8 V; the extremes then
differ by up to 2e-6 V).

Needs data/ and results/ (skipped otherwise). Slow (a few minutes): run with
    python3 -m pytest tests/test_case_study_regression.py -m slow -q
"""

from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = REPO_ROOT / "experiments" / "case_study"
INSTANCE_DIR = REPO_ROOT / "data" / "case_study_instances_12_cap"
RESULTS_DIR = REPO_ROOT / "results" / "case_study_12_cap_farmtree"
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"

INSTANCES = ["c11_d07", "c31_d07", "c05_d11"]  # 14 / 22 / 18 farmers; c05_d11 has no inefficiency
EPS_BARS = [1.0, 3.0, 5.0, 8.0]
KAPPA_DEVS = [0.5, 2.0]
KAPPA_COSTS = [1.0, 2.0]
MONEY_TOL = 1e-7  # share of V
WELFARE_TOL = 1e-5  # share of V, for the welfare extremes

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (INSTANCE_DIR.is_dir() and RESULTS_DIR.is_dir() and GRAPH_PATH.is_file()),
                       reason="needs data/case_study_instances_12_cap, results/case_study_12_cap_farmtree "
                              "and the road graph"),
]


@pytest.fixture(scope="module")
def runner():
    sys.path.insert(0, str(RUNNER_DIR))
    import run_case_study  # noqa: PLC0415  (imported here: it needs its folder on sys.path)

    return run_case_study


@pytest.fixture(scope="module")
def road_graph():
    from stable_platform_matchings.graphs.road_graphs import RoadGraph

    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))


def saved_runs(name: str) -> tuple[dict, dict]:
    with gzip.open(RESULTS_DIR / f"{name}.json.gz", "rt", encoding="utf-8") as file:
        saved = json.load(file)
    runs = {tuple(r["scenario"].values()): r for r in saved["runs"]}
    return saved, runs


def resolve(runner, road_graph, name: str) -> tuple[dict, dict]:
    """Re-solve the sampled scenarios of one instance; returns (saved runs, new runs)."""
    import build_instances  # noqa: PLC0415  (from RUNNER_DIR)

    from stable_platform_matchings.domain.hist_sets import status_quo_quantities_for_method
    from stable_platform_matchings.optimization.optimizer import Optimizer
    from stable_platform_matchings.optimization.options import OptimizerParams

    saved, runs = saved_runs(name)
    assert saved["constants"]["tree_terminals"] == runner.TREE_TERMINALS == "farmers"
    instance, prov = runner.load_instance(INSTANCE_DIR / f"{name}.yaml", road_graph)
    n = {t: float(q) for t, q in
         status_quo_quantities_for_method(instance, runner.HIST_SET_METHOD).items()}
    sigma = build_instances.fixed_costs(instance, prov)
    assert n == saved["instance"]["n"] and sigma == saved["instance"]["sigma"]
    seed = saved["instance"]["seed"]
    fruit_value = saved["instance"]["fruit_value"]
    tfc = instance.truck_fixed_cost
    optimizer = Optimizer(instance=instance, params=OptimizerParams(
        het_costs={t: s - tfc for t, s in sigma.items()}, backend="gurobi",
        vrp_mode=runner.VRP_MODE, vrp_time_limit_seconds=runner.VRP_TIME_LIMIT_SECONDS,
        vrp_mip_gap=runner.VRP_MIP_GAP, threads=1, verbose=False))
    saved_routing = {int(k): v for k, v in saved["instance"]["routing_cost_by_truck_count"].items()}
    for k, v in optimizer.routing_cost_by_truck_count.items():
        if k in saved_routing:
            assert v == pytest.approx(saved_routing[k], abs=MONEY_TOL * fruit_value), f"routing[{k}]"
    new = {}
    for kappa_cost in KAPPA_COSTS:
        sigma_k = runner.spread_costs(sigma, kappa_cost)
        optimizer.set_het_costs({t: s - tfc for t, s in sigma_k.items()})
        for kappa_dev in KAPPA_DEVS:
            for eps_bar in EPS_BARS:
                scenario = (eps_bar, kappa_dev, kappa_cost)
                new[scenario] = runner.run_scenario(optimizer, instance, n, sigma_k, scenario, seed,
                                                    fruit_value)
    return runs, new


def compare(saved: dict, new: dict) -> list[str]:
    """Differences in the unique outcomes of one scenario (empty if none)."""
    tol = MONEY_TOL * saved["fruit_value"]
    diffs = []

    def money(label, a, b, tol=tol):
        if (a is None) != (b is None) or (a is not None and abs(a - b) > tol):
            diffs.append(f"{label}: saved {a}, new {b}")

    def same(label, a, b):
        if a != b:
            diffs.append(f"{label}: saved {a}, new {b}")

    same("status", saved["status"], new["status"])
    money("Pi*", saved["opt"]["profit"], new["opt"]["profit"])
    for key in ["WF_min", "WF_max", "WT_min", "WT_max"]:
        money(key, (saved["welfare_bounds"] or {}).get(key), (new["welfare_bounds"] or {}).get(key),
              tol=WELFARE_TOL * saved["fruit_value"])
    money("Pi_eff", saved["eff"]["profit"], new["eff"]["profit"])
    same("y_eff", saved["eff"]["matched"], new["eff"]["matched"])
    for h in ["npm", "npm_capped"]:
        money(f"Pi_{h}", saved[h]["profit"], new[h]["profit"])
        same(f"k_{h}", saved[h]["k"], new[h]["k"])
    same("y*", saved["opt"]["matched"], new["opt"]["matched"])
    return diffs


@pytest.mark.parametrize("name", INSTANCES)
def test_case_study_scenarios_reproduce(runner, road_graph, name):
    runs, new = resolve(runner, road_graph, name)
    failures = {s: d for s, r in new.items() if (d := compare(runs[s], r))}
    n_ineff = sum((runs[s]["opt"]["profit"] - runs[s]["eff"]["profit"]) > MONEY_TOL * runs[s]["fruit_value"]
                  for s in new)
    print(f"{name}: {len(new)} scenarios ({n_ineff} inefficient), {len(failures)} differ")
    assert not failures, "\n".join(f"{s}: {d}" for s, d in failures.items())
