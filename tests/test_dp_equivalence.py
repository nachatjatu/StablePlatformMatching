"""
Regression tests for the prize-collecting tour DP (PrizeMatrix).

1. The fast DP (`PrizeMatrix.solve`, both the numba kernel and the numpy fallback) returns
   exactly what the original algorithm (`solve_reference`) returns: the same values bit for bit,
   the same farmer sets and the same order, on the observed days and on case-study instances,
   for prize vectors chosen to stress ties, signs and magnitudes.
2. The original algorithm is itself correct: on small instances its best value at every load
   equals the brute-force optimum over all farmer subsets that fit in a truck, where a subset's
   cost is its tour along the routing tree (Route cost minus the truck's fixed cost).

Needs the road graph and the observed days in data/ (skipped otherwise). Case-study instances
in data/case_study_instances are used when present.
"""

from __future__ import annotations

import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

import stable_platform_matchings.optimization.solvers.dynamic_solvers as dyn
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"
DAYS = sorted((REPO_ROOT / "data" / "anon_14_day_instances").glob("2020-*.yaml"))
CASE_STUDY = REPO_ROOT / "data" / "case_study_instances"

pytestmark = pytest.mark.skipif(not GRAPH_PATH.is_file() or len(DAYS) != 14,
                                reason="road graph / instance data not available")


@pytest.fixture(scope="module")
def road_graph() -> RoadGraph:
    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))


def case_study_paths() -> list[Path]:
    if not CASE_STUDY.is_dir():
        return []
    paths = sorted(CASE_STUDY.glob("c*_d*.yaml"))
    # a spread of cycles and days, plus the largest instance
    chosen = paths[14::47][:14]
    largest = CASE_STUDY / "c09_d14.yaml"
    return chosen + ([largest] if largest.is_file() and largest not in chosen else [])


def solver_for(path: Path, road_graph: RoadGraph) -> dyn.DynamicTSPSolver:
    instance = Instance.from_yaml(path)
    instance.set_graph(road_graph)
    return dyn.DynamicTSPSolver(instance)


def prize_vectors(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "mixed signs": rng.normal(2e6, 3e6, n),
        "many ties": rng.integers(-3, 4, n) * 1e5,
        "all equal": np.full(n, 1.5e6),
        "all negative": -np.abs(rng.normal(1e6, 5e5, n)),
        "huge (eta ~ 1e15)": -2.4e16 + rng.normal(0, 1e6, n),
        "realistic": 2_513_000 * rng.uniform(0.1, 4.5, n) - rng.uniform(0, 1.2e7, n),
    }


def assert_same(fast, ref) -> None:
    fast_values, fast_sets = fast
    ref_values, ref_sets = ref
    assert len(fast_values) == len(ref_values)
    assert np.array_equal(np.array(fast_values), np.array(ref_values))  # bitwise, not approx
    for a, b in zip(fast_sets, ref_sets, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("kernel", ["numba", "numpy", "kernel-uncompiled"])
def test_fast_dp_matches_reference(kernel: str, road_graph: RoadGraph, monkeypatch) -> None:
    """
    numba: the compiled kernel (what the cluster runs); numpy: the fallback; kernel-uncompiled:
    the kernel's own Python source run without numba, so its logic is tested even where numba is
    not installed (slow, so on fewer instances).
    """
    paths = DAYS + case_study_paths()
    if kernel == "numba" and dyn._dp_merges_compiled is None:
        pytest.skip("numba not installed")
    if kernel == "numpy":
        monkeypatch.setattr(dyn, "_dp_merges_compiled", None)
    if kernel == "kernel-uncompiled":
        monkeypatch.setattr(dyn, "_dp_merges_compiled", dyn._dp_merges_python)
        paths = DAYS[:3] + case_study_paths()[-2:]
    n_checked = 0
    for path in paths:
        pm = solver_for(path, road_graph).prize_matrix
        for name, prizes in prize_vectors(pm.n_farmers, seed=len(str(path))).items():
            for threshold in (-np.inf, 0.0):
                fast = pm.solve(list(prizes), threshold)
                ref = pm.solve_reference(list(prizes), threshold)
                try:
                    assert_same(fast, ref)
                except AssertionError as error:
                    raise AssertionError(f"{path.name}, {name}, threshold {threshold}") from error
                n_checked += 1
    assert n_checked >= len(paths) * 6 * 2


def brute_force_best_by_load(solver: dyn.DynamicTSPSolver, prizes: np.ndarray) -> dict[int, float]:
    """Max over farmer subsets of total prize minus tour cost, for each scaled load."""
    inst, pm = solver.instance, solver.prize_matrix
    q = pm.quantity_by_farmer_idx
    best: dict[int, float] = {}
    ids = [farmer.id for farmer in inst.farmers]
    for r in range(1, len(ids) + 1):
        for subset in itertools.combinations(range(len(ids)), r):
            load = sum(q[f] for f in subset)
            if load > pm.q_max:
                continue
            tour = inst.calculate_tree_path([ids[f] for f in subset]).cost - inst.truck_fixed_cost
            value = float(sum(prizes[f] for f in subset)) - tour
            if value > best.get(load, -np.inf):
                best[load] = value
    return best


def small_instances() -> list[Path]:
    days = [p for p in DAYS if p.stem == "2020-08-30"]  # 14 farmers
    small = []
    if CASE_STUDY.is_dir():
        import yaml
        sizes = []
        for p in sorted(CASE_STUDY.glob("c*_d*.yaml"))[14:]:
            with p.open() as file:
                sizes.append((len(yaml.safe_load(file)["farmers"]), p))
        small = [p for _, p in sorted(sizes)[:2]]  # the two smallest permuted instances
    return days + small


@pytest.mark.parametrize("path", small_instances(), ids=lambda p: p.stem)
def test_reference_dp_matches_brute_force(path: Path, road_graph: RoadGraph) -> None:
    solver = solver_for(path, road_graph)
    pm = solver.prize_matrix
    for name, prizes in prize_vectors(pm.n_farmers, seed=7).items():
        if name == "huge (eta ~ 1e15)":
            continue  # sums of 1e16 values lose the tour cost to rounding; covered above
        pm.solve_reference(list(prizes), -np.inf)
        dp = {q: pm.best_prizes[pm.root_node_idx, q] for q in range(1, pm.q_max + 1)
              if pm.best_prizes[pm.root_node_idx, q] > -np.inf}
        brute = brute_force_best_by_load(solver, prizes)
        assert set(dp) == set(brute), f"{name}: loads differ"
        for load, value in brute.items():
            assert dp[load] == pytest.approx(value, rel=1e-12, abs=1e-6), f"{name}, load {load}"
