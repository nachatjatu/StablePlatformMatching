"""
Shared by every case-study instance set and runner: the intermediaries' fixed costs sigma_t, the
travel costs they are built from, and the master seed.

    sigma_t = truck fixed cost + FIXED_COST_TRAVEL_FACTOR * travel_t + nu_t

travel_t is the one-way cost from t's location to the mill along the shortest path on the full
road graph (paved Instance.TRUCK_COST_PER_M per metre, dirt that times RoadGraph.DIRT_FACTOR), so
2 * travel_t is a round trip; nu_t is the stored noise (0 on the v1.3 observed days). Instance
files store travel_t and nu_t in their provenance; sigma_t is computed at load time.

Used by run_case_study.py, ../fractional_pctsp, tests/test_case_study_regression.py and
InstancePipeline's solver export (the permuted-family generator that also used it is under the
git tag pre-cleanup-2026-12).
"""

from __future__ import annotations

from pathlib import Path

from stable_platform_matchings.domain.instance import Instance

MASTER_SEED = 20261130
GRAPH_PATH = Path("data/graph_0-14960_00_new.pickle")  # relative to the repo root
FIXED_COST_TRAVEL_FACTOR = 2.0  # round trip


def travel_cost_constants() -> dict[str, float]:
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    return {"truck_cost_per_m": float(Instance.TRUCK_COST_PER_M),
            "dirt_factor": float(RoadGraph.DIRT_FACTOR)}


def road_travel_costs(day_path: Path) -> dict[str, float]:
    """
    One-way travel cost (Rp) from each intermediary's location to the mill along the shortest
    path on the full road graph, with the routing's edge weights (dirt edges DIRT_FACTOR x their
    length) and unit cost. Locations are static, so one observed day gives every intermediary.
    """
    import pickle
    import networkx as nx
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    with GRAPH_PATH.open("rb") as file:
        graph = RoadGraph(pickle.load(file))
    instance = Instance.from_yaml(day_path)
    instance.set_graph(graph)
    mill = instance.entity_id_to_graph_node[instance.mill.id]
    lengths = nx.single_source_dijkstra_path_length(graph.undirected_graph, mill, weight="weight")
    return {t.id: float(lengths[instance.entity_id_to_graph_node[t.id]] * instance.truck_cost_per_m)
            for t in instance.intermediaries}


def fixed_costs(instance, provenance: dict) -> dict[str, float]:
    """
    sigma_t = truck fixed cost + 2 * travel_t + nu_t for a loaded Instance (no graph needed). Uses
    the instance's own truck fixed cost, so sigma_t and the routing costs share one constant, and
    refuses if the stored travel costs were computed with other unit costs than the current ones.

    The result is the TOTAL fixed cost, including F = truck fixed cost. The optimizer's routes
    already charge F per truck, so the runner passes het_costs = sigma_t - F (run_case_study.py).
    F is read from the code's constant, not from the instance file: changing
    Instance.TRUCK_FIXED_COST changes sigma_t too (the runs record the F they used).
    """
    if provenance["travel_cost_constants"] != travel_cost_constants():
        raise ValueError(f"travel costs stored with {provenance['travel_cost_constants']}, "
                         f"current constants are {travel_cost_constants()}; regenerate the instances")
    travel = mill_travel_costs(instance, provenance)
    return {t.id: instance.truck_fixed_cost
            + FIXED_COST_TRAVEL_FACTOR * travel[t.id]
            + provenance["fixed_cost_noise"][t.id] for t in instance.intermediaries}


def mill_travel_costs(instance, provenance: dict) -> dict[str, float]:
    """
    travel_t to the instance's mill. Multi-mill sets (make_mill_sets.py) store one table per mill in
    provenance.travel_cost_to_mills, keyed by mill id; the loaded mill must have one (no fallback to
    another mill's costs). Single-mill files use provenance.travel_cost_to_mill.
    """
    tables = provenance.get("travel_cost_to_mills")
    if tables is None:
        return provenance["travel_cost_to_mill"]
    if instance.mill.id not in tables:
        raise ValueError(f"no travel costs stored for mill {instance.mill.id!r} (have {sorted(tables)})")
    return tables[instance.mill.id]
