"""
Tests for Instance.set_graph(tree_terminals=...): the routing tree over the mill and farmers only
("farmers", used by the case study) versus over every entity including intermediary bases ("all",
the default).

1. "farmers": the tree spans exactly the mill and the farmers; no intermediary base is a node or a
   root path; intermediary distances to the mill are not computed, farmer ones are.
2. On either tree, a one-truck route's cost equals F + 2 x (weight of the union of the farmers'
   root paths) x cost per metre, i.e. the tree, root_edges and tree_order agree.
3. Farmer distances to the mill are the root-path weights on that tree.
4. The default is "all" and is unchanged by an explicit "all"; bad values are rejected; the setting
   survives save_graph_data / load_graph_data.

Needs the road graph and the case-study instances in data/; skipped without them.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"
CASE_STUDY = REPO_ROOT / "data" / "case_study_instances_v13"
NAMES = ["2021-01-01", "2020-12-31", "2020-09-08"]  # smallest (10 farmers), median (29), largest (55)

pytestmark = pytest.mark.skipif(
    not GRAPH_PATH.is_file() or not all((CASE_STUDY / f"{n}.yaml").is_file() for n in NAMES),
    reason="road graph / case-study instances not available",
)


@pytest.fixture(scope="module")
def road_graph() -> RoadGraph:
    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))


def load(name: str, road_graph: RoadGraph, **kwargs) -> Instance:
    instance = Instance.from_yaml(CASE_STUDY / f"{name}.yaml")
    instance.set_graph(road_graph, **kwargs)
    return instance


def path_weight(instance: Instance, edges) -> float:
    return sum(instance.tree[u][v]["weight"] for u, v in edges)


@pytest.mark.parametrize("name", NAMES)
def test_farmer_tree_spans_mill_and_farmers_only(name: str, road_graph: RoadGraph) -> None:
    instance = load(name, road_graph, tree_terminals="farmers")
    farmer_ids = {f.id for f in instance.farmers}
    intermediary_ids = {t.id for t in instance.intermediaries}

    assert instance.tree_terminals == "farmers"
    assert set(instance.root_edges) == farmer_ids | {instance.mill.id}
    tree_nodes = set(instance.tree.nodes)
    assert farmer_ids <= tree_nodes and instance.mill_key in tree_nodes
    assert not intermediary_ids & tree_nodes  # bases are not even leaves
    assert set(instance.dist_to_mill) == farmer_ids
    assert set(instance.dirt_to_mill) == farmer_ids
    assert set(instance.paved_to_mill) == farmer_ids


@pytest.mark.parametrize("terminals", ["farmers", "all"])
@pytest.mark.parametrize("name", NAMES)
def test_route_cost_is_twice_the_spanned_subtree(name: str, terminals: str,
                                                 road_graph: RoadGraph) -> None:
    instance = load(name, road_graph, tree_terminals=terminals)
    c, F = instance.truck_cost_per_m, instance.truck_fixed_cost
    groups: dict[str, list[str]] = {}
    for f in instance.farmers:
        groups.setdefault(f.intermediary_id, []).append(f.id)
    groups["everyone"] = [f.id for f in instance.farmers]
    for fids in groups.values():
        edges = {frozenset(e) for fid in fids for e in instance.root_edges[fid]}
        subtree = sum(instance.tree[u][v]["weight"] for u, v in (tuple(e) for e in edges))
        cost = instance.calculate_tree_path(fids).calculate_route_tree_cost()
        assert cost == pytest.approx(F + 2 * c * subtree, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_farmer_distances_are_root_path_weights(name: str, road_graph: RoadGraph) -> None:
    instance = load(name, road_graph, tree_terminals="farmers")
    for f in instance.farmers:
        expected = instance.truck_cost_per_m * path_weight(instance, instance.root_edges[f.id])
        assert instance.dist_to_mill[f.id] == pytest.approx(expected, rel=1e-9, abs=1e-6)
        assert f.dist_to_mill == instance.dist_to_mill[f.id]


def test_default_is_all_and_unchanged(road_graph: RoadGraph) -> None:
    default = load(NAMES[0], road_graph)
    explicit = load(NAMES[0], road_graph, tree_terminals="all")
    assert default.tree_terminals == "all"
    assert default.tree_edges == explicit.tree_edges
    assert default.dist_to_mill == explicit.dist_to_mill
    # "all" still measures every intermediary and keeps their bases in the tree
    assert {t.id for t in default.intermediaries} <= set(default.dist_to_mill)
    assert {t.id for t in default.intermediaries} <= set(default.tree.nodes)


def test_bad_value_rejected(road_graph: RoadGraph) -> None:
    instance = Instance.from_yaml(CASE_STUDY / f"{NAMES[0]}.yaml")
    with pytest.raises(ValueError, match="tree_terminals"):
        instance.set_graph(road_graph, tree_terminals="mill")


def test_setting_survives_graph_cache(road_graph: RoadGraph, tmp_path: Path) -> None:
    instance = load(NAMES[0], road_graph, tree_terminals="farmers")
    instance.save_graph_data(str(tmp_path / "graph.pkl"))
    restored = Instance.from_yaml(CASE_STUDY / f"{NAMES[0]}.yaml")
    assert restored.load_graph_data(str(tmp_path / "graph.pkl"))
    assert restored.tree_terminals == "farmers"
    assert restored.tree_edges == instance.tree_edges
    assert restored.dist_to_mill == instance.dist_to_mill
