"""
Regression tests for road-graph preprocessing.

1. Disconnected road fragments are joined to the main network at their closest node
   pair, by a link as long as the straight-line distance (no zero-length shortcuts).
2. The routing tree of every daily instance is identical across Python hash seeds
   (graph node ids mix int and str, so set iteration order varies between processes).

Both need the road graph and instances in data/, and are skipped without them.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_0-14960_00_new.pickle"
INSTANCES_PATH = REPO_ROOT / "data" / "case_study_instances_v13"

pytestmark = pytest.mark.skipif(
    not GRAPH_PATH.is_file() or not INSTANCES_PATH.is_dir(),
    reason="road graph / instance data not available",
)

# prints a fingerprint of every daily instance's routing tree
FINGERPRINT_SCRIPT = r"""
import hashlib, json, pickle, sys
from pathlib import Path
from stable_platform_matchings.domain.instance import Instance
from stable_platform_matchings.graphs.road_graphs import RoadGraph

graph_path, instances_path = Path(sys.argv[1]), Path(sys.argv[2])
with graph_path.open("rb") as file:
    road_graph = RoadGraph(pickle.load(file))
paths = sorted(
    p for p in instances_path.iterdir()
    if p.suffix in {".yaml", ".yml"} and not p.name.startswith("aggregate")
)
out = {}
for path in paths:
    instance = Instance.from_yaml(path)
    instance.set_graph(road_graph)
    edges = [(str(u), str(v), round(instance.tree[u][v]["weight"], 6)) for u, v in instance.tree_edges]
    dists = {k: round(v, 6) for k, v in sorted(instance.dist_to_mill.items())}
    out[path.name] = hashlib.sha256(json.dumps([edges, dists]).encode()).hexdigest()
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def road_graph():
    from stable_platform_matchings.graphs.road_graphs import RoadGraph

    with GRAPH_PATH.open("rb") as file:
        return RoadGraph(pickle.load(file))


def test_fragments_joined_at_closest_pair(road_graph):
    graph = road_graph.graph
    undirected = graph.to_undirected()
    components = sorted(nx.connected_components(undirected), key=len, reverse=True)
    main = components[0]

    connectors = [
        (u, v, data)
        for u, v, data in road_graph.undirected_graph.edges(data=True)
        if data.get("connector")
    ]
    assert len(connectors) == len(components) - 1

    xy = {node: (graph.nodes[node]["x"], graph.nodes[node]["y"]) for node in graph.nodes}
    for u, v, data in connectors:
        main_node, fragment_node = (u, v) if u in main else (v, u)
        assert main_node in main and fragment_node not in main
        fragment = next(c for c in components if fragment_node in c)
        closest = min(math.dist(xy[a], xy[b]) for a in fragment for b in main)

        assert data["length"] == pytest.approx(math.dist(xy[main_node], xy[fragment_node]))
        assert data["length"] == pytest.approx(closest)
        assert data["surface"] == "dirt"
        assert data["weight"] == pytest.approx(road_graph.DIRT_FACTOR * data["length"])


def test_tree_independent_of_hash_seed():
    fingerprints = []
    for seed in ("0", "1", "12345"):
        result = subprocess.run(
            [sys.executable, "-c", FINGERPRINT_SCRIPT, str(GRAPH_PATH), str(INSTANCES_PATH)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        )
        fingerprints.append(json.loads(result.stdout.strip().splitlines()[-1]))

    assert len(fingerprints[0]) == len(list(INSTANCES_PATH.glob("*.yaml")))  # 125 v1.3 days
    for other in fingerprints[1:]:
        assert other == fingerprints[0]
