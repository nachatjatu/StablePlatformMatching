"""
Tests T1-T5 (protocol Section 4.4) and the comparison table (Section 4.6) for the instances
written by build_instances.py. T1-T5 are checked on the instances before noise (source days and
observed quantities, which every file records). Exits non-zero if a test fails.

Also checks that every quantity is on the 0.1 t grid the routing DP requires (the DP's own test)
and that every instance can be collected by the fleet (14 trucks of 9 t); with --dp it builds the routing tree of a few
instances whose quantities were rounded up and runs the DP on them.

Run from the repo root:  python experiments/case_study/permuted/check_instances.py [--dp]
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_instances as B  # noqa: E402


def cyclic_distance(a: int, b: int) -> int:
    return min(abs(a - b), B.N_DAYS - abs(a - b))


def dp_scale_ok(q: float) -> bool:
    """The routing DP's own test (DynamicTSPSolver._scale_quantity and PrizeMatrix bounds)."""
    from stable_platform_matchings.optimization.solvers.dynamic_solvers import DynamicTSPSolver as D
    scaled = q * D.MULTIPLIER
    rounded = round(scaled)
    return (math.isclose(scaled, rounded, rel_tol=D.REL_TOL, abs_tol=D.ABS_TOL)
            and 1 <= rounded <= round(B.MAX_QUANTITY * D.MULTIPLIER))


def expected_moved_days() -> float:
    """Exact expected number of days with pi(d) != d under the swap walk (dynamic programming)."""
    from functools import lru_cache

    @lru_cache(None)
    def e(d: int) -> float:  # expected moved days among d..14, walk at d
        if d >= B.N_DAYS:
            return 0.0
        return 0.5 * (2 + e(d + 2)) + 0.5 * e(d + 1)

    return e(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp", action="store_true", help="also run the routing DP on a few instances")
    args = parser.parse_args()
    dates, days = B.load_base_days()
    ids, static, colls = B.collections_by_day(days)
    files = sorted(B.OUT_DIR.glob("c*_d*.yaml"))
    insts = {}
    for f in files:
        with f.open() as file:
            inst = yaml.safe_load(file)
        insts[(inst["provenance"]["cycle"], inst["provenance"]["day"])] = inst
    n_expected = (B.N_CYCLES + 1) * B.N_DAYS
    results = {}
    print(f"{len(insts)} instance files (expected {n_expected})")
    results["count"] = len(insts) == n_expected

    # T1: every pi is a bijection of the 14 days, moving each day by at most one on the cycle
    ok = True
    for c in range(B.N_CYCLES + 1):
        for t in ids:
            pi = [insts[(c, d)]["provenance"]["source_day"][t] for d in range(1, B.N_DAYS + 1)]
            ok &= sorted(pi) == list(range(1, B.N_DAYS + 1))
            ok &= all(cyclic_distance(p, d) <= 1 for d, p in enumerate(pi, start=1))
    results["T1 bijection, moves <= 1 day on the 14-day cycle"] = ok

    # T2: per cycle, each observed collection once, and each observed farmer-harvest once
    all_farmers = sorted(f["farmer_id"] for day in days for f in day["farmers"])
    ok = True
    for c in range(B.N_CYCLES + 1):
        used = collections.Counter((t, insts[(c, d)]["provenance"]["source_day"][t])
                                   for d in range(1, B.N_DAYS + 1) for t in ids)
        ok &= set(used) == {(t, d) for t in ids for d in range(1, B.N_DAYS + 1)} and max(used.values()) == 1
        harvested = sorted(f["farmer_id"] for d in range(1, B.N_DAYS + 1) for f in insts[(c, d)]["farmers"])
        ok &= harvested == all_farmers
    results["T2 collections and farmer-harvests used once per cycle"] = ok

    # T3: per cycle and intermediary, the multiset of daily (observed) loads equals the observed one
    def loads(get_q, c=None):
        out = {}
        for t in ids:
            if c is None:
                out[t] = sorted(round(sum(f["quantity"] for f in colls[d][t]["farmers"]), 6) for d in range(B.N_DAYS))
            else:
                out[t] = sorted(round(sum(get_q(insts[(c, d)], f) for f in insts[(c, d)]["farmers"]
                                          if f["intermediary_id"] == t), 6) for d in range(1, B.N_DAYS + 1))
        return out
    obs_loads = loads(None)
    pre_noise_q = lambda inst, f: inst["provenance"]["observed_quantity"][f["farmer_id"]]
    results["T3 load multisets equal the observed ones"] = all(
        loads(pre_noise_q, c) == obs_loads for c in range(B.N_CYCLES + 1))

    # T4: cycle 0 reproduces the observed days (farmers with quantities, intermediaries with routes)
    def canon(inst):  # in file order: entity order matters to the solver
        return ([(f["farmer_id"], f["intermediary_id"], tuple(f["location"]), float(f["quantity"])) for f in inst["farmers"]],
                [(t["intermediary_id"], t["capacity"], tuple(t["location"]), str(t["routes"])) for t in inst["intermediaries"]],
                str(inst["mills"]))
    results["T4 cycle 0 = observed days, in file order"] = all(canon(insts[(0, d)]) == canon(days[d - 1]) for d in range(1, B.N_DAYS + 1))

    # T5: share of an intermediary's days moved
    moved = [insts[(c, d)]["provenance"]["source_day"][t] != d
             for c in range(1, B.N_CYCLES + 1) for d in range(1, B.N_DAYS + 1) for t in ids]
    share, exp = float(np.mean(moved)), expected_moved_days()
    results["T5 share of days moved close to expectation"] = abs(share - exp / B.N_DAYS) < 0.02
    print(f"T5: {share:.1%} of intermediary-days moved; expected {exp:.2f} of {B.N_DAYS} = {exp / B.N_DAYS:.1%}")
    by_day = [np.mean([insts[(c, d)]["provenance"]["source_day"][t] != d
                       for c in range(1, B.N_CYCLES + 1) for t in ids]) for d in range(1, B.N_DAYS + 1)]
    print("    share moved by day: " + " ".join(f"{x:.2f}" for x in by_day))
    se = math.sqrt((exp / B.N_DAYS) * (1 - exp / B.N_DAYS) / (B.N_CYCLES * len(ids)))
    results["T5b every day moved about equally (within 4 s.e.)"] = all(abs(x - exp / B.N_DAYS) < 4 * se for x in by_day)

    # quantities: the DP's grid test, and every instance collectable by the fleet
    qs = [f["quantity"] for i in insts.values() for f in i["farmers"]]
    results["every quantity passes the DP grid test"] = all(dp_scale_ok(q) for q in qs)
    loads_all = [sum(f["quantity"] for f in i["farmers"] if f["intermediary_id"] == t)
                 for i in insts.values() for t in ids]
    def trucks_needed(inst):  # first-fit decreasing into 9 t trucks: an upper bound
        bins = []
        for q in sorted((f["quantity"] for f in inst["farmers"]), reverse=True):
            for k, load in enumerate(bins):
                if load + q <= B.MAX_QUANTITY + 1e-9:
                    bins[k] += q
                    break
            else:
                bins.append(q)
        return len(bins)
    worst = max(insts.values(), key=trucks_needed)
    results["every instance collectable by the 14 trucks"] = trucks_needed(worst) <= len(ids)
    print(f"most trucks needed (first-fit): {trucks_needed(worst)} of {len(ids)} ({worst['instance_id']}, "
          f"{sum(f['quantity'] for f in worst['farmers']):.1f} t)")

    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    # noise checks: quantities within [0.1, 9]; loads over truck capacity
    qs = [f["quantity"] for (c, _), i in insts.items() if c > 0 for f in i["farmers"]]
    print(f"\nquantities after noise in [{min(qs)}, {max(qs)}] t")

    def nt(inst):
        n = collections.Counter()
        for f in inst["farmers"]:
            n[f["intermediary_id"]] += f["quantity"]
        return [n[t] for t in ids]
    over = [(k, x) for k, i in insts.items() for x in nt(i) if x > 9 + 1e-9]
    print(f"intermediary loads above 9 t: {len(over)} of {len(insts) * len(ids)} "
          f"(max {max((x for _, x in over), default=0):.1f} t; cycle 0: {sum(k[0] == 0 for k, _ in over)})")

    # Section 4.6 comparison table (routing cost of the minimum-cost matching needs the VRPs)
    def summary(keys):
        farmers = [len(insts[k]["farmers"]) for k in keys]
        tons = [sum(f["quantity"] for f in insts[k]["farmers"]) for k in keys]
        n = np.array([x for k in keys for x in nt(insts[k])])
        return farmers, tons, n
    print("\nSection 4.6 comparison           observed (14)       permuted (700)")
    obs = summary([(0, d) for d in range(1, B.N_DAYS + 1)])
    per = summary([(c, d) for c in range(1, B.N_CYCLES + 1) for d in range(1, B.N_DAYS + 1)])
    fmt = lambda v: f"{min(v):5.1f} / {np.mean(v):5.1f} / {max(v):5.1f}"
    print(f"farmers per day (min/mean/max)  {fmt(obs[0]):20s} {fmt(per[0])}")
    print(f"tons per day (min/mean/max)     {fmt(obs[1]):20s} {fmt(per[1])}")
    for label, f in [("loads n_t = 0", lambda n: np.mean(n == 0)), ("loads n_t >= 5 t", lambda n: np.mean(n >= 5)),
                     ("mean load n_t (t)", lambda n: n.mean())]:
        a, b = f(obs[2]), f(per[2])
        print(f"{label:32s}{(f'{a:.1%}' if 'share' in label or '=' in label or '>=' in label else f'{a:.2f}'):20s} "
              f"{(f'{b:.1%}' if '=' in label or '>=' in label else f'{b:.2f}')}")
    edges = np.arange(0, 10.5, 1.0)
    h_obs = np.histogram(obs[2][obs[2] > 0], edges)[0] / max(1, (obs[2] > 0).sum())
    h_per = np.histogram(per[2][per[2] > 0], edges)[0] / max(1, (per[2] > 0).sum())
    print("histogram of positive loads (1 t bins, shares):")
    print("  bin  " + " ".join(f"{int(e):>4d}" for e in edges[:-1]))
    print("  obs  " + " ".join(f"{x:4.0%}" for x in h_obs))
    print("  perm " + " ".join(f"{x:4.0%}" for x in h_per))
    print("routing cost of the minimum-cost matching per ton: not computed here (needs the VRP solves)")

    if args.dp:
        results["routing DP runs on instances with rounded-up quantities"] = run_dp(insts)
        print(f"  {'PASS' if results['routing DP runs on instances with rounded-up quantities'] else 'FAIL'}  routing DP")

    sys.exit(0 if all(results.values()) else 1)


def run_dp(insts: dict, n: int = 4) -> bool:
    """Build the tree of the n instances with the most rounded-up quantities and price random prizes."""
    import pickle
    from stable_platform_matchings.domain.instance import Instance
    from stable_platform_matchings.graphs.road_graphs import RoadGraph
    from stable_platform_matchings.optimization.solvers.dynamic_solvers import DynamicTSPSolver

    def n_up(inst):
        p = inst["provenance"]
        return sum(f["quantity"] > p["observed_quantity"][f["farmer_id"]] + 1e-9 for f in inst["farmers"])
    keys = sorted((k for k in insts if k[0] > 0), key=lambda k: -n_up(insts[k]))[:n]
    with open("data/graph_0-14960_00_new.pickle", "rb") as file:
        graph = RoadGraph(pickle.load(file))
    rng = np.random.default_rng(0)
    for k in keys:
        inst = Instance.from_dict(insts[k])
        inst.set_graph(graph)
        solver = DynamicTSPSolver(inst)
        for _ in range(3):
            prizes = {f.id: float(rng.normal(2e6, 1e6)) for f in inst.farmers}
            routes, objs = solver.solve(prizes)
            assert routes and all(r.total_quantity <= inst.truck_capacity_tons + 1e-9 for r in routes)
        print(f"    DP ok on {insts[k]['instance_id']} ({n_up(insts[k])} quantities rounded up)")
    return True


if __name__ == "__main__":
    main()
