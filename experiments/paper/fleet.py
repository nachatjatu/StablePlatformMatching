"""
Does the optimal matching use the fewest trucks?

Every truck has capacity K = 9 t and any matched truck can drive any route, so a set of k trucks can carry the
day's farmers only if k >= ceil(tons / K) (and only if the farmers pack into k loads). The fewest trucks that
can serve the day, k_min, is read from the routing curve the solver stores once per day
(instance.routing_cost_by_truck_count): the solver first finds the cheapest-routing fleet k_cost, then re-solves
for every smaller fleet down to ceil(tons / K) and stops at the first one with no feasible routing. So the
curve's smallest key is k_min and its largest is k_cost.

For each instance (day x scenario) the table compares k_min with the number of trucks in

    opt        y*, the stable optimum the B&B returns
    ref        the max-W_T tie-break of y* (the reference solution of the welfare numbers)
    max_wf     the max-W_F tie-break of y*
    eff        y_eff, the efficient (minimum-cost) matching
    npm, npmc  the two NPM heuristics
    frac       the fractional optimum (fractional variant only; trucks with y_t > 0)

The pipeline-sensitivity runs store only |y*| and the tons, so for them the check is |y*| = ceil(tons / K),
which implies |y*| = k_min (ceil(tons / K) is a lower bound on k_min).

`cost_table` / `cost_summary` compare the two parts of C(y) = sum_{t in y} sigma_t(kappa_cost) + R(|y|):

    fixed      sum of sigma_t(kappa_cost) over the matched trucks; sigma_t = F + 2 x (road travel cost from the
               truck's base to the mill) before the kappa_cost spread, F = 900,000 IDR per truck
    routing    R(|y|), the cost of the collection routes (travel only; F is in the fixed part)

Routing depends only on the number of trucks, so it is the same for every matching with k_min trucks: for y*
and y_eff, and across all scenarios of a day. At kappa_cost = 1 the fixed part splits into F x |y| and the mill
round trips; under the kappa_cost spread sigma_t is no longer F + travel, so the split is shown at kappa_cost = 1 only.
"""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache

import pandas as pd

from . import data

K = 9.0          # truck capacity (t), as in the instances
TOL = 1e-6       # capacity tolerance of Route

# raw result folder (results/<folder>) of each variant; m9 / m10 are the main run on fewer days
RAW = {n: data.BF + f for n, f in {"main": "case_study_v2_mill_main", "m9": "case_study_v2_mill_main",
                                   "m10": "case_study_v2_mill_main", "mill_alt1": "case_study_v2",
                                   "mill_alt2": "case_study_v2_mill_alt", "frac": "case_study_v2_mill_main_frac"}.items()}
RAW.update({n: f for n, _, f in data.RESTRICTED})

SOLUTIONS = {"opt": "y*", "ref": "y*, max-W_T tie-break", "max_wf": "y*, max-W_F tie-break",
             "eff": "y_eff", "npm": "NPM", "npmc": "NPM (capped)", "frac": "fractional optimum"}


def capacity_bound(tons) -> int:
    return max(1, math.ceil((tons - TOL) / K))


@lru_cache(maxsize=None)
def _raw(folder: str) -> pd.DataFrame:
    rows = []
    for path in sorted((data.RES / folder).glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            job = json.load(file)
        inst = job["instance"]
        curve = sorted(int(k) for k in inst["routing_cost_by_truck_count"])
        day = {"instance": inst["name"], "tons": inst["tons"], "F": inst["truck_fixed_cost"],
               "k_cap": capacity_bound(inst["tons"]),
               "k_min": curve[0], "k_cost": curve[-1]}
        for run in job["runs"]:
            row = day | run["scenario"]
            if "frac" in run:                       # fractional variant
                f = run["frac"]
                row["frac"] = len(f["matched"])     # y* itself is the main run's
            else:
                row["opt"] = run["opt"]["n_trucks"]
                for col, key in [("ref", "max_intermediary_welfare"), ("max_wf", "max_farmer_welfare"),
                                 ("eff", "eff")]:
                    if run.get(key):
                        row[col] = run[key]["n_trucks"]
                for col, key in [("npm", "npm"), ("npmc", "npm_capped")]:
                    if run.get(key) and run[key].get("matched") is not None:
                        row[col] = len(run[key]["matched"])
            rows.append(row)
    return pd.DataFrame(rows)


def table(run: data.Run) -> pd.DataFrame:
    """One row per instance of the variant: k_cap, k_min, k_cost and the truck count of each solution."""
    if run.kind == "sens":
        r = run.runs.rename(columns={"n_trucks": "opt"})
        out = r[data.KEY + ["tons", "opt"]].copy()
        out["k_cap"] = out.tons.map(capacity_bound)
        return out
    t = _raw(RAW[run.name])
    return t.merge(run.runs[data.KEY], on=data.KEY).reset_index(drop=True)   # the variant's days and kappas


def summary(runs: list[data.Run]) -> pd.DataFrame:
    """Per variant: instances, days whose cheapest-routing fleet is already ceil(tons / K), and for each solution
    the share of instances that use exactly k_min trucks (with the largest excess over k_min)."""
    out = {}
    for run in runs:
        t = table(run)
        row = {"instances": len(t), "days": t.instance.nunique()}
        if "k_min" in t:
            d = t.groupby("instance").first()
            row["days with k_min = ⌈tons/9⌉"] = f"{(d.k_min == d.k_cap).sum()} / {len(d)}"
            row["days with k_cost = k_min"] = f"{(d.k_cost == d.k_min).sum()} / {len(d)}"
            base = t.k_min
        else:
            base = t.k_cap                          # sensitivity runs: lower bound on k_min
        for col, label in SOLUTIONS.items():
            if col in t and t[col].notna().any():
                s = t[col].dropna()
                ex = s - base[s.index]
                row[f"{label} = k_min"] = f"{(ex == 0).mean():.2%}" + ("" if ex.max() <= 0 else f" (max +{int(ex.max())})")
        out[run.label] = row
    return pd.DataFrame(out)


def cost_table(run: data.Run) -> pd.DataFrame:
    """One row per instance (full runs): the fixed and routing parts of C(y*), and F x |y*| from the day file."""
    r = run.runs
    F = _raw(RAW[run.name]).groupby("instance").F.first()
    t = r[data.KEY + ["V", "trucks_opt", "fixed_cost_opt", "routing_cost_opt", "cost_opt", "routing_cost_eff"]].copy()
    t["F_k"] = t.instance.map(F) * t.trucks_opt
    t["mill"] = t.fixed_cost_opt - t.F_k
    return t


def _q(s: pd.Series, fmt: str) -> str:
    q = s.quantile([0.05, 0.5, 0.95])
    return f"{fmt.format(q[0.5])} [{fmt.format(q[0.05])}, {fmt.format(q[0.95])}]"


def cost_rows(t: pd.DataFrame) -> dict:
    pct, idr, x = "{:.2%}", "{:,.0f}", "{:.2f}"
    k1 = t[t.kappa_cost == 1]
    return {
        "fixed cost, % of V": _q(t.fixed_cost_opt / t.V, pct),
        "routing cost, % of V": _q(t.routing_cost_opt / t.V, pct),
        "routing / fixed": _q(t.routing_cost_opt / t.fixed_cost_opt, x),
        "routing share of C(y*)": _q(t.routing_cost_opt / t.cost_opt, pct),
        "fixed cost per truck (IDR)": _q(t.fixed_cost_opt / t.trucks_opt, idr),
        "routing cost per truck (IDR)": _q(t.routing_cost_opt / t.trucks_opt, idr),
        "κ_cost = 1: F × |y*|, share of C(y*)": _q(k1.F_k / k1.cost_opt, pct),
        "κ_cost = 1: mill round trips, share of C(y*)": _q(k1.mill / k1.cost_opt, pct),
        "κ_cost = 1: routing, share of C(y*)": _q(k1.routing_cost_opt / k1.cost_opt, pct),
        "max |R(y*) − R(y_eff)| (IDR)": f"{(t.routing_cost_opt - t.routing_cost_eff).abs().max():,.0f}",
    }


def cost_summary(runs: list[data.Run]) -> pd.DataFrame:
    """Per full variant: median [P5, P95] over instances of each cost comparison."""
    return pd.DataFrame({run.label: cost_rows(cost_table(run)) for run in runs if run.kind == "full"})


def cost_by_kappa(run: data.Run) -> pd.DataFrame:
    """The same rows by kappa_cost (the spread moves the fixed part, not the routing part)."""
    t = cost_table(run)
    rows = {f"κ_cost = {c:g}": cost_rows(g) for c, g in t.groupby("kappa_cost")}
    out = pd.DataFrame(rows)
    return out.drop(index=[i for i in out.index if i.startswith("κ_cost = 1") or i.startswith("max")])
