"""
Step 1 of the note (facts about the current pipeline) and Section 6 (the two thresholds).

What can be read from the data and from AllDatesInstances/build_all_instances.py; the upstream
notebook that classified stops and grouped them into farmers (LoadGPXData.ipynb) is not in hand,
so the grouping rule is inferred from its output. Writes

    results/daily_instances/step1_pipeline_facts.md   the answers, for Dan
    data/daily_instances/thresholds.json              r (metres) and g (days) used downstream

Thresholds (Section 6):
  r  If the pipeline groups a truck's stops with a distance rule, that distance. The output shows
     one: stops of two different farmers of the same truck are never closer than R_RULE_FLOOR
     metres, while one farmer's stops chain over far longer distances (single linkage at 200 m).
     r is that separation, floored to 10 m. The return-visit estimate of Section 6 is reported too.
  g  The regularity filter has no bound on a single interval (only on the median), so g is the 5th
     percentile of the positive intervals between successive pickups of the same truck at the
     same (current) farmer, in whole days (lower value). G_ALT is reported as a sensitivity:
     the note expected about ten days.

Run from the repository root:  python3 experiments/archive/daily_instances/step1_pipeline_facts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

G_PERCENTILE = 5
G_ALT = 10  # sensitivity only
RETURN_LAG = (10, 18)  # days
R_PERCENTILE = 95


def pct(a, qs=(50, 90, 95, 99, 100)) -> str:
    return ", ".join(f"p{q} {np.percentile(a, q):,.0f}" for q in qs)


def main() -> None:
    df = C.load_pickups()
    df["x"], df["y"] = C.xy_metres(df.lat, df.lon)
    n_farmers = df.old_farmer.nunique()

    # --- the current filters -------------------------------------------------------------
    regular = {f: C.regular(g.time) for f, g in df.groupby("old_farmer")}
    df["regular"] = df.old_farmer.map(regular)
    df["load_ok"] = C.load_ok(df.duration_s)
    kept_farmers = df[df.regular & df.load_ok].old_farmer.nunique()
    single = int((df.groupby("old_farmer").size() == 1).sum())
    n_irregular = sum(not v for v in regular.values())
    tons = C.pickup_tons(df.duration_s)

    # --- the grouping distance -------------------------------------------------------------
    diam = np.array([pdist(g[["x", "y"]].values).max()
                     for _, g in df.groupby("old_farmer") if len(g) > 1])
    sep = []  # nearest stop of another farmer of the same truck
    for _, g in df.groupby("truck"):
        pts, fid = g[["x", "y"]].values, g.old_farmer.values
        k = min(64, len(g))
        dd, ii = cKDTree(pts).query(pts, k=k)
        for row in range(len(g)):
            other = dd[row][fid[ii[row]] != fid[row]]
            if len(other):
                sep.append(other[0])
    sep = np.array(sep)
    r_rule = float(np.floor(sep.min() / 10) * 10)

    # return-visit estimate (Section 6, used only if there were no rule)
    ret = []
    for _, g in df.groupby("truck"):
        g = g.sort_values("time")
        pts, days = g[["x", "y"]].values, g.date.values
        for i in range(len(g)):
            lag = (days - days[i]).astype("timedelta64[D]").astype(int)
            m = (lag >= RETURN_LAG[0]) & (lag <= RETURN_LAG[1])
            if m.any():
                ret.append(np.hypot(*(pts[m] - pts[i]).T).min())
    ret = np.array(ret)

    # --- the interval g -----------------------------------------------------------------------
    gaps = []
    for _, g in df[df.regular & df.load_ok].groupby("old_farmer"):
        d = np.diff(np.sort(g.date.values)).astype("timedelta64[D]").astype(int)
        gaps += list(d)
    gaps = np.array(gaps)
    pos = gaps[gaps > 0]
    g_rule = int(np.percentile(pos, G_PERCENTILE, method="lower"))
    hist = pd.Series(gaps).value_counts().sort_index()

    thresholds = {
        "r_metres": r_rule, "r_source": "pipeline grouping distance (inferred from its output)",
        "r_grid": list(C.R_GRID), "g_days": g_rule,
        "g_source": f"{G_PERCENTILE}th percentile of positive intervals, same truck and current farmer",
        "g_alt_days": G_ALT,
    }
    C.DATA.mkdir(parents=True, exist_ok=True)
    C.THRESHOLDS.write_text(json.dumps(thresholds, indent=1))

    # --- report ----------------------------------------------------------------------------------
    hist_line = ", ".join(f"{int(k)}: {int(v)}" for k, v in hist.items() if k <= 30)
    lines = [
        "# Step 1: facts about the current pipeline",
        "",
        "Source: `AllDatesInstances/gps_data.p` (the classified pickups, grouped into farmers per "
        "truck) and `AllDatesInstances/build_all_instances.py` (the filters, quantities and daily "
        "files). The notebook that classified stops and grouped them (`LoadGPXData.ipynb`) is not "
        "in hand, so its grouping rule is inferred from its output. Counts below are over the whole "
        "year (2020-05-01 .. 2021-04-30).",
        "",
        "## Pickups and current farmers",
        "",
        f"- {len(df):,} classified pickup stops by {df.truck.nunique()} trucks, grouped into "
        f"{n_farmers:,} current farmers ({single} of them with a single stop).",
        f"- After the filters: **{kept_farmers} farmers** (the 579 of the note), "
        f"{int((df.regular & df.load_ok).sum()):,} pickups.",
        "",
        "## Q1. How are a truck's stops grouped into a farmer, and with what distance?",
        "",
        "By location, one truck at a time, with a **chaining (single-linkage) rule at about "
        f"{r_rule:.0f} m**, as far as the output shows:",
        f"- two stops of *different* farmers of the same truck are never closer than "
        f"{sep.min():.1f} m (nearest such stop: {pct(sep, (1, 5, 50))} m);",
        f"- the stops of *one* farmer spread much further: diameter {pct(diam)} m. A farmer with a "
        "diameter of a kilometre or more can only arise from chaining nearby stops.",
        f"- So r = **{r_rule:.0f} m** below (the rule's distance, now as a cap on a place's "
        "diameter). This should be confirmed against the notebook.",
        f"- The return-visit estimate of Section 6 (nearest pickup of the same truck "
        f"{RETURN_LAG[0]}-{RETURN_LAG[1]} days later) is not usable here: {pct(ret, (25, 50, 75, 95))} m. "
        f"Its {R_PERCENTILE}th percentile is {np.percentile(ret, R_PERCENTILE):,.0f} m, because many "
        "pickups have no return visit within that window and the nearest later pickup is another farmer.",
        "",
        "## Q2. What does the regularity filter require, and what interval bounds does it use?",
        "",
        "Applied per current farmer, on all its stops (before the load filter):",
        "- at least two pickups, and the **median of the positive gaps** between consecutive pickup "
        f"days must exceed **{C.MEDIAN_GAP_DAYS} days** (same-day gaps are left out of the median);",
        "- **no bound on a single interval**: a farmer whose median gap passes may have gaps of one day.",
        f"- {n_irregular:,} of {n_farmers:,} current farmers fail it ({single} of them because they "
        "have one stop).",
        "",
        "Then, per stop: stops implying less than "
        f"{C.MIN_LOAD} t (dwell time / 18.6 min per ton) are dropped, longer ones capped at "
        f"{C.MAX_LOAD} t; a farmer's quantity is the mean of its kept stops; each truck's daily total "
        f"is scaled into [{C.MIN_TOTAL}, 8.99] t. The load filter drops {int((~df.load_ok).sum()):,} "
        f"stops ({tons[~df.load_ok].sum():,.1f} t at the uncapped proxy).",
        "",
        "## Q3. Do any labels identify the farmer?",
        "",
        "No. A farmer is `<truck>_<number>`, a number within the truck; the stops carry a position, "
        "a time and a dwell time only. There is nothing to validate against, so validation is the "
        "visual check of Section 8.",
        "",
        "## The interval g",
        "",
        f"Since the filter bounds no single interval, g is the {G_PERCENTILE}th percentile of the "
        "positive intervals between successive pickups of the same truck at the same current farmer: "
        f"**g = {g_rule} day{'s' if g_rule != 1 else ''}**, not the ten days expected. Intervals in days "
        f"(count; 0 = same-day repeat): {hist_line}.",
        "",
        "Short intervals are common: a large mass at 1-3 days, then peaks at 14 and 28 days (the "
        "harvest cycle). The same holds within places of 25 m, so it is not only an artefact of "
        "chaining. With g = 1, *concurrent* in F3 means two trucks at the same place on the same "
        f"day. Step 2 therefore also reports g = {G_ALT} as a sensitivity; the choice is for Dan.",
    ]
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "step1_pipeline_facts.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(thresholds, indent=1))
    print(f"wrote {(C.RESULTS / 'step1_pipeline_facts.md').relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
