"""
Step 2 of the note: farmers from the stops of all trucks together (F1-F3), and the report of
Section 8.

F1  Places. All classified pickup stops of the year, pooled over trucks, are grouped by location
    with complete linkage cut at r, so no two stops of a place are more than r apart. (Exact and
    fast: a complete-linkage cluster of diameter <= r lies inside one connected component of the
    "within r" graph, so linkage runs per component.)
F2  Regularity per place: the existing filter (common.regular: median positive gap between pickup
    days > 4) on the pooled stops of the place; then the existing load filter per stop (< 0.33 t
    dropped). A place that fails, or keeps no stop, has no farmer.
F3  One farmer or several, for a place whose kept pickups come from two or more trucks. For a pair
    of trucks (a, b), only the kept pickups on days when both a and b have complete coverage count:
      concurrent    some pickup of a and some pickup of b are less than g days apart;
      alternating   not concurrent, and both have at least two pickups in their common period
                    (from the later of the two first pickups to the earlier of the two last ones);
      undetermined  otherwise (no overlap in time, or too few pickups in it).
    Alternating pairs are one farmer with both intermediaries; concurrent and undetermined pairs
    are two farmers (one per truck), as now. Places with three or more trucks: trucks are taken in
    order of their first kept pickup; each joins the first farmer formed so far whose trucks are
    all alternating with it, otherwise it starts a new farmer.
    (Pairs closer than g within one truck, such as same-day repeat pickups, are that truck's own
    pickups and do not enter the test.)

A farmer's network membership (Section 7): farmer f is in H_t if t collected from f on a day on
which t had complete coverage.

Writes, for every r in {r of Step 1} + R_GRID and g in {g, g_alt}:
    data/daily_instances/farmers_r<r>_g<g>/pickups.csv.gz   pickup -> place, farmer, filter flags
    data/daily_instances/farmers_r<r>_g<g>/farmers.csv      one row per farmer
    data/daily_instances/farmers_r<r>_g<g>/places.csv       one row per place
and results/daily_instances/step2_farmers.md (Section 8), step2_farmers.csv (the same numbers),
and validation maps for the main r and g (30 alternating and 30 concurrent places at random).

Run from the repository root:  python3 experiments/archive/daily_instances/step2_farmers.py
"""

from __future__ import annotations

import pickle
import string
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

N_VALIDATION = 30
VALIDATION_SEED = 20261206
GRAPH = C.REPO / "data" / "graph_0-14960_00_new.pickle"


# ------------------------------------------------------------------------------- F1: places
def places(xy: np.ndarray, r: float) -> np.ndarray:
    """Complete-linkage clusters of diameter <= r, numbered in order of their first point."""
    n = len(xy)
    pairs = cKDTree(xy).query_pairs(r, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    label = np.empty(n, dtype=np.int64)
    for c in np.unique(comp):
        idx = np.flatnonzero(comp == c)
        if len(idx) == 1:
            label[idx] = 0
            continue
        label[idx] = fcluster(linkage(xy[idx], "complete"), t=r, criterion="distance")
    # renumber (component, cluster) pairs by first appearance
    key = pd.Series(list(zip(comp, label, strict=False)))
    return pd.factorize(key)[0]


# ---------------------------------------------------------------------------- F3: classification
def classify_pair(a: pd.DataFrame, b: pd.DataFrame, both_covered: set, g: int) -> str:
    """a, b: kept pickups (with `date`) of two trucks at one place."""
    da = np.sort(np.array([d for d in a.date if d in both_covered], dtype="datetime64[D]"))
    db = np.sort(np.array([d for d in b.date if d in both_covered], dtype="datetime64[D]"))
    if len(da) and len(db):
        diff = np.abs(da[:, None] - db[None, :]).astype(int)
        if (diff < g).any():
            return "concurrent"
        lo, hi = max(da[0], db[0]), min(da[-1], db[-1])
        if lo <= hi and ((da >= lo) & (da <= hi)).sum() >= 2 and ((db >= lo) & (db <= hi)).sum() >= 2:
            return "alternating"
    return "undetermined"


def farmers_at_place(kept: pd.DataFrame, covered_days: dict, g: int, merge_undetermined: bool):
    """Group the trucks of one place into farmers. Returns (groups, pair classes)."""
    trucks = list(kept.groupby("truck").date.min().sort_values(kind="stable").index)
    by_truck = {t: kept[kept.truck == t] for t in trucks}
    pair = {}
    for i, a in enumerate(trucks):
        for b in trucks[i + 1:]:
            both = covered_days[a] & covered_days[b]
            pair[a, b] = pair[b, a] = classify_pair(by_truck[a], by_truck[b], both, g)
    joins = {"alternating", "undetermined"} if merge_undetermined else {"alternating"}
    groups: list[list[str]] = []
    for t in trucks:
        for grp in groups:
            if all(pair[t, u] in joins for u in grp):
                grp.append(t)
                break
        else:
            groups.append([t])
    return groups, {(a, b): c for (a, b), c in pair.items() if trucks.index(a) < trucks.index(b)}


# ------------------------------------------------------------------------------------- one run
def run(df: pd.DataFrame, xy: np.ndarray, r: float, g: int, covered: set, covered_days: dict,
        merge_undetermined: bool = False):
    df = df.copy()
    df["place"] = places(xy, r)
    place_regular = {p: C.regular(s.time) for p, s in df.groupby("place")}
    df["regular_place"] = df.place.map(place_regular)
    pt_regular = {k: C.regular(s.time) for k, s in df.groupby(["place", "truck"])}
    df["regular_place_truck"] = [pt_regular[k] for k in zip(df.place, df.truck, strict=False)]
    df["regular_old_farmer"] = df.old_farmer.map({f: C.regular(s.time) for f, s in df.groupby("old_farmer")})
    df["load_ok"] = C.load_ok(df.duration_s)
    df["kept"] = df.regular_place & df.load_ok
    df["farmer"] = ""

    place_rows, farmer_rows, pair_rows = [], [], []
    for p, s in df.groupby("place"):
        k = s[s.kept]
        trucks = sorted(s.truck.unique())
        row = {"place": p, "n_stops": len(s), "n_trucks_all": len(trucks),
               "regular": place_regular[p], "n_kept": len(k), "n_trucks": k.truck.nunique(),
               "lat": float(np.median(s.lat)), "lon": float(np.median(s.lon)), "class": ""}
        if k.empty:
            row["n_farmers"] = 0
            place_rows.append(row)
            continue
        if k.truck.nunique() == 1:
            groups, pairs = [[k.truck.iloc[0]]], {}
        else:
            groups, pairs = farmers_at_place(k, covered_days, g, merge_undetermined)
            classes = sorted(set(pairs.values()))
            row["class"] = classes[0] if len(classes) == 1 else "mixed"
            for (a, b), c in pairs.items():
                pair_rows.append({"place": p, "a": a, "b": b, "class": c,
                                  "n_trucks": k.truck.nunique()})
        row["n_farmers"] = len(groups)
        place_rows.append(row)
        for j, grp in enumerate(groups):
            fid = f"P{p:05d}" + ("" if len(groups) == 1 else string.ascii_lowercase[j])
            idx = k.index[k.truck.isin(grp)]
            df.loc[idx, "farmer"] = fid
            f = df.loc[idx]
            networks = sorted({t for t, d in zip(f.truck, f.date, strict=False) if (t, d) in covered})
            q_mean = float(C.pickup_tons(f.duration_s).mean())
            farmer_rows.append({
                "farmer": fid, "place": p, "trucks": ";".join(sorted(grp)),
                "networks": ";".join(networks), "n_networks": len(networks),
                "lat": float(np.median(f.lat)), "lon": float(np.median(f.lon)),
                "n_pickups": len(f), "q_mean": q_mean, "tons_year": q_mean * len(f),
                "first": f.date.min().date().isoformat(), "last": f.date.max().date().isoformat(),
            })
    return df, pd.DataFrame(place_rows), pd.DataFrame(farmer_rows), pd.DataFrame(pair_rows)


def summarize(r, g, df, pl, fa, pa, n_current, merge_undetermined=False) -> dict:
    two = pl[pl.n_trucks == 2]
    tons = C.pickup_tons(df.duration_s)
    lo = df.load_ok
    out = {
        "r_m": r, "g_days": g, "undetermined_as_one": merge_undetermined,
        "places": len(pl), "places_with_farmer": int((pl.n_farmers > 0).sum()),
        "farmers": len(fa), "current_farmers": n_current,
        "places_2_trucks": len(two),
        "alternating": int((two["class"] == "alternating").sum()),
        "concurrent": int((two["class"] == "concurrent").sum()),
        "undetermined": int((two["class"] == "undetermined").sum()),
        "places_3plus_trucks": int((pl.n_trucks >= 3).sum()),
        "share_farmers_multi": float((fa.n_networks > 1).mean()),
        "share_tons_multi": float(fa.tons_year[fa.n_networks > 1].sum() / fa.tons_year.sum()),
        "pickups_kept": int(df.kept.sum()), "tons_kept": float(tons[df.kept].sum()),
    }
    for name, col in [("per_current_farmer", "regular_old_farmer"),
                      ("per_place_truck", "regular_place_truck"), ("per_place", "regular_place")]:
        removed = lo & ~df[col]
        out[f"removed_{name}_pickups"] = int(removed.sum())
        out[f"removed_{name}_tons"] = float(tons[removed].sum())
    out["removed_load_filter_pickups"] = int((~lo).sum())
    if len(pa):
        p3 = pa[pa.n_trucks >= 3]["class"].value_counts()
        for c in ("alternating", "concurrent", "undetermined"):
            out[f"pairs_3plus_{c}"] = int(p3.get(c, 0))
    return out


# --------------------------------------------------------------------------------- validation
def road_segments():
    with open(GRAPH, "rb") as fh:
        graph = pickle.load(fh)
    lon = {n: d["lon"] for n, d in graph.nodes(data=True) if "lon" in d}
    lat = {n: d["lat"] for n, d in graph.nodes(data=True) if "lat" in d}
    seg = np.array([(lon[u], lat[u], lon[v], lat[v]) for u, v in graph.edges() if u in lon and v in lon])
    x0, y0 = C.xy_metres(seg[:, 1], seg[:, 0])
    x1, y1 = C.xy_metres(seg[:, 3], seg[:, 2])
    return np.c_[x0, y0, x1, y1]


def validation_maps(df, xy, pl, cls, path, numbers, roads, halfwidth=300.0):
    cand = pl[(pl.n_trucks == 2) & (pl["class"] == cls)].place.to_numpy()
    rng = np.random.default_rng(VALIDATION_SEED)
    pick = np.sort(rng.choice(cand, size=min(N_VALIDATION, len(cand)), replace=False)) if len(cand) else []
    ncol = 6
    nrow = max(1, int(np.ceil(len(pick) / ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow), squeeze=False)
    colors = ["#2a78d6", "#e8730c"]
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, p in zip(axes.flat, pick, strict=False):
        sel = (df.place == p).to_numpy()
        cx, cy = np.median(xy[sel], axis=0)
        near = (np.abs(xy[:, 0] - cx) < halfwidth) & (np.abs(xy[:, 1] - cy) < halfwidth) & ~sel
        box = ((np.minimum(roads[:, 0], roads[:, 2]) < cx + halfwidth) & (np.maximum(roads[:, 0], roads[:, 2]) > cx - halfwidth)
               & (np.minimum(roads[:, 1], roads[:, 3]) < cy + halfwidth) & (np.maximum(roads[:, 1], roads[:, 3]) > cy - halfwidth))
        for s in roads[box]:
            ax.plot([s[0] - cx, s[2] - cx], [s[1] - cy, s[3] - cy], color="0.8", lw=0.8, zorder=1)
        ax.scatter(xy[near, 0] - cx, xy[near, 1] - cy, s=4, color="0.6", zorder=2)
        k = df[sel & df.kept.to_numpy()]
        for j, t in enumerate(sorted(k.truck.unique())):
            m = (df.place == p).to_numpy() & (df.truck == t).to_numpy()
            ax.scatter(xy[m, 0] - cx, xy[m, 1] - cy, s=14, color=colors[j % 2], zorder=3,
                       edgecolor="white", linewidth=0.4, label=f"truck {numbers[t]} ({m.sum()})")
        ax.set_xlim(-halfwidth, halfwidth)
        ax.set_ylim(-halfwidth, halfwidth)
        ax.set_aspect("equal")
        ax.set_axis_on()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"place {p}", fontsize=8)
        ax.legend(fontsize=6, loc="lower left", frameon=False, handletextpad=0.2)
    fig.suptitle(f"{cls} places (two trucks), {len(pick)} of {len(cand)} at random; "
                 f"window {2 * halfwidth:.0f} m, grey: other stops and roads", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return len(pick), len(cand)


# --------------------------------------------------------------------------------------- main
def main() -> None:
    th = C.load_thresholds()
    r_main, g_main, g_alt = th["r_metres"], th["g_days"], th["g_alt_days"]
    static = C.load_static()
    numbers = {t["id"]: t["number"] for t in static["trucks"]}
    df = C.load_pickups()
    x, y = C.xy_metres(df.lat, df.lon)
    xy = np.c_[x, y]
    cov = C.complete_coverage()
    covered = C.covered_set(cov)
    covered_days = {t: set(s.date[s.complete]) for t, s in cov.groupby("truck")}
    n_current = df[df.old_farmer.map({f: C.regular(s.time) for f, s in df.groupby("old_farmer")})
                   & C.load_ok(df.duration_s)].old_farmer.nunique()

    rows = []
    runs = [(r_main, g_main, False), (r_main, g_alt, False)]
    runs += [(r, gg, False) for r in C.R_GRID for gg in (g_main, g_alt)]
    runs += [(r_main, g_main, True)]  # Step 6 robustness: undetermined places as one farmer
    main_out = None
    for r, g, merge in runs:
        out_df, pl, fa, pa = run(df, xy, r, g, covered, covered_days, merge)
        d = C.farmers_dir(r, g, merge)
        d.mkdir(parents=True, exist_ok=True)
        out_df[["pickup", "truck", "old_farmer", "place", "farmer", "regular_old_farmer",
                "regular_place_truck", "regular_place", "load_ok", "kept"]].to_csv(d / "pickups.csv.gz", index=False)
        fa.to_csv(d / "farmers.csv", index=False)
        pl.to_csv(d / "places.csv", index=False)
        pa.to_csv(d / "pairs.csv", index=False)
        rows.append(summarize(r, g, out_df, pl, fa, pa, n_current, merge))
        print(f"r = {r:g} m, g = {g} d{', undetermined as one' if merge else ''}: "
              f"{len(pl)} places, {len(fa)} farmers, "
              f"{(fa.n_networks > 1).sum()} with two or more intermediaries")
        if (r, g, merge) == (r_main, g_main, False):
            main_out = (out_df, pl)
    table = pd.DataFrame(rows)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.RESULTS / "step2_farmers.csv", index=False)

    roads = road_segments()
    val = {}
    for cls in ("alternating", "concurrent"):
        path = C.RESULTS / f"step2_validation_{cls}.png"
        val[cls] = validation_maps(main_out[0], xy, main_out[1], cls, path, numbers, roads)
    write_report(table, r_main, g_main, g_alt, val)


def _n(v) -> str:
    return "0" if v is None or v != v else f"{int(v)}"


class _Row(dict):
    """A summary row with attribute access (keeps ints as ints, unlike DataFrame.iterrows)."""

    def __getattr__(self, name):
        return self[name]


def write_report(t: pd.DataFrame, r_main, g_main, g_alt, val) -> None:
    def fmt_r(r):
        return f"{r:g} m" + (" (pipeline)" if r == r_main else "")

    plain = t[~t.undetermined_as_one]
    main = plain[plain.g_days == g_main].sort_values("r_m")
    alt = plain[plain.g_days == g_alt].sort_values("r_m")
    merged = t[t.undetermined_as_one]

    def block(sub, title, undetermined="two farmers"):
        cols = [fmt_r(r) for r in sub.r_m]
        records = [_Row(rec) for rec in sub.to_dict("records")]

        def line(label, f):
            return f"| {label} | " + " | ".join(f(row) for row in records) + " |"
        return [
            f"### {title}", "",
            "| | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
            line("places (all stops)", lambda x: f"{x.places:,}"),
            line("places with a farmer (after F2)", lambda x: f"{x.places_with_farmer:,}"),
            line("farmers (current definition: 579)", lambda x: f"{x.farmers:,}"),
            line("places visited by two trucks", lambda x: f"{x.places_2_trucks}"),
            line("&nbsp;&nbsp; alternating (one farmer)", lambda x: f"{x.alternating}"),
            line("&nbsp;&nbsp; concurrent (two farmers)", lambda x: f"{x.concurrent}"),
            line(f"&nbsp;&nbsp; undetermined ({undetermined})", lambda x: f"{x.undetermined}"),
            line("places visited by three or more trucks", lambda x: f"{x.places_3plus_trucks}"),
            line("&nbsp;&nbsp; their pairs: alt. / conc. / undet.",
                 lambda x: f"{_n(x.get('pairs_3plus_alternating'))} / {_n(x.get('pairs_3plus_concurrent'))} / "
                           f"{_n(x.get('pairs_3plus_undetermined'))}"),
            line("share of farmers with > 1 intermediary", lambda x: f"{x.share_farmers_multi:.1%}"),
            line("share of yearly tons with > 1 intermediary", lambda x: f"{x.share_tons_multi:.1%}"),
            line("regularity filter removes, per current farmer (today)",
                 lambda x: f"{x.removed_per_current_farmer_pickups:,} ({x.removed_per_current_farmer_tons:,.0f} t)"),
            line("&nbsp;&nbsp; per truck at a place",
                 lambda x: f"{x.removed_per_place_truck_pickups:,} ({x.removed_per_place_truck_tons:,.0f} t)"),
            line("&nbsp;&nbsp; per place (F2)",
                 lambda x: f"{x.removed_per_place_pickups:,} ({x.removed_per_place_tons:,.0f} t)"),
            line("pickups kept (tons)", lambda x: f"{x.pickups_kept:,} ({x.tons_kept:,.0f} t)"),
            "",
        ]

    n_load = int(t.removed_load_filter_pickups.iloc[0])
    lines = [
        "# Step 2: farmers (report of Section 8)", "",
        f"Rules F1-F3 as in the note (details in `experiments/archive/daily_instances/step2_farmers.py`). "
        f"r = {r_main:g} m is the pipeline's grouping distance (Step 1); g = {g_main} day(s) by the "
        f"Section 6 rule, with g = {g_alt} days as a sensitivity. Tons are the existing proxy "
        f"(dwell time / 18.6 min, capped at 4.5 t per pickup), before the daily rescaling. "
        f"The load filter (independent of r) drops {n_load:,} stops in every column.", "",
        "Rows 1-4 of Section 8 are the blocks below; the share with more than one intermediary uses "
        "the networks of Section 7 (a farmer is in H_t if t collected from him on a day on which t "
        "had complete coverage).", "",
    ]
    lines += block(main, f"Main: g = {g_main} day(s)")
    lines += block(alt, f"Sensitivity: g = {g_alt} days")
    lines += block(merged, f"Robustness (Step 6): undetermined places as one farmer, g = {g_main}",
                   undetermined="one farmer")
    lines += [
        "## Validation", "",
        "No stop carries a label that identifies the farmer (Step 1), so places were drawn at random "
        f"(seed {VALIDATION_SEED}) for a visual check, at r = {r_main:g} m and g = {g_main}:",
        f"- `step2_validation_alternating.png`: {val['alternating'][0]} of {val['alternating'][1]} "
        "alternating places;",
        f"- `step2_validation_concurrent.png`: {val['concurrent'][0]} of {val['concurrent'][1]} "
        "concurrent places.",
        "Each panel is 600 m across, centred on the place; coloured points are the place's stops by "
        "truck (numbered as in the coverage chart), grey points other stops, grey lines roads.", "",
    ]
    (C.RESULTS / "step2_farmers.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {(C.RESULTS / 'step2_farmers.md').relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
