"""
Step 3 of the note (days): what to send to Dan.

  - the exact number of eligible days for m = 8..12, and how many the two-truck condition removes;
  - one row per instance at m = 8: date, block, trucks covered, trucks collecting, farmers, tons;
  - the coverage chart with trucks numbered (static.json numbers), not named.

Reads the instances of build_instances.py (default: the main farmers, r and g of Step 1) and
data/anon_routes/daily_coverage.csv. Writes results/daily_instances/step3_days.md,
step3_instances.csv and step3_coverage.png.

Run from the repository root:  python3 experiments/archive/daily_instances/step3_days.py [--r R] [--g G]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def coverage_chart(cov: pd.DataFrame, numbers: dict, instance_days: set, path: Path) -> None:
    per_day = cov[cov.complete].groupby("date").size().reindex(sorted(cov.date.unique()), fill_value=0)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    ax = axes[0]
    colors = ["#257de0" if d in instance_days else "#b9c6d6" for d in per_day.index]
    ax.bar(per_day.index, per_day.values, width=1.0, color=colors, lw=0)
    for m in C.M_LEVELS:
        ax.axhline(m, color="0.35", lw=0.7, ls="--", zorder=3)
        ax.text(per_day.index[-1] + pd.Timedelta(days=3), m, f"m = {m}", va="center", fontsize=8, color="0.35")
    ax.set_ylabel("trucks with complete coverage")
    ax.set_ylim(0, 14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("dark bars: instance days (m = 8 and at least two trucks collecting)", fontsize=8, loc="left")

    grid = cov.pivot(index="truck", columns="date", values="complete").astype(int)
    grid.index = [numbers[t] for t in grid.index]
    grid = grid.sort_index()
    x = mdates.date2num(grid.columns)
    ax = axes[1]
    ax.imshow(grid.values, aspect="auto", cmap="Greys", interpolation="nearest",
              extent=(x[0] - 0.5, x[-1] + 0.5, len(grid) - 0.5, -0.5), vmin=0, vmax=1.3)
    ax.set_yticks(range(len(grid)), [f"truck {n}" for n in grid.index], fontsize=7)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.suptitle("Complete GPS coverage per truck and day (at least 130 of 144 ten-minute slots)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    th = C.load_thresholds()
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, default=th["r_metres"])
    ap.add_argument("--g", type=int, default=th["g_days"])
    ap.add_argument("--undetermined-as-one", action="store_true")
    args = ap.parse_args()
    fdir = C.farmers_dir(args.r, args.g, args.undetermined_as_one)
    inst_dir = C.DATA / f"instances_{fdir.name}_m{C.M_RUNS}"
    table = pd.read_csv(inst_dir / "instances.csv", parse_dates=["date"])

    cov = C.complete_coverage()
    numbers = {t["id"]: t["number"] for t in C.load_static()["trucks"]}
    covered_by_day = cov[cov.complete].groupby("date").truck.apply(set)

    # collecting trucks per day, for every level m (same farmers, kept pickups)
    pk = C.load_pickups().merge(pd.read_csv(fdir / "pickups.csv.gz")[["pickup", "kept"]], on="pickup")
    pk = pk[pk.kept]
    collecting = pk.groupby("date").truck.apply(set)
    levels = []
    for m in C.M_LEVELS:
        days = [d for d, ts in covered_by_day.items() if len(ts) >= m]
        n_inst = sum(len(collecting.get(d, set()) & covered_by_day[d]) >= 2 for d in days)
        levels.append({"m": m, "eligible": len(days), "removed": len(days) - n_inst, "instances": n_inst})
    levels = pd.DataFrame(levels)

    # pickups of trucks without complete coverage are not observed in any instance
    cov_set = C.covered_set(cov)
    on_covered = [(t, d) in cov_set for t, d in zip(pk.truck, pk.date, strict=False)]
    tons = C.pickup_tons(pk.duration_s)
    inst_days = set(table.date[table.instance])
    in_inst = pk.date.isin(inst_days) & pd.Series(on_covered, index=pk.index)

    inst = table[table.instance].copy()
    inst["date"] = inst.date.dt.date
    out_cols = ["date", "block", "trucks_covered", "trucks_collecting", "farmers", "tons"]
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    inst[out_cols].to_csv(C.RESULTS / "step3_instances.csv", index=False)
    coverage_chart(cov, numbers, inst_days, C.RESULTS / "step3_coverage.png")

    blocks = inst.groupby("block").agg(first=("date", "min"), last=("date", "max"), days=("date", "size"))
    lines = [
        "# Step 3: days", "",
        f"Complete coverage: at least 90% of the 144 ten-minute slots of the day (130), from "
        f"`data/anon_routes/daily_coverage.csv` (2020-05-01 .. 2021-04-30; no pings in November 2020 "
        f"or 18-31 January 2021). Farmers: `{fdir.name}` (r = {args.r:g} m, g = {args.g} day(s)). "
        "A truck collects on a day if it has a kept pickup that day.", "",
        "## Eligible days", "",
        "| m | eligible days | removed (fewer than two trucks collecting) | instances |",
        "|---|---|---|---|",
    ] + [f"| {r.m} | {r.eligible} | {r.removed} | {r.instances} |" for r in levels.itertuples()] + [
        "",
        f"At m = {C.M_RUNS}: {len(inst)} instances in {len(blocks)} blocks (maximal runs of consecutive "
        f"eligible days; lengths {blocks.days.min()}-{blocks.days.max()}, median {blocks.days.median():g}). "
        f"They contain {int(in_inst.sum()):,} of the year's {len(pk):,} kept pickups "
        f"({tons[in_inst.to_numpy()].sum():,.0f} of {tons.sum():,.0f} t at the uncapped proxy); "
        f"{int((~pd.Series(on_covered)).sum()):,} kept pickups fall on a day without complete coverage "
        "of their truck.", "",
        "## Blocks", "",
        "| block | first day | last day | days |", "|---|---|---|---|",
    ] + [f"| {b} | {r.first} | {r.last} | {r.days} |" for b, r in blocks.iterrows()] + [
        "",
        "## Instances at m = 8", "",
        "Tons are after the daily rescaling of each truck into [2, 9] t. The full list is "
        "`step3_instances.csv`.", "",
        "| date | block | trucks covered | trucks collecting | farmers | tons |",
        "|---|---|---|---|---|---|",
    ] + [f"| {r.date} | {r.block} | {r.trucks_covered} | {r.trucks_collecting} | {r.farmers} | {r.tons:.1f} |"
         for r in inst.itertuples()] + [
        "",
        "## Coverage chart", "",
        "`step3_coverage.png`: trucks numbered 1-14 (the same numbers as in the Step 2 validation maps).",
    ]
    (C.RESULTS / "step3_days.md").write_text("\n".join(lines) + "\n")
    print(levels.to_string(index=False))
    print(f"wrote {(C.RESULTS / 'step3_days.md').relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
