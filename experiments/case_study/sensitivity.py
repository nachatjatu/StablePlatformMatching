"""Sensitivity of platform profit to the instance pipeline: the slice kappa_dev = kappa_cost = 1,
eps_bar = 1..9 (run_case_study.py --kappa1) on the chosen v2 instances and on each variant.

For each instance set (a results directory; the chosen set may be the full 144-scenario run, only
its kappa = 1 slice is read):
    profit by eps_bar     sum over the days of Pi* (Rp) and its mean per day; share of days with Pi* > 1e-7 V
    loss at eps_bar = 9   -sum Pi* at eps_bar = 9 when negative
    premium needed        the mean platform profit at eps_bar = 9 (mean over days of Pi*; the premium
                          needed is its negative), in Rp per day, also per ton and as a share of V
    break-even premium    (secondary) sum of max(0, -Pi*) / sum of tons: what a per-ton price premium
                          would need to be for no day to lose money
    utilization           status quo: mean n_t / K over truck-days with farmers; platform: tons /
                          (trucks matched x K) in the optimal solution, mean over days

    python experiments/case_study/sensitivity.py NAME=RESULTS_DIR [NAME=RESULTS_DIR ...] [--out CSV]
    e.g. python experiments/case_study/sensitivity.py chosen=results/case_study_v2 \
             rate=results/sens_v2_rate hinge=results/sens_v2_hinge nolandcover=results/sens_v2_nolandcover \
             q080=results/sens_v2_q080 q090=results/sens_v2_q090 q110=results/sens_v2_q110
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

K = 9.0  # truck capacity (t), as in the instances
PROFIT_TOL = 1e-7  # a day is profitable when Pi* > PROFIT_TOL * V (V = the day's fruit value)


def rows(name: str, results: Path) -> list[dict]:
    out = []
    if not any(results.glob("*.json.gz")):
        raise SystemExit(f"{name}: no result files in {results}")
    for path in sorted(results.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            job = json.load(f)
        inst = job["instance"]
        n = [v for v in inst["n"].values() if v > 0]
        for r in job["runs"]:
            s = r["scenario"]
            if s["kappa_dev"] != 1.0 or s["kappa_cost"] != 1.0:
                continue
            opt = r["opt"]
            matched = opt.get("matched") or []
            out.append({"set": name, "day": inst["name"], "eps_bar": s["eps_bar"], "status": r["status"],
                        "profit": opt["profit"], "tons": inst["tons"], "p": inst["price_per_ton"],
                        "fruit_value": inst["fruit_value"], "n_trucks": len(matched),
                        "util_sq": float(np.mean(n)) / K if n else np.nan,
                        "util_platform": inst["tons"] / (len(matched) * K) if matched else np.nan,
                        "variant": job["constants"].get("variant")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", help="NAME=RESULTS_DIR")
    ap.add_argument("--out", type=Path, default=Path("results/sensitivity_kappa1.csv"))
    args = ap.parse_args()
    R = pd.DataFrame([r for kv in args.sets for r in rows(*(lambda k, v: (k, Path(v)))(*kv.split("=", 1)))])
    R["premium_rp_t"] = np.maximum(0.0, -R.profit) / R.tons
    R["premium_share_p"] = R.premium_rp_t / R.p
    # profitable = Pi* above 1e-7 V: the solver returns Pi* ~ 1e-8 Rp (1e-16 V) on break-even days
    R["profitable"] = R.profit > PROFIT_TOL * R.fruit_value
    R.to_csv(args.out, index=False)
    order = [kv.split("=", 1)[0] for kv in args.sets]
    g = R.groupby(["set", "eps_bar"])
    days = g.day.nunique().unstack()
    print("days solved per (set, eps_bar):", sorted(set(days.to_numpy().ravel().tolist())), "; non-optimal runs:",
          int((R.status != "optimal").sum()))
    pd.set_option("display.width", 220)
    print("\nPlatform profit, sum over days (million Rp), by eps_bar")
    print((g.profit.sum().unstack() / 1e6).reindex(order).round(1).to_string())
    print(f"\nShare of days with Pi* > {PROFIT_TOL:g} V")
    print(g.profitable.mean().unstack().reindex(order).round(2).to_string())
    print("\nMean platform profit per day (thousand Rp), by eps_bar; the premium needed is -mean at eps_bar = 9")
    print((g.profit.mean().unstack() / 1e3).reindex(order).round(1).to_string())
    print("\nBreak-even price premium (Rp/t, total-based: sum max(0,-Pi*) / sum tons), by eps_bar")
    print(g.apply(lambda d: np.maximum(0, -d.profit).sum() / d.tons.sum()).unstack().reindex(order).round(0).to_string())
    per = R.drop_duplicates(["set", "day"]).groupby("set")

    def at(eps, f):
        return pd.Series({k: f(d) for k, d in R[R.eps_bar == eps].groupby("set")}, dtype=float)
    S = pd.DataFrame({
        "variant": per.variant.first(), "days": per.day.nunique(), "tons": per.tons.sum().round(1),
        "loss at eps 9 (M Rp)": at(9, lambda d: max(0.0, -d.profit.sum()) / 1e6).round(1),
        "mean Pi* at eps 9 (k Rp/day)": at(9, lambda d: d.profit.mean() / 1e3).round(1),
        "premium needed (Rp/t)": at(9, lambda d: -d.profit.sum() / d.tons.sum()).round(0),
        "premium needed (% of V)": at(9, lambda d: -100 * d.profit.sum() / d.fruit_value.sum()).round(3),
        "break-even premium at eps 9 (Rp/t)": at(9, lambda d: np.maximum(0, -d.profit).sum() / d.tons.sum()).round(0),
        "util status quo": per.util_sq.mean().round(3),
        "util platform (eps 1)": at(1, lambda d: d.util_platform.mean()).round(3),
    }).reindex(order)
    print("\nSummary"); print(S.to_string())
    print("->", args.out)


if __name__ == "__main__":
    main()
