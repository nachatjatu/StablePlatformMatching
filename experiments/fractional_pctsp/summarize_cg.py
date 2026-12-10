"""Summarize output/cg_overhead.csv: rounds, cuts, oracle calls and time by oracle mode."""

from pathlib import Path

import pandas as pd

d = pd.read_csv(Path(__file__).resolve().parent / "output" / "cg_overhead.csv")
key = ["instance", "eps_bar", "kappa_dev", "kappa_cost", "intermediary"]
print(f"{d.groupby(key).ngroups} deviation LPs "
      f"({d.instance.nunique()} instances, {d.groupby(['instance', 'eps_bar', 'kappa_dev', 'kappa_cost']).ngroups} scenarios)\n")

cols = ["rounds", "cuts", "oracle_calls", "t_total", "t_oracle", "t_lp"]
q = lambda s: f"{s.median():.3g} / {s.mean():.3g} / {s.quantile(.95):.3g} / {s.max():.3g}"
print("median / mean / p95 / max")
for c in cols:
    print(f"  {c:13s} " + "  ".join(f"{m}: {q(d[d['mode'] == m][c]):28s}" for m in ["whole", "frac_raw", "frac_unique"]))

w = d.pivot_table(index=key, columns="mode", values=cols + ["value"])
print("\nratio to whole (per LP): median / mean / p95 / max")
for c in ["rounds", "cuts", "t_total"]:
    for m in ["frac_raw", "frac_unique"]:
        r = w[(c, m)] / w[(c, "whole")]
        print(f"  {c:8s} {m:12s} {q(r)}")
tot = d.groupby("mode")[["t_total", "cuts", "rounds"]].sum()
print("\ntotals:\n", (tot / tot.loc["whole"]).round(2).to_string())

dv = (w[("value", "frac_unique")] - w[("value", "frac_raw")]).abs()
print(f"\nfrac_raw vs frac_unique deviation value: max |diff| {dv.max():.3g} Rp")
gain = w[("value", "frac_unique")] - w[("value", "whole")]
print(f"fractional - whole deviation value: share > 1 Rp {(gain > 1).mean():.0%}, median {gain.median():.0f} Rp")
fu = d[d["mode"] == "frac_unique"]
print(f"frac_unique: share of cuts with a partial farmer {fu.n_partial_cuts.sum() / fu.cuts.sum():.0%}")
for e, g in w.groupby(level="eps_bar"):
    print(f"  eps_bar {e:g}: cuts whole {g[('cuts', 'whole')].mean():.1f}, frac_raw {g[('cuts', 'frac_raw')].mean():.1f}, "
          f"frac_unique {g[('cuts', 'frac_unique')].mean():.1f}; rounds {g[('rounds', 'whole')].mean():.1f} / "
          f"{g[('rounds', 'frac_raw')].mean():.1f} / {g[('rounds', 'frac_unique')].mean():.1f}")
