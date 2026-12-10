"""Summarize output/fractional.csv (see bracket_fractional_deviations.py).

Main comparison: the OLD model (kappa unbounded below), under which the saved solutions were
computed, so the saved payments are stable with whole-farmer deviations and any violation is due to
fractional collection alone. The corrected model's fractional gain is reported for reference.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "case_study_12_cap_farmtree"
TOL = 1.0  # Rp: smaller differences are numerical noise

d = pd.read_csv(HERE / "output" / "fractional.csv")
keys = ["instance", "eps_bar", "kappa_dev", "kappa_cost"]
fv = {}
for inst in d.instance.unique():
    with gzip.open(RESULTS / f"{inst}.json.gz", "rt") as f:
        fv[inst] = json.load(f)["instance"]["fruit_value"]
d["fruit_value"] = d.instance.map(fv)

fin = lambda s: s.replace(-np.inf, np.nan)
d["viol"] = (fin(d.dev_frac_old) - d.profit).clip(lower=0).fillna(0.0)
d.loc[d.viol < TOL, "viol"] = 0.0
d["gain_old"] = fin(d.dev_frac_old) - fin(d.dev_whole_old)
d["gain_new"] = d.dev_frac - d.dev_whole
newly_possible = np.isinf(d.dev_whole_old) & np.isfinite(d.dev_frac_old)

print(f"{d.instance.nunique()} instances, {d.groupby(keys).ngroups} scenarios, {len(d):,} intermediary evaluations")
print("consistency checks:")
print(f"  corrected model, this evaluator vs Optimizer.worst_case_deviation: max |diff| {(d.dev_whole - d.dev_K).abs().max():.1e} Rp")
print(f"  old model, saved solutions stable with whole farmers: min slack {(d.profit - fin(d.dev_whole_old)).min():,.2f} Rp")

print("\nhow much more a fractional deviation earns, per intermediary (Rp):")
for lab, g in [("old model", d.gain_old.dropna()), ("corrected model", d.gain_new)]:
    print(f"  {lab}: > 1 Rp in {(g > TOL).mean():.0%} of evaluations; "
          f"median {g.median():,.0f}, p90 {g.quantile(.9):,.0f}, max {g.max():,.0f}")
print(f"  old model: deviation impossible (-inf) with whole farmers but possible with fractions: {newly_possible.sum()} evaluations")

S = d.groupby(keys).apply(lambda g: pd.Series({
    "pi_star": g.pi_star.iloc[0], "fruit_value": g.fruit_value.iloc[0],
    "loss_bound": g.viol[g.matched].sum(),
    "n_matched_viol": int((g.viol[g.matched] > 0).sum()),
    "n_unmatched_viol": int((g.viol[~g.matched] > 0).sum()),
    "unmatched_viol": g.viol[~g.matched].sum(),
}), include_groups=False).reset_index()
S["loss_share_pi"] = np.where(S.pi_star > 0, S.loss_bound / S.pi_star, np.nan)
S["loss_share_V"] = S.loss_bound / S.fruit_value

print("\nstored solutions (old model) checked against fractional deviations:")
print(f"  scenarios still stable: {((S.n_matched_viol + S.n_unmatched_viol) == 0).mean():.0%}")
print(f"  with a matched intermediary violated: {(S.n_matched_viol > 0).mean():.0%} "
      f"(median {S.n_matched_viol[S.n_matched_viol > 0].median():.0f} of them)")
print(f"  with an unmatched intermediary violated: {(S.n_unmatched_viol > 0).mean():.0%}")
q = [.5, .75, .9, .95, 1.0]
tab = pd.DataFrame({"loss bound / Pi* (Pi*>0)": S.loss_share_pi.quantile(q),
                    "loss bound / fruit value": S.loss_share_V.quantile(q),
                    "loss bound, Rp": S.loss_bound.quantile(q)})
tab.index = [f"p{int(100 * x)}" for x in q]
print("\nupper bound on the profit loss from fractional deviations (sum of matched violations):")
print(tab.to_string(float_format=lambda x: f"{x:,.4f}" if abs(x) < 10 else f"{x:,.0f}"))
print(f"  Pi* > 0 in {(S.pi_star > 0).mean():.0%} of scenarios")
print("\nby eps_bar:")
print(S.groupby("eps_bar").agg(
    pi_pos=("pi_star", lambda s: (s > 0).mean()),
    med_share_pi=("loss_share_pi", "median"), p90_share_pi=("loss_share_pi", lambda s: s.quantile(.9)),
    med_share_V=("loss_share_V", "median"), unmatched_viol=("n_unmatched_viol", lambda s: (s > 0).mean()),
).round(4).to_string())
S.to_csv(HERE / "output" / "scenario_summary.csv", index=False)
