"""
Every number quoted in the paper, as a function of a `Run`.

Each `Number` carries: where it appears, the value printed in the current draft (computed on mill_alt1 (results id mill_7), the
earlier main run), how to format it, the LaTeX macro it is exported as, which variant kinds it applies to,
and the function that computes it. `NUMBERS` is the single list; the notebook evaluates it on the main run
(for the paper), on mill_alt1 (to check each definition against the draft), and on every robustness variant.

Numbers the repository cannot compute (other data, other experiments, literature) are in `EXTERNAL`.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from .data import KEY, RES, TAU, Run

FULL, FRAC, SENS = "full", "frac", "sens"
PROFIT_TOL = 1e-7   # Pi* counts as positive only above 1e-7 V (solver float noise), as in sensitivity.py
ALL = {FULL, FRAC, SENS}


@dataclass
class Number:
    key: str                   # id in numbers.json
    macro: str                 # LaTeX macro name (letters only)
    where: str                 # section / figure of the paper
    label: str
    fn: Callable[[Run], float]
    unit: str = "pct"          # pct (fraction, printed as %), pp (difference of two fractions, printed as pp), int, idr, kidr, tons, x
    decimals: int = 1
    draft: float | None = None # the value in the draft, in the same units as fn (fraction for pct)
    applies: frozenset = frozenset({FULL})
    bound: bool = False        # the draft states an upper bound ("below 0.10%"), not a value

    def fmt(self, v, tex=False) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        pct = r"\%" if tex else "%"
        if self.unit == "pct":
            return f"{round(100 * v, self.decimals) + 0.0:.{self.decimals}f}{pct}"   # + 0.0: no "-0.00%"
        if self.unit == "pp":   # a change in a share: percentage points, not a percentage change
            return f"{round(100 * v, self.decimals) + 0.0:.{self.decimals}f}" + ("~pp" if tex else " pp")
        if self.unit == "int":
            return f"{v:,.0f}" if not tex else f"{v:,.0f}".replace(",", "{,}")
        if self.unit == "idr":
            s = f"{round(v, self.decimals) if self.decimals < 0 else v:,.0f}"
            return s.replace(",", "{,}") if tex else s
        return f"{v:.{self.decimals}f}"


# ------------------------------------------------------------------------------------------- helpers
def k1(r: Run) -> pd.DataFrame:
    return r.k1


def eps(r: Run, e: float) -> pd.DataFrame:
    return r.k1[r.k1.eps_bar == e]


def premium(r: Run, e=9.0) -> float:
    """Mean over days of -Pi*/V at kappa = 1 (one scenario per day)."""
    return -eps(r, e).profit_opt_share.mean()


def first_negative_eps(r: Run) -> float:
    m = r.k1.groupby("eps_bar").profit_opt_share.mean()
    neg = m[m < 0]
    return float(neg.index.min()) if len(neg) else np.nan


def wf_by_eps(r: Run) -> pd.Series:
    return r.k1.groupby("eps_bar").WF_ref_share.mean()


def fig2_slice(r: Run) -> pd.DataFrame:
    """§5.2 matched and rent statistics: eps_bar = 3, kappa_cost = 1, kappa_dev pooled; intermediary rows."""
    i = r.inter
    return i[(i.eps_bar == 3) & (i.kappa_cost == 1)]


SIGMA_BINS = [0, 1.0e6, 1.1e6, 1.2e6, 1.3e6, np.inf]          # IDR; the text's thresholds are 1,000k, 1,200k, 1,300k
SIGMA_LABELS = ["< 1,000k", "1,000k–1,100k", "1,100k–1,200k", "1,200k–1,300k", "≥ 1,300k"]
RHO_BINS = [0, 5, 9, 12, np.inf]                                  # tons; the text's cut-offs
RHO_LABELS = ["< 5 t", "5–9 t", "9–12 t", "≥ 12 t"]


def bucket_tables(r: Run) -> dict[str, pd.DataFrame]:
    """§5.2 slice bucketed by sigma_t (rows) and rho_t (columns), with 'all' margins. Intervals are [lo, hi).
    Unit: an intermediary in a scenario (eps_bar = 3, kappa_cost = 1, kappa_dev pooled), as the §5.2 numbers."""
    d = fig2_slice(r).assign(
        sigma=lambda x: pd.cut(x.sigma_t, SIGMA_BINS, labels=SIGMA_LABELS, right=False),
        rho=lambda x: pd.cut(x.rho_t, RHO_BINS, labels=RHO_LABELS, right=False),
        earns=lambda x: x.profit_ref > 1e3)
    assert d.sigma.notna().all() and d.rho.notna().all()
    m = d[d.in_opt]

    def piv(data, value, agg):   # sigma x rho, plus 'all' row and column (pivot_table margins fail on categoricals)
        g = lambda keys: data.groupby(keys, observed=False)[value].agg(agg)
        t = g(["sigma", "rho"]).unstack("rho")
        t.index, t.columns = t.index.astype(str), t.columns.astype(str)
        t["all"] = g("sigma").to_numpy()
        t.loc["all"] = list(g("rho").to_numpy()) + [data[value].agg(agg)]
        t.index.name, t.columns.name = "σ_t", "ρ_t"
        return t
    return {"intermediary-instances": piv(d, "in_opt", "size").fillna(0).astype(int),
            "matched": piv(d, "in_opt", "sum").fillna(0).astype(int),
            "match rate": piv(d, "in_opt", "mean"),
            "mean profit, all (IDR)": piv(d, "profit_ref", "mean"),
            "mean profit, matched (IDR)": piv(m, "profit_ref", "mean"),
            "matched earning > 1,000 IDR": piv(m, "earns", "mean")}


def ineff_inter_k1(r: Run) -> pd.DataFrame:
    i = r.inter
    return i[i.inefficient & (i.kappa_dev == 1) & (i.kappa_cost == 1)]


def costliest_eff_swapped_out(r: Run) -> float:
    ii = ineff_inter_k1(r)
    costliest = ii[ii.in_eff].sort_values("sigma_t").groupby(KEY).tail(1)
    return (~costliest.in_opt).mean()


def rho_gap_swapped(r: Run) -> float:
    """Mean over inefficient scenarios (kappa = 1) of mean rho_t swapped in minus mean rho_t swapped out."""
    ii = ineff_inter_k1(r)
    s_in = ii[ii.in_opt & ~ii.in_eff].groupby(KEY).rho_t.mean()
    s_out = ii[~ii.in_opt & ii.in_eff].groupby(KEY).rho_t.mean()
    pairs = pd.concat({"in": s_in, "out": s_out}, axis=1).dropna()
    return (pairs["in"] - pairs["out"]).mean()


K_TONS = 9.0
SIGMA_TIE = 1e-6   # IDR; fixed costs this close count as tied


def swaps(r: Run) -> pd.DataFrame:
    """Truck rows of all inefficient instances (every kappa) with the swap roles and the reference costs:
    sig_max_eff = costliest member of y_eff, sig_min_out_hi = cheapest truck outside y_eff with rho_t >= K."""
    i = r.inter[r.inter.inefficient].copy()
    i["swap_in"], i["swap_out"] = i.in_opt & ~i.in_eff, ~i.in_opt & i.in_eff
    g = i.groupby(KEY)
    i["sig_max_eff"] = i.sigma_t.where(i.in_eff).groupby([i[k] for k in KEY]).transform("max")
    i["sig_min_out_hi"] = (i.sigma_t.where(~i.in_eff & (i.rho_t >= K_TONS))
                           .groupby([i[k] for k in KEY]).transform("min"))
    i["n_swapped"] = g.swap_in.transform("sum")
    return i


def out_is_costliest(r: Run) -> float:
    """(a) Swapped-out trucks that are the costliest member of y_eff (a cost tie counts as yes)."""
    o = swaps(r).query("swap_out")
    return (o.sigma_t >= o.sig_max_eff - SIGMA_TIE).mean()


def in_rho_ge_k(r: Run) -> float:
    """(b) Swapped-in trucks with rho_t >= K."""
    return (swaps(r).query("swap_in").rho_t >= K_TONS).mean()


def in_is_cheapest_hi(r: Run) -> float:
    """(c) Swapped-in trucks that are the cheapest truck outside y_eff with rho_t >= K (a cost tie counts as yes)."""
    s = swaps(r).query("swap_in")
    return ((s.rho_t >= K_TONS) & (s.sigma_t <= s.sig_min_out_hi + SIGMA_TIE)).mean()


def n_multi_swap(r: Run) -> float:
    """Inefficient instances in which more than one truck is swapped in (|y*| = |y_eff| in every instance)."""
    return float((swaps(r).groupby(KEY).n_swapped.first() > 1).sum())


def premium_days(r: Run, e=9.0) -> pd.Series:
    """Daily -Pi*/V at kappa = 1 and eps_bar = e (one instance per day)."""
    return -eps(r, e).set_index("instance").profit_opt_share


def ineff(r: Run) -> pd.DataFrame:
    return r.runs[r.runs.inefficient]


def collecting_per_day(r: Run) -> pd.Series:
    return r.instances[r.instances.n_t > 0].groupby("instance").size()


def per_day(r: Run) -> pd.DataFrame:
    return r.runs.drop_duplicates("instance")


def pooled(r: Run, col: str) -> float:
    """Mean of `col` over all inefficient instances (each instance counts once)."""
    return ineff(r)[col].mean()


def per_day_mean(r: Run, col: str) -> float:
    """Mean of `col` over each day's inefficient instances, then over the days that have any."""
    return ineff(r).groupby("instance")[col].mean().mean()


def joint_welfare_change(d: pd.DataFrame) -> pd.Series:
    """(W_F + W_T)(y*) - (W_F + W_T)(y_eff), share of V: V = Pi + W_F + W_T + C, so it is -gain - efficiency loss."""
    return -d.gain - d.efficiency_loss


def joint_welfare_mean(r: Run, by_day: bool) -> float:
    d = ineff(r).assign(jw=lambda x: joint_welfare_change(x))
    return d.groupby("instance").jw.mean().mean() if by_day else d.jw.mean()


# Welfare range at y_eff (experiments/case_study/eff_welfare.py, the payments-only re-solve at y_eff): one results
# folder per mill; the day subsets m9 / m10 use the main run's
EFF_WELFARE_DIRS = {"main": RES / "bestfirst" / "case_study_v2_mill_main_eff_welfare",
                    "mill_alt1": RES / "bestfirst" / "case_study_v2_eff_welfare",          # results id mill_7
                    "mill_alt2": RES / "bestfirst" / "case_study_v2_mill_alt_eff_welfare"}  # results id mill_alt
EFF_WELFARE_RUNS = {"main": "main", "m9": "main", "m10": "main", "mill_alt1": "mill_alt1", "mill_alt2": "mill_alt2"}
EFF_WELFARE_DIR = EFF_WELFARE_DIRS["main"]


@lru_cache(maxsize=None)
def _eff_welfare_all(folder: str = "main") -> pd.DataFrame:
    rows = []
    for path in sorted(EFF_WELFARE_DIRS[folder].glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            job = json.load(file)
        for x in job["runs"]:
            o, e, V = x["stored_opt"], x["eff"], x["fruit_value"]
            rows.append({"instance": path.name.removesuffix(".json.gz"), **x["scenario"],
                         **{f"d_{w}": (o[w] - e[w]) / V for w in ("WF_min", "WF_max", "WT_min", "WT_max")},
                         "d_cost": (o["cost"] - e["cost"]) / V, "d_profit": (o["profit"] - e["profit"]) / V})
    return pd.DataFrame(rows)


def eff_welfare(r: Run) -> pd.DataFrame:
    """One row per inefficient instance: change from y_eff to y* in W_F and W_T at both ends of the welfare range,
    cost and profit, as a share of V. Raises LookupError (an empty macro) until every inefficient instance is solved."""
    if r.name not in EFF_WELFARE_RUNS:
        raise LookupError(f"{r.name}: no y_eff welfare re-solve")
    folder = EFF_WELFARE_RUNS[r.name]
    d = _eff_welfare_all(folder)
    if d.empty:
        raise LookupError(f"{EFF_WELFARE_DIRS[folder].name}: no results yet")
    m = ineff(r)[KEY].merge(d, on=KEY, how="left")
    if m.d_WF_min.isna().any():
        raise LookupError(f"{EFF_WELFARE_DIRS[folder].name}: {m.d_WF_min.isna().sum()} of {len(m)} inefficient instances missing")
    return m


EFF_WELFARE_COLS = {"d_WF_min": "W_F at its min", "d_WF_max": "W_F at its max", "d_WT_min": "W_T at its min",
                    "d_WT_max": "W_T at its max", "d_profit": "platform profit Π", "d_cost": "cost C"}


def eff_welfare_table(runs: list[Run], by_day: bool = False) -> pd.DataFrame:
    """Change from y_eff to y* (share of V) by run: rows = EFF_WELFARE_COLS, one column per run with results."""
    out = {}
    for r in runs:
        try:
            d = eff_welfare(r)
        except LookupError:
            continue
        c = list(EFF_WELFARE_COLS)
        out[f"{r.label} ({len(d):,})"] = d.groupby("instance")[c].mean().mean() if by_day else d[c].mean()
    return pd.DataFrame(out).rename(index=EFF_WELFARE_COLS)


def eff_welfare_mean(r: Run, col: str, by_day: bool) -> float:
    d = eff_welfare(r)
    return d.groupby("instance")[col].mean().mean() if by_day else d[col].mean()


A1_KEYS = {"m9": "main@9", "m10": "main@10"}   # every other run: <name>@8 (all its days)


@lru_cache(maxsize=1)
def _assumption1() -> dict:
    with open(RES / "paper" / "assumption1_variants.json") as file:
        return json.load(file)


def assumption1_joint(r: Run, e: float) -> float:
    """Share of days on which all of Assumption 1 (a)-(g) hold at eps_bar = e (InstancePipeline/notebooks/
    assumption1_variants.ipynb; all 14 trucks, one base, no noise). Stored in % to one decimal."""
    a = _assumption1()
    d = a["data"].get(A1_KEYS.get(r.name, f"{r.name}@8"))
    if d is None:
        raise LookupError(f"{r.name}: no Assumption 1 check")
    # the file rounds to 0.1%: recover the exact day count (exact for any day count below 1,000)
    return round(d["holds"]["all (a)-(g)"][a["eps"].index(e)] * d["days"] / 100) / d["days"]


EPS_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}


def _ineff_numbers() -> list:
    """y_eff -> y* over the inefficient instances, pooled and averaged per day: efficiency loss, profit gain, joint
    welfare change; and, from the y_eff re-solve, W_F and W_T at both ends of the welfare range."""
    out = []
    for by_day, key, mac, how in [(False, "pooled", "Pooled", "pooled over inefficient instances"),
                                  (True, "per_day", "PerDay", "per day, then over days")]:
        agg = per_day_mean if by_day else pooled
        out += [
            Number(f"eff_loss_{key}", f"effLoss{mac}", "§5.3", f"Efficiency loss (C(y*) − C(y_eff))/V, {how}",
                   lambda r, agg=agg: agg(r, "efficiency_loss"), decimals=3),
            Number(f"profit_gain_{key}", f"profitGain{mac}", "§5.3", f"Profit gain (Π* − Π_eff)/V, {how}",
                   lambda r, agg=agg: agg(r, "gain"), decimals=3),
            Number(f"joint_welfare_change_{key}", f"jointWelfareChange{mac}", "§5.3",
                   f"Change in W_F + W_T from y_eff to y*, share of V, {how}",
                   lambda r, by_day=by_day: joint_welfare_mean(r, by_day), decimals=3),
        ]
        for col, wmac, lab in [("d_WF_min", "FarmerMin", "W_F at its min"), ("d_WF_max", "FarmerMax", "W_F at its max"),
                               ("d_WT_min", "IntermediaryMin", "W_T at its min"),
                               ("d_WT_max", "IntermediaryMax", "W_T at its max")]:
            out.append(Number(f"eff_to_opt_{col[2:]}_{key}", f"effToOpt{wmac}{mac}", "§5.3",
                              f"Change in {lab} from y_eff to y*, share of V, {how} (y_eff re-solve)",
                              lambda r, col=col, by_day=by_day: eff_welfare_mean(r, col, by_day), decimals=3))
    return out


# ------------------------------------------------------------------------------------------- numbers
NUMBERS: list[Number] = [
    # §1 and §5.1: profit, premium, welfare (Figure 1)
    Number("premium_eps9", "premiumNine", "§1, §5.1", "Premium to break even at ε̄ = 9: −mean Π*/V (κ = 1)",
           premium, decimals=3, draft=0.00664, applies=frozenset(ALL)),
    Number("premium_eps9_round", "premiumNineRound", "§1 (abstract-style rounding)",
           "Premium at ε̄ = 9, rounded", premium, decimals=1, draft=0.007, applies=frozenset(ALL)),
    Number("first_negative_eps", "firstNegativeEps", "§5.1", "Smallest ε̄ with negative mean Π*/V (κ = 1)",
           first_negative_eps, unit="x", decimals=0, draft=4, applies=frozenset(ALL)),
    Number("share_nonpos_eps9", "shareNonposNine", "§5.1", "Share of days with Π* ≤ 1e-7 V at ε̄ = 9 (κ = 1)",
           lambda r: (eps(r, 9).profit_opt_share <= PROFIT_TOL).mean(), decimals=0, draft=1.0, applies=frozenset(ALL)),
    Number("share_profitable_eps1", "shareProfitableOne", "§5.1 (not in draft)",
           "Share of days with Π* > 1e-7 V at ε̄ = 1 (κ = 1)", lambda r: (eps(r, 1).profit_opt_share > PROFIT_TOL).mean(),
           decimals=0, applies=frozenset(ALL)),
    Number("wf_share_low", "farmerShareLow", "§5.1", "Farmer welfare / V, lowest mean over ε̄ (κ = 1)",
           lambda r: wf_by_eps(r).min(), decimals=0, draft=0.87, applies=frozenset({FULL, FRAC})),
    Number("wf_share_high", "farmerShareHigh", "§5.1", "Farmer welfare / V, highest mean over ε̄ (κ = 1)",
           lambda r: wf_by_eps(r).max(), decimals=0, draft=0.93, applies=frozenset({FULL, FRAC})),
    # §5.2: who is matched and who profits (eps_bar = 3, kappa_cost = 1; no figure)
    Number("match_low_sigma", "matchLowSigma", "§5.2, Fig. 2", "Match rate, σ_t < 1,000k IDR",
           lambda r: fig2_slice(r).query("sigma_t < 1e6").in_opt.mean(), draft=0.995),
    Number("profit_low_sigma_rho_lt5", "profitLowSigmaRhoLow", "§5.2, Fig. 2",
           "Mean profit (IDR), σ_t < 1,000k and ρ_t < 5 t",
           lambda r: fig2_slice(r).query("sigma_t < 1e6 and rho_t < 5").profit_ref.mean(),
           unit="idr", decimals=-3, draft=4000),
    Number("profit_low_sigma_rho_ge12", "profitLowSigmaRhoHigh", "§5.2, Fig. 2",
           "Mean profit (IDR), σ_t < 1,000k and ρ_t ≥ 12 t",
           lambda r: fig2_slice(r).query("sigma_t < 1e6 and rho_t >= 12").profit_ref.mean(),
           unit="idr", decimals=-3, draft=426000),
    Number("match_high_sigma", "matchHighSigma", "§5.2, Fig. 2", "Match rate, σ_t ≥ 1,200k IDR (threshold not stated in draft)",
           lambda r: fig2_slice(r).query("sigma_t >= 1.2e6").in_opt.mean(), draft=0.009),
    Number("match_band_rho_lt9", "matchBandRhoLow", "§5.2, Fig. 2", "Match rate, σ_t in [1,200k, 1,300k), ρ_t < 9 t",
           lambda r: fig2_slice(r).query("1.2e6 <= sigma_t < 1.3e6 and rho_t < 9").in_opt.mean(), draft=0.001),
    Number("match_band_rho_9_12", "matchBandRhoMid", "§5.2, Fig. 2",
           "Match rate, σ_t in [1,200k, 1,300k), 9 ≤ ρ_t < 12 t",
           lambda r: fig2_slice(r).query("1.2e6 <= sigma_t < 1.3e6 and 9 <= rho_t < 12").in_opt.mean(), draft=0.012),
    Number("match_band_rho_ge12", "matchBandRhoHigh", "§5.2, Fig. 2", "Match rate, σ_t in [1,200k, 1,300k), ρ_t ≥ 12 t",
           lambda r: fig2_slice(r).query("1.2e6 <= sigma_t < 1.3e6 and rho_t >= 12").in_opt.mean(), draft=0.208),
    Number("weak_matched_profit", "weakMatchedProfit", "§5.2, Fig. 2",
           "Matched with ρ_t < 5 t: share earning > 1,000 IDR",
           lambda r: (fig2_slice(r).query("in_opt and rho_t < 5").profit_ref > 1e3).mean(), draft=0.019),
    # §5.2: inefficiency and swaps (Figure 2)
    Number("costliest_swapped_out", "costliestSwappedOut", "§5.2, Fig. 3",
           "Inefficient, κ = 1: costliest member of y_eff swapped out", costliest_eff_swapped_out, draft=0.859),
    Number("rho_gap_swap", "rhoGapSwap", "§5.2, Fig. 3", "Inefficient, κ = 1: mean ρ_t gain, swapped in − out (t)",
           rho_gap_swapped, unit="x", decimals=1, draft=6.4),
    # §5.2: Figure 2 heatmaps (all inefficient instances, every kappa)
    Number("swap_out_costliest", "swapOutCostliest", "§5.2, Fig. 2",
           "Inefficient: swapped-out trucks that are the costliest member of y_eff", out_is_costliest),
    Number("swap_in_rho_ge_k", "swapInRhoHigh", "§5.2, Fig. 2", "Inefficient: swapped-in trucks with ρ_t ≥ K",
           in_rho_ge_k),
    Number("swap_in_cheapest_hi", "swapInCheapestHigh", "§5.2, Fig. 2",
           "Inefficient: swapped-in trucks that are the cheapest outside y_eff with ρ_t ≥ K", in_is_cheapest_hi),
    Number("n_multi_swap", "nMultiSwap", "§5.2, Fig. 2", "Inefficient instances with more than one truck swapped",
           n_multi_swap, unit="int"),
    Number("share_multi_swap", "shareMultiSwap", "§5.2, Fig. 2",
           "Share of inefficient instances with more than one truck swapped",
           lambda r: n_multi_swap(r) / r.runs.inefficient.sum()),
    # §1, §5.1: distribution of the daily premium at eps_bar = 9, kappa = 1 (headline = the mean, above)
    Number("premium_eps9_min", "premiumNineMin", "§5.1", "Daily premium at ε̄ = 9 (κ = 1), min over days",
           lambda r: premium_days(r).min(), decimals=2, applies=frozenset(ALL)),
    Number("premium_eps9_median", "premiumNineMedian", "§5.1", "Daily premium at ε̄ = 9 (κ = 1), median over days",
           lambda r: premium_days(r).median(), decimals=2, applies=frozenset(ALL)),
    Number("premium_eps9_p95", "premiumNinePNinetyFive", "§5.1", "Daily premium at ε̄ = 9 (κ = 1), P95 over days",
           lambda r: premium_days(r).quantile(0.95), decimals=2, applies=frozenset(ALL)),
    Number("premium_eps9_max", "premiumNineMax", "§5.1", "Daily premium at ε̄ = 9 (κ = 1), max over days",
           lambda r: premium_days(r).max(), decimals=2, applies=frozenset(ALL)),
    # §5.3: heuristics (Figure 3); the paper's NPM is the capped priority index
    Number("n_inefficient", "nInefficient", "§5.3", "Instances with an inefficient optimum",
           lambda r: float(r.runs.inefficient.sum()), unit="int", draft=3439),
    Number("n_scenarios", "nScenarios", "§5.3", "Instances (day × parameter setting)", lambda r: float(len(r.runs)), unit="int", draft=17856),
    Number("share_inefficient", "shareInefficient", "§5.3", "Share of instances with an inefficient optimum",
           lambda r: r.runs.inefficient.mean(), draft=0.193),
    Number("mincost_median_eps1", "minCostMedianOne", "§5.3, Fig. 4", "Min-cost gap at ε̄ = 1 (inefficient), median",
           lambda r: ineff(r).query("eps_bar == 1").gap_eff.median(), decimals=2, draft=0.0051),
    Number("mincost_p95_eps1", "minCostPNinetyFiveOne", "§5.3, Fig. 4", "Min-cost gap at ε̄ = 1 (inefficient), P95",
           lambda r: ineff(r).query("eps_bar == 1").gap_eff.quantile(0.95), decimals=2, draft=0.0264),
    Number("mincost_max_eps1", "minCostMaxOne", "§5.3, Fig. 4", "Min-cost gap at ε̄ = 1 (inefficient), max",
           lambda r: ineff(r).query("eps_bar == 1").gap_eff.max(), decimals=2, draft=0.0725),
    Number("npm_optimal_ineff", "npmOptimalIneff", "§1, §5.3, Fig. 4", "NPM within τ of Π*, inefficient instances",
           lambda r: (ineff(r).gap_npmc < TAU).mean(), draft=0.874),
    Number("npm_median_max", "npmMedianMax", "§5.3, Fig. 4", "NPM gap, largest median over ε̄ (inefficient)",
           lambda r: ineff(r).groupby("eps_bar").gap_npmc.median().clip(lower=0).max(), decimals=2, draft=0.0),
    Number("npm_p95_max", "npmPNinetyFiveMax", "§5.3, Fig. 4", "NPM gap, largest P95 over ε̄ (inefficient)",
           lambda r: ineff(r).groupby("eps_bar").gap_npmc.quantile(0.95).max(), decimals=2, draft=0.0010,
           bound=True),
    Number("npm_max", "npmMax", "§5.3, Fig. 4", "NPM gap, max over all instances",
           lambda r: r.runs.gap_npmc.max(), decimals=2, draft=0.0041),
    Number("npm_optimal_all", "npmOptimalAll", "§5.3", "NPM within τ of Π*, all instances",
           lambda r: (r.runs.gap_npmc < TAU).mean(), draft=0.976),
    # §5.3: what an inefficient optimum costs, and who bears it (y_eff -> y*)
    *_ineff_numbers(),
    # App. C.4: Assumption 1, all of (a)-(g), share of days by eps_bar
    *[Number(f"assumption1_joint_eps{e}", f"assumptionOneJoint{EPS_WORDS[e]}", "App. C.4",
             f"Assumption 1: all of (a)–(g) hold, share of days, ε̄ = {e}", lambda r, e=e: assumption1_joint(r, float(e)),
             decimals=0) for e in range(1, 10)],
    # Appendix C.1: the instances
    Number("n_days", "nDays", "§5, App. C.1", "Days", lambda r: float(r.n_days), unit="int", draft=124,
           applies=frozenset(ALL)),
    Number("collecting_min", "collectingMin", "App. C.1", "Collecting trucks per day, min",
           lambda r: collecting_per_day(r).min(), unit="int", draft=4),
    Number("collecting_median", "collectingMedian", "App. C.1", "Collecting trucks per day, median",
           lambda r: collecting_per_day(r).median(), unit="int", draft=8),
    Number("collecting_max", "collectingMax", "App. C.1", "Collecting trucks per day, max",
           lambda r: collecting_per_day(r).max(), unit="int", draft=11),
    Number("collecting_days_total", "collectingDaysTotal", "App. C.4, Fig. EC1",
           "Intermediary-days with a collection", lambda r: float(collecting_per_day(r).sum()), unit="int", draft=978),
    Number("farmers_min", "farmersMin", "App. C.1", "Farmers per day, min",
           lambda r: per_day(r).n_farmers.min(), unit="int", draft=12),
    Number("farmers_median", "farmersMedian", "App. C.1", "Farmers per day, median",
           lambda r: per_day(r).n_farmers.median(), unit="int", draft=30),
    Number("farmers_max", "farmersMax", "App. C.1", "Farmers per day, max",
           lambda r: per_day(r).n_farmers.max(), unit="int", draft=58),
    Number("pickups_total", "pickupsTotal", "App. C.1", "Pickups (farmers), all days",
           lambda r: per_day(r).n_farmers.sum(), unit="int", draft=3757),
    Number("tons_total", "tonsTotal", "App. C.1", "Tons, all days",
           lambda r: per_day(r).tons.sum(), unit="int", draft=4428),
]

BY_KEY = {n.key: n for n in NUMBERS}

# Quoted in the draft but not computable from the case-study runs in this repository.
EXTERNAL = pd.DataFrame([
    ("§1, §5.1", "traceability premiums 0.3%–0.8%", "literature / field reports"),
    ("§5.1", "farmers via traders receive 75%–86% of the mill price", "Molenaar et al. 2013 (draft note: check)"),
    ("§3.1, fn. 2", "547,541 integer instances, 117 reversals", "stylized enumeration script (not in this repo's notebooks)"),
    ("§4.1", "≥ 5× faster than Lagrangian B&B; ≈ 2× from min-W_T tie-breaking", "solver benchmark (strategy comparison runs)"),
    ("App. C.1", "163.8 min, 142 min, 93 pickups, t(d) fit, 8.5% capped", "InstancePipeline (2018 labels, pre-cap totals)"),
    ("App. C.4, Fig. EC1", "2018 loads 4.70 / 4.11 t; Assumption 1 checks", "InstancePipeline/notebooks/truck_utilization_assumption1.ipynb"),
], columns=["where", "number(s)", "source"])


# ----------------------------------------------------------------------------------------- evaluation
def evaluate(run: Run, numbers=NUMBERS) -> pd.Series:
    out = {}
    for n in numbers:
        if run.kind not in n.applies:
            out[n.key] = np.nan
            continue
        try:
            out[n.key] = float(n.fn(run))
        except LookupError:
            out[n.key] = np.nan
    return pd.Series(out, name=run.name)


def draft_check(main: Run, draft_run: Run, numbers=NUMBERS) -> pd.DataFrame:
    """Draft value, the same definition on the draft's run (mill_alt1), and the new main value.
    'definition ok' compares mill_alt1 with the draft at the printed precision."""
    a, b = evaluate(draft_run, numbers), evaluate(main, numbers)
    rows = []
    for n in numbers:
        if n.draft is None:
            ok = ""
        else:
            same = a[n.key] < n.draft if n.bound else n.fmt(a[n.key]) == n.fmt(n.draft)
            ok = "yes" if same else "NO"
        rows.append({"where": n.where, "number": n.label, "draft": ("< " if n.bound else "") + n.fmt(n.draft) if n.draft is not None else "",
                     f"{draft_run.label} (draft's run)": n.fmt(a[n.key]), "definition ok": ok,
                     f"{main.label} (new)": n.fmt(b[n.key])})
    return pd.DataFrame(rows, index=[n.key for n in numbers])


def robustness(runs: list[Run], numbers=NUMBERS, labels=None) -> pd.DataFrame:
    vals = pd.concat([evaluate(r, numbers) for r in runs], axis=1)
    fmt = pd.DataFrame({r.name: [n.fmt(vals.loc[n.key, r.name]) for n in numbers] for r in runs},
                       index=[n.key for n in numbers])
    fmt.insert(0, "number", [n.label for n in numbers])
    cols = [(labels or {}).get(r.name, (r.label, r.group)) for r in runs]
    fmt.columns = pd.MultiIndex.from_tuples([("", "number")] + [(g, l) for l, g in cols])
    return fmt, vals


def to_tex(values: pd.Series, numbers=NUMBERS) -> str:
    lines = ["% Generated by notebooks/paper.ipynb (experiments/paper). Do not edit by hand."]
    for n in numbers:
        v = values.get(n.key, np.nan)
        lines.append(rf"\newcommand{{\{n.macro}}}{{{n.fmt(v, tex=True)}}}  % {n.label}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ dependence on m (days)
M_HEADLINES = [  # (label, rows, column): the per-day value is the mean of `column` over the day's rows
    ("Π*/V at κ = 1, ε̄ = 1", lambda r: eps(r, 1), "profit_opt_share"),
    ("Π*/V at κ = 1, ε̄ = 3", lambda r: eps(r, 3), "profit_opt_share"),
    ("Π*/V at κ = 1, ε̄ = 9", lambda r: eps(r, 9), "profit_opt_share"),
    ("W_F/V at κ = 1, ε̄ = 3", lambda r: eps(r, 3), "WF_ref_share"),
    ("share of the day's 144 instances that are inefficient", lambda r: r.runs, "inefficient"),
    ("share of the day's 9 κ = 1 instances that are inefficient", k1, "inefficient"),
    ("efficiency loss / V over the day's inefficient instances", ineff, "efficiency_loss"),
    ("NPM within τ, over the day's inefficient instances",
     lambda r: ineff(r).assign(ok=lambda d: d.gap_npmc < TAU), "ok"),
    ("farmers kept with their intermediary, κ = 1", k1, "share_farmers_kept"),
]


def group_diff(per_day: pd.Series, days: pd.DataFrame, n_boot=2000, seed=20261212) -> pd.Series:
    """(days with >= 10 covered) - (days with 8-9): estimate and a 95% CI that resamples blocks of consecutive days."""
    rng = np.random.default_rng(seed)
    d = per_day.to_frame("v").join(days)
    d["hi"] = d.covered >= 10
    est = d[d.hi].v.mean() - d[~d.hi].v.mean()
    agg = d.groupby(["block", "hi"]).v.agg(["sum", "count"]).unstack(fill_value=0)
    S, N = agg["sum"].to_numpy(), agg["count"].to_numpy()
    w = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=n_boot)
    s_, n_ = w @ S, w @ N
    ok = (n_ > 0).all(axis=1)
    boots = s_[ok, 1] / n_[ok, 1] - s_[ok, 0] / n_[ok, 0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pd.Series({"lo": d[~d.hi].v.mean(), "hi": d[d.hi].v.mean(), "diff": est, "ci_lo": lo, "ci_hi": hi,
                      "depends": "yes" if lo > 0 or hi < 0 else ""})


def m_dependence(main: Run, days: pd.DataFrame) -> pd.DataFrame:
    """Two blocks of columns. 'Nested day sets': the mean over days with >= m covered trucks, m = 8 (all days),
    9, 10. 'Test': the disjoint groups 8-9 and >= 10, their difference (>= 10 minus 8-9) and its block-bootstrap
    95% CI; 'depends on m' = yes if the CI excludes 0."""
    cov = days.covered
    n = {m: int((cov >= m).sum()) for m in (8, 9, 10)}
    n_lo = int(cov.between(8, 9).sum())
    nested = [f"m ≥ 8 = all ({n[8]} days)", f"m ≥ 9 ({n[9]} days)", f"m ≥ 10 ({n[10]} days)"]
    test = [f"8–9 covered ({n_lo} days)", f"≥ 10 covered ({n[10]} days)", "difference (≥ 10 − 8–9)",
            "95% CI low", "95% CI high", "depends on m"]
    rows = {}
    for lab, rows_fn, col in M_HEADLINES:
        pdv = rows_fn(main).groupby("instance")[col].mean()
        g = group_diff(pdv, days)
        rows[lab] = [pdv[pdv.index.map(cov) >= m].mean() for m in (8, 9, 10)] + list(g.values)
    cols = pd.MultiIndex.from_tuples([("Nested day sets (mean over days)", c) for c in nested]
                                     + [("Test: ≥ 10 vs 8–9 covered", c) for c in test])
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols)
