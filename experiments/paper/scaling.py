"""
The scaling experiment (§5.4, Figure 4): loading, tables, numbers and figures.

100 synthetic days, 10 at each T = 15, 30, ..., 150 intermediaries (data/scaling_instances_v2), one
parameter setting per day (eps_bar = 3, kappa = 1), so a day is also an instance. Five methods, each with
8 h: the minimum-cost heuristic (the root of the branch-and-bound), the network-prioritized heuristic
(npm_capped), the exact algorithm of §4.1 branching on the largest violation (paper_bnb) or on a random
violating intermediary (paper_bnb_random), and the branch-and-price benchmark (lagrangian_bnp).

Sources (all under results/):
- case_study_scaling_v5: the original four-method jobs (VRP solutions; their B&B runs, which used the
  earlier node-selection rule, enter only `node_selection`).
- case_study_scaling_v5_methods: one-method reruns of npm_capped and lagrangian_bnp for every pair v5
  never ran or ran past 8 h (v5 checked the limit only between rounds).
- bestfirst/case_study_scaling_v5_methods: both B&B variants on all 100 days with best-first node
  selection, as in §4.1.
- pinned/case_study_scaling_v5_methods (December 2026): every timed method (npm_capped, the three B&B
  variants incl. paper_bnb_random_v2, lagrangian_bnp) on all 100 days, every task on one processor type
  (AMD EPYC 7502, 4 threads). Where a pinned run exists it is the run that counts; the earlier runs, on
  mixed hardware, are a fallback only for pairs the pinned run lacks (`Scaling.status.source` says which).

Every number quoted in §5.4 is a `Number` in `NUMBERS` (fn takes a `Scaling`); paper.ipynb exports them to
numbers.tex with the case-study numbers.
"""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.patches import Patch

from .data import REPO, RES, TAU
from .figures import DEEP, TITLE
from .stats import Number

V5 = RES / "case_study_scaling_v5"
RERUNS = RES / "case_study_scaling_v5_methods"
BESTFIRST = RES / "bestfirst" / "case_study_scaling_v5_methods"
PINNED = RES / "pinned" / "case_study_scaling_v5_methods"
# which run counts when a pair has several: the pinned run, else a rerun, else v5
SOURCE_PRIORITY = {"v5": 0, "rerun": 1, "pinned": 2}
INSTANCES = REPO / "data" / "scaling_instances_v2"
CASE_MAIN = RES / "bestfirst" / "case_study_v2_mill_main"

PRICE = 2_513_000          # IDR per ton, as in the case study
LIMIT = 8 * 3600           # seconds per method
N_DAYS = 100
K_TONS, EPS_BAR = 9.0, 3.0
BNB = ["paper_bnb", "paper_bnb_random"]
V2 = "paper_bnb_random_v2"      # largest raw-LP violation, random ties, no min-W^T re-optimization
ROOTS = BNB + [V2]              # B&B runs whose root is the minimum-cost heuristic
RUN_METHODS = ["npm_capped", "paper_bnb", "paper_bnb_random", V2, "lagrangian_bnp"]
METHODS = ["efficient"] + RUN_METHODS
FIG_METHODS = ["efficient", "npm_capped", "paper_bnb", "lagrangian_bnp"]   # random branching: section 7 only
EXACT = ["paper_bnb", "paper_bnb_random", V2, "lagrangian_bnp"]
LABELS = {"efficient": "Minimum-cost", "npm_capped": "Network-prioritized", "paper_bnb": "Exact (§4.1)",
          "paper_bnb_random": "Exact (§4.1), random branching",
          V2: "Exact (§4.1), raw-LP violation", "lagrangian_bnp": "Branch-and-price"}
# the case-study colours for the two heuristics (figures.GAP_BOXES)
COLORS = {"efficient": DEEP[0], "npm_capped": DEEP[2], "paper_bnb": DEEP[1], "lagrangian_bnp": DEEP[3],
          "paper_bnb_random": DEEP[4], V2: DEEP[5]}
MARKERS = {"efficient": "v", "npm_capped": "o", "paper_bnb": "s", "paper_bnb_random": "D", V2: "P", "lagrangian_bnp": "X"}
PAIRS = [("lagrangian_bnp", "paper_bnb"), ("paper_bnb", "npm_capped"), ("paper_bnb", "efficient"),
         ("npm_capped", "efficient"), ("lagrangian_bnp", "npm_capped"), ("paper_bnb_random", "paper_bnb")]


# ------------------------------------------------------------------------------------------- loading
def _load(path):
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _cpu(d):
    return ((d.get("experiment_metadata") or {}).get("environment") or {}).get("cpu_model")


def _row(job, inst, run, source, cpu_model=None):
    s = run["summary"]
    p = s["platform_solve_result"]
    usage = s.get("time_usage") or {}
    return dict(job=job, T=inst["n_intermediaries_level"], farmers=inst["n_farmers"],
                V=inst["total_quantity"] * PRICE, method=run["method"], termination=run["termination"],
                wall=run["wall_time"], source=source,
                profit=None if p is None else p["primary_result"]["platform_profit"],
                abs_gap=s["abs_gap"], eff_wall=s.get("efficient_wall_time"),
                eff_profit=s.get("forced_lower_bound") if s.get("efficient_set") is not None else None,
                ub=s["upper_bounds"][-1] if s.get("upper_bounds") else np.nan,
                cpu=run["cpu_time"], oracle_calls=s.get("total_oracle_calls"),
                lp_time=usage.get("solving"), tsp_time=usage.get("tsp"), cpu_model=cpu_model)


class Scaling:
    """All scaling runs and the tables derived from them.

    status: one row per (day, method), the run that counts (pinned if there is one, else a rerun, else a v5 run
    within 8 h), with state "solved" (proven optimal / heuristic finished) or "time limit".
    """

    kind = "scaling"

    def __init__(self):
        rows, days, vrps = [], [], []
        for job in range(N_DAYS):
            d = _load(V5 / f"job_{job}" / f"job_{job}.json.gz")
            if d is None:
                continue
            inst = d["instance"]
            days.append(dict(job=job, T=inst["n_intermediaries_level"], farmers=inst["n_farmers"],
                             name=inst["name"], sigma=inst["sigma"], tons=inst["total_quantity"]))
            vrp = [v for v in d["timing"]["vrp_solves"] if v.get("routes")][-1]
            vrps.append(dict(job=job, T=inst["n_intermediaries_level"], farmers=inst["n_farmers"],
                             trucks=vrp["n_vehicles_upper_bound"], proven=vrp["proven_optimal"],
                             mip_gap=(vrp["objective"] - vrp["best_bound"]) / vrp["objective"],
                             hours=d["timing"]["routing_wall_time"] / 3600))
            for run in d["runs"]:
                rows.append(_row(job, inst, run, "v5", _cpu(d)))
            for m in ["npm_capped", "lagrangian_bnp"]:
                one = _load(RERUNS / f"job_{job}" / f"job_{job}_{m}.json.gz")
                if one is not None and one["runs"]:
                    rows.append(_row(job, one["instance"], one["runs"][-1], "rerun", _cpu(one)))
            for m in BNB:
                one = _load(BESTFIRST / f"job_{job}" / f"job_{job}_{m}.json.gz")
                if one is not None and one["runs"]:
                    assert one["experiment_metadata"]["constants"]["node_selection"] == "best_bound"
                    rows.append(_row(job, one["instance"], one["runs"][-1], "rerun", _cpu(one)))
            for m in RUN_METHODS:
                one = _load(PINNED / f"job_{job}" / f"job_{job}_{m}.json.gz")
                if one is not None and one["runs"]:
                    assert one["experiment_metadata"]["constants"]["node_selection"] == "best_bound"
                    rows.append(_row(job, one["instance"], one["runs"][-1], "pinned", _cpu(one)))

        runs = pd.DataFrame(rows)
        for col in ["profit", "abs_gap", "eff_wall", "eff_profit", "ub", "oracle_calls", "lp_time", "tsp_time"]:
            runs[col] = pd.to_numeric(runs[col], errors="coerce")   # None in runs stopped at the limit
        v5_bnb = (runs.source == "v5") & runs.method.isin(BNB)
        self.oldrule = runs[v5_bnb].copy()                          # earlier node-selection rule
        runs = runs[~v5_bnb].reset_index(drop=True)
        self.days = pd.DataFrame(days)
        self.vrps = pd.DataFrame(vrps)
        # valid: within 8 h, or a rerun (limit enforced) that stopped at it, shortly after 8 h
        runs["valid"] = (runs.wall <= LIMIT) | (runs.source.isin(["rerun", "pinned"])
                                                & runs.termination.eq("time_limit"))
        # minimum-cost heuristic = the B&B root (identical in both variants); it counts if the root
        # finished within 8 h, even when the rest of that B&B run overshot
        roots = runs[runs.method.isin(ROOTS) & runs.eff_profit.notna() & (runs.eff_wall <= LIMIT)]
        self.root_spread = roots.groupby("job").eff_profit.agg(lambda p: p.max() - p.min()).max()
        roots = (roots.sort_values("source", key=lambda s: s.map(SOURCE_PRIORITY), kind="stable")
                 .drop_duplicates("job", keep="last")
                 .assign(method="efficient", termination="complete", wall=lambda d: d.eff_wall,
                         profit=lambda d: d.eff_profit, abs_gap=np.nan, ub=np.nan, valid=True,
                         oracle_calls=1.0, lp_time=np.nan, tsp_time=np.nan, cpu=np.nan))
        self.runs = pd.concat([runs, roots], ignore_index=True)

        valid = (self.runs[self.runs.valid].sort_values("source", key=lambda s: s.map(SOURCE_PRIORITY),
                                                        kind="stable")
                 .drop_duplicates(["job", "method"], keep="last"))
        grid = self.days[["job", "T", "farmers"]].merge(pd.DataFrame({"method": METHODS}), how="cross")
        st = grid.merge(valid, on=["job", "T", "farmers", "method"], how="left")
        st["state"] = np.select([st.termination.isin(["optimal", "complete"]), st.termination.eq("time_limit")],
                                ["solved", "time limit"], "missing")
        # minimum-cost has no run of its own: when every B&B run of a day reached 8 h before finishing
        # the root, the minimum-cost matching hit the time limit too
        bnb = self.runs[self.runs.method.isin(ROOTS)].assign(done=lambda d: d.eff_wall <= LIMIT,
                                                           hit=lambda d: d.wall >= LIMIT)
        g = bnb.groupby("job").agg(done=("done", "any"), hit=("hit", "any"))
        root_8h = g[g.hit & ~g.done].index
        st.loc[(st.method == "efficient") & (st.state == "missing") & st.job.isin(root_8h), "state"] = "time limit"
        assert (st.state != "missing").all(), st[st.state == "missing"][["job", "method"]]
        self.status = st
        self.solved = st[st.state == "solved"]
        self.unsolved = st[st.state == "time limit"]

        # optimum: the best profit among proven-optimal exact runs
        opt = self.solved[self.solved.method.isin(EXACT)]
        self.opt_spread = opt.groupby("job").profit.agg(lambda p: p.max() - p.min()).max()
        self.pstar = opt.groupby("job").profit.max().rename("opt")
        heur = (self.solved[self.solved.method.isin(["efficient", "npm_capped"])]
                .merge(self.pstar, left_on="job", right_index=True))
        heur["gap"] = ((heur.opt - heur.profit) / heur.V).clip(lower=0)   # -1e-9: solver tolerance
        eff_gap = heur[heur.method == "efficient"].set_index("job").gap
        self.inefficient = eff_gap[eff_gap > TAU].index
        self.gaps_known = heur                                       # every day with a known optimum
        self.gaps = heur[heur.job.isin(self.inefficient)]            # the inefficient ones
        both = self.solved[self.solved.method.isin(["efficient", "npm_capped"])].pivot(
            index="job", columns="method", values="profit").dropna()
        self.npm_minus_mincost = (both.npm_capped - both.efficient).min()
        # where the optimum is unknown: bound the NPM gap by the smallest proven upper bound
        self.ubar = st[st.state.isin(["solved", "time limit"])].groupby("job").ub.min()
        npm = self.solved[self.solved.method == "npm_capped"].set_index("job")
        bound = npm[~npm.index.isin(self.pstar.index)].join(self.ubar.rename("ubar"))
        bound["gap_bound"] = (bound.ubar - bound.profit) / bound.V
        self.bound = bound

    # --------------------------------------------------------------------------------------- tables
    def counts(self) -> pd.DataFrame:
        """Days solved / at the time limit, per T and method, with the farmer range."""
        farm = self.days.groupby("T").farmers.agg(lambda f: f"{f.min()}–{f.max()}").rename(("", "farmers"))
        c = (self.status.pivot_table(index="T", columns=["method", "state"], values="job", aggfunc="count",
                                     fill_value=0)
             .reindex(columns=pd.MultiIndex.from_product([METHODS, ["solved", "time limit"]]), fill_value=0))
        c.columns = pd.MultiIndex.from_tuples([(LABELS[m], s) for m, s in c.columns])
        return pd.concat([farm, c], axis=1)

    def reach(self) -> pd.DataFrame:
        """Largest day solved per method."""
        fin, unf = self.solved.groupby("method"), self.unsolved.groupby("method")
        all_T = self.status.assign(ok=self.status.state.eq("solved")).groupby(["method", "T"]).ok.all()
        return pd.DataFrame({
            "days solved": fin.size(),
            "most farmers solved": fin.farmers.max(),
            "fewest farmers not finished": unf.farmers.min(),
            "largest T solved": fin["T"].max(),
            "largest T with all 10 solved": all_T[all_T].reset_index().groupby("method")["T"].max(),
        }).reindex(METHODS).rename(index=LABELS)

    @staticmethod
    def _gap_stats(g: pd.Series) -> pd.Series:
        return pd.Series({"days": len(g), "optimal (%)": 100 * (g <= TAU).mean(), "mean": 100 * g.mean(),
                          "median": 100 * g.median(), "P95": 100 * g.quantile(0.95), "max": 100 * g.max()})

    def gap_summary(self) -> pd.DataFrame:
        """Heuristic gaps (% of V) over the days with a known optimum, and over the inefficient ones."""
        out = pd.concat({"known optimum": self.gaps_known.groupby("method").gap.apply(self._gap_stats).unstack(),
                         "inefficient": self.gaps.groupby("method").gap.apply(self._gap_stats).unstack()},
                        names=["days", "method"])
        out["days"] = out["days"].astype(int)
        return out.rename(index=LABELS, level="method")

    def gap_by_T(self, inefficient_only: bool) -> pd.DataFrame:
        d = self.gaps if inefficient_only else self.gaps_known
        t = d.groupby(["T", "method"]).gap.apply(self._gap_stats).unstack()
        t["days"] = t["days"].astype(int)
        return t.rename(index=LABELS, level="method").unstack("method")

    def speedups(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Runtime ratios (slower / faster) on the days both methods solved: summary, median by T, days by T."""
        wall = self.solved.pivot(index="job", columns="method", values="wall")
        T_of = self.days.set_index("job")["T"]
        levels = sorted(self.days["T"].unique())
        summary, med, n = [], {}, {}
        for slow, fast in PAIRS:
            r = (wall[slow] / wall[fast]).dropna()
            name = f"{LABELS[slow]} / {LABELS[fast]}"
            summary.append({"pair": name, "days": len(r), "median": r.median(),
                            "geometric mean": np.exp(np.log(r).mean()), "min": r.min(), "max": r.max()})
            g = r.groupby(T_of.reindex(r.index))
            med[name], n[name] = g.median(), g.size()
        dash = lambda f: (lambda x: "–" if pd.isna(x) else f(x))
        med = pd.DataFrame(med).T.reindex(columns=levels).map(dash(lambda x: f"{x:.1f}"))
        n = pd.DataFrame(n).T.reindex(columns=levels).map(dash(lambda x: f"{int(x)}"))
        return pd.DataFrame(summary).set_index("pair"), med, n

    def ratio(self, slow: str, fast: str, col: str = "wall") -> pd.Series:
        t = self.solved.pivot(index="job", columns="method", values=col)
        return (t[slow] / t[fast]).dropna()

    def node_selection(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Best-first (reruns) vs the earlier largest-violation node selection (v5), per B&B variant."""
        new = self.runs[self.runs.method.isin(BNB) & (self.runs.source == "rerun")]
        cmp = self.oldrule.merge(new, on=["job", "T", "method"], suffixes=("_old", "_new"))
        ok = lambda t, w: t.eq("optimal") & (w <= LIMIT)
        cmp["solved_old"] = ok(cmp.termination_old, cmp.wall_old)
        cmp["solved_new"] = ok(cmp.termination_new, cmp.wall_new)
        solved = cmp.groupby(["method", "T"]).apply(lambda g: pd.Series({
            "both": int((g.solved_old & g.solved_new).sum()),
            "only best-first": int((g.solved_new & ~g.solved_old).sum()),
            "only largest violation": int((g.solved_old & ~g.solved_new).sum())}), include_groups=False)
        solved = solved.unstack(0).fillna(0).astype(int).rename(columns=LABELS, level=1)
        both = cmp[cmp.solved_old & cmp.solved_new].copy()
        both["same optimal profit"] = (both.profit_old - both.profit_new).abs() <= 1e-6 * both.V_old
        both["same oracle calls"] = both.oracle_calls_old == both.oracle_calls_new
        both["ratio"] = both.wall_old / both.wall_new
        agree = (both.groupby("method")[["same optimal profit", "same oracle calls"]].sum()
                 .assign(days=both.groupby("method").size()).astype(int).rename(index=LABELS))
        short = lambda c: "Intel" if isinstance(c, str) and "Intel" in c else ("AMD" if isinstance(c, str) else "?")
        both["processors (old → new)"] = both.cpu_model_old.map(short) + " → " + both.cpu_model_new.map(short)
        by_cpu = (both.groupby("processors (old → new)").ratio.describe()[["count", "50%", "min", "max"]]
                  .rename(columns={"count": "days", "50%": "median ratio (old / new)"}))
        by_cpu["days"] = by_cpu["days"].astype(int)
        return solved, agree, by_cpu

    def branching(self) -> pd.DataFrame:
        """The three B&B variants per T: days solved within 8 h, and on the days a variant and largest-violation
        branching (paper_bnb) both solve, the median runtime ratio (variant / paper_bnb) and the median ratio of
        oracle calls."""
        bnb = self.status[self.status.method.isin(ROOTS)]
        ok = bnb[bnb.state == "solved"]
        solved = ok.groupby(["T", "method"]).size().unstack(fill_value=0).reindex(columns=ROOTS, fill_value=0)
        solved.columns = [f"solved, {LABELS[m].split(', ')[-1] if ', ' in LABELS[m] else 'largest violation'}"
                          for m in ROOTS]
        wall = ok.pivot(index="job", columns="method", values="wall")
        calls = ok.pivot(index="job", columns="method", values="oracle_calls")
        T = self.days.set_index("job")["T"]
        out = [solved]
        for m, name in [("paper_bnb_random", "random"), (V2, "raw-LP violation")]:
            both = wall[["paper_bnb", m]].dropna().index
            r = (wall.loc[both, m] / wall.loc[both, "paper_bnb"]).groupby(T[both])
            c = (calls.loc[both, m] / calls.loc[both, "paper_bnb"]).groupby(T[both])
            out += [r.median().rename(f"{name} / largest: runtime, median"),
                    c.median().rename(f"{name} / largest: oracle calls, median")]
        return pd.concat(out, axis=1)

    def runtime_drivers(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fits of log wall time on log T and log |F|; where the time goes."""
        def fit(d, cols):
            y = np.log(d.wall)
            X = np.column_stack([np.ones(len(d))] + [np.log(d[c].astype(float)) for c in cols])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            return 1 - (y - X @ b).var() / y.var(), b[1:]

        fits = []
        for m in METHODS:
            d = self.solved[self.solved.method == m]
            if len(d) < 10:
                continue
            r2_t, _ = fit(d, ["T"])
            r2_f, _ = fit(d, ["farmers"])
            r2_tf, (e_t, e_f) = fit(d, ["T", "farmers"])
            fits.append({"method": LABELS[m], "days": len(d), "R² (T)": r2_t, "R² (|F|)": r2_f,
                         "R² (both)": r2_tf, "elasticity T": e_t, "elasticity |F|": e_f})
        work = self.status[self.status.method.isin(RUN_METHODS)]
        time = work.groupby("method").apply(lambda g: pd.Series({
            "runs": len(g), "LP share": (g.lp_time / g.wall).median(), "TSP share": (g.tsp_time / g.wall).median(),
            "oracle calls (median)": g.oracle_calls.median(), "oracle calls (max)": g.oracle_calls.max()}),
            include_groups=False).reindex(RUN_METHODS).rename(index=LABELS)
        return pd.DataFrame(fits).set_index("method"), time

    def vrp_quality(self) -> pd.DataFrame:
        return self.vrps.groupby("T").agg(
            farmers=("farmers", lambda f: f"{f.min()}–{f.max()}"), trucks=("trucks", "median"),
            proven_optimal=("proven", "mean"), median_gap=("mip_gap", "median"), max_gap=("mip_gap", "max"),
            median_hours=("hours", "median"))

    def inefficiency_drivers(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Case study vs scaling on the quantities behind an inefficient optimum (eps_bar = 3, kappa = 1)."""
        def features(n, sigma, q):
            ids = list(sigma)
            k0 = math.ceil(q / K_TONS - 1e-9)
            eff = set(sorted(ids, key=sigma.get)[:k0])
            rho = {t: n.get(t, 0) + min(EPS_BAR, q - n.get(t, 0)) for t in ids}
            return dict(T=len(ids), k0=k0, active=np.mean([n.get(t, 0) > 0 for t in ids]),
                        high_share=np.mean([rho[t] >= K_TONS for t in ids]),
                        outsiders_high=sum(rho[t] >= K_TONS for t in ids if t not in eff))

        setting = {"eps_bar": EPS_BAR, "kappa_dev": 1.0, "kappa_cost": 1.0}
        case = []
        for f in sorted(CASE_MAIN.glob("*.json.gz")):
            d = _load(f)
            inst = d["instance"]
            run = next(r for r in d["runs"] if r["scenario"] == setting)
            case.append(features(inst["n"], inst["sigma"], inst["tons"])
                        | dict(inefficient=(run["opt"]["profit"] - run["eff"]["profit"]) / inst["fruit_value"] > TAU))
        case = pd.DataFrame(case)
        scal = []
        known_days = set(self.gaps_known[self.gaps_known.method == "efficient"].job)   # optimum and root known
        for _, day in self.days.iterrows():
            y = yaml.safe_load(open(INSTANCES / f"{day['name']}.yaml"))
            n = {}
            for fa in y["farmers"]:
                n[fa["intermediary_id"]] = n.get(fa["intermediary_id"], 0) + fa["quantity"]
            scal.append(features(n, day.sigma, day.tons)
                        | dict(inefficient=float(day.job in self.inefficient) if day.job in known_days else np.nan))
        scal = pd.DataFrame(scal)
        cols = ["active", "high_share", "outsiders_high", "k0", "inefficient"]
        comparison = pd.concat([case[cols].astype(float).mean().rename("case study")], axis=1).join(
            scal.groupby("T")[cols].mean().T)
        comparison.index = ["share of trucks active", "share with ρ_t ≥ K", "outsiders with ρ_t ≥ K",
                            "k0 trucks", "share inefficient"]
        split = {}
        for name, d in [("case study", case), ("scaling (optimum known)", scal.dropna(subset=["inefficient"]))]:
            g = d.groupby(d.outsiders_high > 0).inefficient.agg(["mean", "size"])
            g.index = ["no outsider with ρ_t ≥ K", "at least one"]
            split[name] = g.rename(columns={"mean": "share inefficient", "size": "days"})
        return comparison, pd.concat(split, axis=1)


@lru_cache(maxsize=1)
def load() -> Scaling:
    return Scaling()


# ------------------------------------------------------------------------------------------ numbers
def _all_solved_T(s: Scaling, m: str) -> float:
    ok = s.status[s.status.method == m].assign(ok=lambda d: d.state.eq("solved")).groupby("T").ok.all()
    return float(ok[ok].index.max()) if ok.any() else np.nan


def _max_farmers(s: Scaling, m: str) -> float:
    return float(s.solved[s.solved.method == m].farmers.max())


def _gap(s: Scaling, m: str, stat: str, inefficient_only=True) -> float:
    g = (s.gaps if inefficient_only else s.gaps_known)
    g = g[g.method == m].gap
    return {"max": g.max(), "median": g.median(), "optimal": (g <= TAU).mean()}[stat]


def _median_ratio(s: Scaling, slow: str, fast: str, col="wall") -> float:
    return float(s.ratio(slow, fast, col).median())


SC = frozenset({"scaling"})
NUMBERS = [
    Number("scal_days", "scalDays", "§5.4", "Synthetic days (10 per T)", lambda s: float(len(s.days)), unit="int", applies=SC),
    Number("scal_mincost_all_T", "scalMinCostAllT", "§5.4", "Largest T with all 10 days solved: minimum-cost",
           lambda s: _all_solved_T(s, "efficient"), unit="int", applies=SC),
    Number("scal_npm_all_T", "scalNpmAllT", "§5.4", "Largest T with all 10 days solved: network-prioritized",
           lambda s: _all_solved_T(s, "npm_capped"), unit="int", applies=SC),
    Number("scal_exact_all_T", "scalExactAllT", "§5.4", "Largest T with all 10 days solved: exact (§4.1)",
           lambda s: _all_solved_T(s, "paper_bnb"), unit="int", applies=SC),
    Number("scal_bnp_all_T", "scalBnpAllT", "§5.4", "Largest T with all 10 days solved: branch-and-price",
           lambda s: _all_solved_T(s, "lagrangian_bnp"), unit="int", applies=SC),
    Number("scal_mincost_max_F", "scalMinCostMaxF", "§5.4", "Most farmers on a day solved: minimum-cost",
           lambda s: _max_farmers(s, "efficient"), unit="int", applies=SC),
    Number("scal_npm_max_F", "scalNpmMaxF", "§5.4", "Most farmers on a day solved: network-prioritized",
           lambda s: _max_farmers(s, "npm_capped"), unit="int", applies=SC),
    Number("scal_exact_max_F", "scalExactMaxF", "§5.4", "Most farmers on a day solved: exact (§4.1)",
           lambda s: _max_farmers(s, "paper_bnb"), unit="int", applies=SC),
    Number("scal_bnp_max_F", "scalBnpMaxF", "§5.4", "Most farmers on a day solved: branch-and-price",
           lambda s: _max_farmers(s, "lagrangian_bnp"), unit="int", applies=SC),
    Number("scal_n_known", "scalNKnown", "§5.4", "Days with a known optimum", lambda s: float(len(s.pstar)),
           unit="int", applies=SC),
    Number("scal_n_ineff", "scalNIneff", "§5.4", "Days with a known, inefficient optimum",
           lambda s: float(len(s.inefficient)), unit="int", applies=SC),
    Number("scal_npm_optimal_known", "scalNpmOptimalKnown", "§5.4", "NPM within τ of Π*, days with a known optimum",
           lambda s: _gap(s, "npm_capped", "optimal", False), applies=SC),
    Number("scal_npm_optimal_ineff", "scalNpmOptimalIneff", "§5.4", "NPM within τ of Π*, inefficient days",
           lambda s: _gap(s, "npm_capped", "optimal"), applies=SC),
    Number("scal_npm_max_gap", "scalNpmMaxGap", "§5.4", "Largest NPM gap (Π* − Π_NPM)/V, inefficient days",
           lambda s: _gap(s, "npm_capped", "max"), decimals=3, applies=SC),
    Number("scal_mincost_max_gap", "scalMinCostMaxGap", "§5.4", "Largest minimum-cost gap, inefficient days",
           lambda s: _gap(s, "efficient", "max"), decimals=3, applies=SC),
    Number("scal_npm_bound_median", "scalNpmBoundMedian", "§5.4", "Median bound on the NPM gap, optimum unknown",
           lambda s: s.bound.gap_bound.median(), decimals=3, applies=SC),
    Number("scal_npm_bound_max", "scalNpmBoundMax", "§5.4", "Largest bound on the NPM gap, optimum unknown",
           lambda s: s.bound.gap_bound.max(), decimals=3, applies=SC),
    Number("scal_speedup_exact_npm", "scalSpeedupExactNpm", "§5.4", "Median runtime ratio exact / NPM (days both solve)",
           lambda s: _median_ratio(s, "paper_bnb", "npm_capped"), unit="x", applies=SC),
    Number("scal_speedup_exact_mincost", "scalSpeedupExactMinCost", "§5.4", "Median runtime ratio exact / minimum-cost",
           lambda s: _median_ratio(s, "paper_bnb", "efficient"), unit="x", applies=SC),
    Number("scal_speedup_npm_mincost", "scalSpeedupNpmMinCost", "§5.4", "Median runtime ratio NPM / minimum-cost",
           lambda s: _median_ratio(s, "npm_capped", "efficient"), unit="x", applies=SC),
    Number("scal_speedup_bnp_exact", "scalSpeedupBnpExact", "§4.1, §5.4", "Median runtime ratio branch-and-price / exact",
           lambda s: _median_ratio(s, "lagrangian_bnp", "paper_bnb"), unit="x", applies=SC),
    Number("scal_calls_bnp_exact", "scalCallsBnpExact", "§4.1, §5.4", "Median oracle-call ratio branch-and-price / exact",
           lambda s: _median_ratio(s, "lagrangian_bnp", "paper_bnb", "oracle_calls"), unit="x", applies=SC),
    Number("scal_random_vs_max", "scalRandomVsMax", "§5.4", "Median runtime ratio random / largest-violation branching",
           lambda s: _median_ratio(s, "paper_bnb_random", "paper_bnb"), unit="x", decimals=2, applies=SC),
]
BY_KEY = {n.key: n for n in NUMBERS}


def evaluate(s: Scaling, numbers=NUMBERS) -> pd.Series:
    return pd.Series({n.key: n.fn(s) for n in numbers})


def numbers_table(s: Scaling, numbers=NUMBERS) -> pd.DataFrame:
    vals = evaluate(s, numbers)
    return pd.DataFrame({"where": [n.where for n in numbers], "number": [n.label for n in numbers],
                         "value": [n.fmt(vals[n.key]) for n in numbers],
                         "macro": ["\\" + n.macro for n in numbers]}, index=[n.key for n in numbers])


# ------------------------------------------------------------------------------------------ figures
GAP_TICKS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
F_TICKS = [30, 60, 100, 200, 500]


def _band():
    """Unfinished runs go in a band above the 8 h line, one row per method; returns (rows, label y)."""
    band = {m: LIMIT / 60 * 1.7 * 1.35 ** i for i, m in enumerate(FIG_METHODS)}
    return band, np.sqrt(band[FIG_METHODS[0]] * band[FIG_METHODS[-1]])


def _runtime_axis(ax, mid, xlabel):
    ax.axhline(LIMIT / 60, color="0.55", lw=0.8, ls=":", zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 60, 480, mid], ["6 s", "1 min", "10 min", "1 h", "8 h", "> 8 h"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Wall time")
    ax.set_title("Runtime", fontsize=TITLE)


def _gap_axis(ax, xlabel):
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(-0.001, None)
    ax.set_yticks(GAP_TICKS, [f"{t:g}" for t in GAP_TICKS])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Gap to $\Pi^\star$ (% of $V$)")
    ax.set_title("Heuristic Gap", fontsize=TITLE)


def _hollow(color="0.35"):
    return plt.Line2D([], [], ls="none", marker="o", markersize=5, markerfacecolor="none",
                      markeredgecolor=color, markeredgewidth=0.8)


def fig4(s: Scaling):
    """Figure 4: runtime (left) and heuristic gap (right) against the number of farmers |F|.

    Runtime: filled = solved within 8 h; hollow, in the band above the 8 h line = not finished.
    Gap: one dumbbell per inefficient day with a known optimum (minimum-cost and NPM, joined); hollow
    circles bound the NPM gap where the optimum is unknown."""
    band, mid = _band()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    for m in FIG_METHODS:
        d = s.solved[s.solved.method == m]
        axL.scatter(d.farmers, d.wall / 60, s=14, marker=MARKERS[m], color=COLORS[m], alpha=0.85,
                    linewidths=0.3, edgecolors="white", label=LABELS[m])
        u = s.unsolved[s.unsolved.method == m]
        axL.scatter(u.farmers, np.full(len(u), band[m]), s=14, marker=MARKERS[m], facecolors="none",
                    edgecolors=COLORS[m], linewidths=0.8, alpha=0.85)
    _runtime_axis(axL, mid, "Farmers $|F|$")
    axL.set_xscale("log")
    axL.set_xticks(F_TICKS, [str(t) for t in F_TICKS])
    axL.minorticks_off()
    handles, labels = axL.get_legend_handles_labels()

    pair = s.gaps.pivot(index="job", columns="method", values="gap").join(s.days.set_index("job").farmers).dropna()
    for _, r in pair.iterrows():
        axR.plot([r.farmers, r.farmers], [100 * r.efficient, 100 * r.npm_capped], color="0.75", lw=0.8, zorder=1)
    for m, z in [("efficient", 2), ("npm_capped", 3)]:
        axR.scatter(pair.farmers, 100 * pair[m], s=16, marker=MARKERS[m], color=COLORS[m], zorder=z)
    axR.scatter(s.bound.farmers, 100 * s.bound.gap_bound, s=16, marker=MARKERS["npm_capped"], facecolors="none",
                edgecolors=COLORS["npm_capped"], linewidths=0.8, zorder=2)
    _gap_axis(axR, "Farmers $|F|$")
    axR.set_xscale("log")
    axR.set_xticks(F_TICKS, [str(t) for t in F_TICKS])
    axR.minorticks_off()
    fig.legend(handles + [_hollow(), _hollow(COLORS["npm_capped"])],
               labels + ["Not finished in 8 h", "Upper bound on gap"], loc="outside lower center", ncol=3)
    sns.despine(fig)
    return fig, pair


def _boxes(ax, data, positions, color, hollow=False, width=2.4, max_y=None, zero_bar=False):
    """Boxes as in Figure 3: P25-P75, whiskers P5-P95, an x at the maximum (at max_y[i] if given, e.g. the
    '> 8 h' row when the maximum is an unfinished run); zero_bar: a box collapsed at zero is a thick bar."""
    stats = []
    for d in data:
        q = np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])
        stats.append({"whislo": q[0], "q1": q[1], "med": q[2], "q3": q[3], "whishi": q[4], "fliers": []})
    edge = color if hollow else "0.25"
    ax.bxp(stats, positions=positions, widths=width, showfliers=False, patch_artist=True, manage_ticks=False,
           boxprops={"facecolor": "none" if hollow else color, "edgecolor": edge, "linewidth": 0.7},
           medianprops={"color": color if hollow else "0.1", "linewidth": 1},
           whiskerprops={"color": edge, "linewidth": 0.7}, capprops={"color": edge, "linewidth": 0.7})
    ys = [max(d) for d in data] if max_y is None else max_y
    ax.scatter(positions, ys, marker="x", s=14, color=color, linewidths=1.0, zorder=3)
    if zero_bar:
        for p, st in zip(positions, stats):
            if st["q3"] < 100 * TAU:
                ax.plot([p - width / 2, p + width / 2], [0, 0], color=color, lw=4, solid_capstyle="butt", zorder=4)


def fig4_by_T(s: Scaling):
    """Figure 4 against T, as boxes (Figure 3's convention). Runtime: one box per method and T over all ten
    days, unfinished runs counted at 8 h (their maximum's cross on the '> 8 h' row); no box where fewer than
    half finished (hollow markers on the '> 8 h' row instead). Gap: minimum-cost and NPM over the inefficient
    days with a known optimum; hollow boxes: the NPM upper bound where the optimum is unknown."""
    band, mid = _band()
    levels = sorted(s.days["T"].unique())
    jit = dict(zip(s.days.job, np.random.default_rng(0).uniform(-1.2, 1.2, len(s.days))))
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    off = dict(zip(FIG_METHODS, np.linspace(-4.8, 4.8, len(FIG_METHODS))))
    for m in FIG_METHODS:
        data, pos, top, no_box = [], [], [], []
        for t in levels:
            w = s.solved[(s.solved.method == m) & (s.solved["T"] == t)].wall / 60
            n_u = len(s.unsolved[(s.unsolved.method == m) & (s.unsolved["T"] == t)])
            if len(w) >= n_u and len(w) > 0:   # at least half finished: the median is known
                data.append(np.r_[w.values, np.full(n_u, LIMIT / 60)])
                pos.append(t + off[m])
                top.append(band[m] if n_u else w.max())
            else:
                no_box.append(t)
        _boxes(axL, data, pos, COLORS[m], max_y=top)
        u = s.unsolved[(s.unsolved.method == m) & s.unsolved["T"].isin(no_box)]
        axL.scatter(u["T"] + off[m] + u.job.map(jit) * 0.6, np.full(len(u), band[m]), s=14, marker=MARKERS[m],
                    facecolors="none", edgecolors=COLORS[m], linewidths=0.7, alpha=0.85)
    _runtime_axis(axL, mid, "Intermediaries $T$")
    axL.set_xticks(levels, [str(t) for t in levels])
    axL.minorticks_off()

    pairT = s.gaps.pivot(index="job", columns="method", values="gap").join(s.days.set_index("job")["T"]).dropna()
    for m, g, tt, hollow, dx in [("efficient", pairT.efficient, pairT["T"], False, -2.6),
                                 ("npm_capped", pairT.npm_capped, pairT["T"], False, 0.0),
                                 ("npm_capped", s.bound.gap_bound, s.bound["T"], True, 2.6)]:
        data, pos = [], []
        for t in levels:
            v = 100 * g[tt == t]
            if len(v):
                data.append(v.values)
                pos.append(t + dx)
        _boxes(axR, data, pos, COLORS[m], hollow=hollow, zero_bar=not hollow)
    _gap_axis(axR, "Intermediaries $T$")
    axR.set_xticks(levels, [str(t) for t in levels])
    axR.minorticks_off()
    handles = [Patch(facecolor=COLORS[m], edgecolor="0.25") for m in FIG_METHODS]
    handles += [_hollow(), plt.Line2D([], [], marker="x", color="0.25", ls="none", markersize=4),
                Patch(facecolor="none", edgecolor=COLORS["npm_capped"])]
    labels = [LABELS[m] for m in FIG_METHODS] + ["Not finished in 8 h", "Maximum", "Upper bound on gap"]
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    sns.despine(fig)
    return fig
