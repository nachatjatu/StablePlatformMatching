"""
Where every run behind the paper lives, and one way to load each of them.

A *variant* is one column of a robustness table: a set of results plus a filter on its days. Every variant
loads into a `Run` with the same tables (`runs`, `inter`, `farmers`), so every statistic in `stats.py` and
every figure in `figures.py` works on any of them. Variants that only carry some of the tables (the
fractional runs carry no intermediary rows; the pipeline-sensitivity runs only kappa = 1) have `kind` set,
and statistics declare which kinds they apply to.

Tables come from `experiments/case_study/build_tables.py` (results/tables/<run>/). Build them with

    python experiments/case_study/build_tables.py --results results/<run> --out results/tables/<run>
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
TABLES = RES / "tables"
OUT = RES / "paper"                       # numbers.json, numbers.tex, robustness tables
FIG = REPO / "figures" / "paper"          # the paper's figures; robustness versions in FIG / "robustness"
COVERAGE = REPO / "data" / "case_study_v2_coverage.json"

TAU = 1e-5                                # efficient/inefficient threshold on (Pi* - Pi_eff) / V
KEY = ["instance", "eps_bar", "kappa_dev", "kappa_cost"]
# The paper uses kappa_dev, kappa_cost in {0.5, 1, 2}: the runs also solved 1.5, which every variant drops on load
# (9 eps_bar x 3 x 3 = 81 parameter settings per day).
KAPPAS = (0.5, 1.0, 2.0)
# B&B results come from the best-first reruns (node_selection = "best_bound", December 2026, branch best-first):
# results/bestfirst/<run>, tables in results/tables/bestfirst/<run>. They reproduce the earlier max-violation runs
# (results/archive_maxviolation_2026-12/<run>) exactly: same Pi*, y*, y_ref and y_eff in every scenario, welfare to 1e-7 V.
BF = "bestfirst/"
MAIN = "main"                             # the variant every paper number and figure is computed on


# ----------------------------------------------------------------------------------------------- days
def covered_days() -> pd.DataFrame:
    """Per day: covered trucks after S5 (the protocol's m) and the block of consecutive calendar days."""
    days = json.loads(COVERAGE.read_text())["days"]
    d = pd.DataFrame({"covered": {k: len(v) for k, v in days.items()}})
    d.index.name = "instance"
    dates = pd.to_datetime(d.index.to_series())
    d["block"] = (dates.sort_values().diff().dt.days > 1).cumsum().reindex(dates.index).to_numpy()
    return d


# ------------------------------------------------------------------------------------------------ Run
@dataclass
class Run:
    """One variant: its tables, already restricted to its days, with the derived columns used everywhere."""
    name: str
    label: str
    kind: str                  # "full" (all tables), "frac" (runs only, fractional), "sens" (runs only, kappa = 1)
    group: str                 # column group in the robustness tables
    runs: pd.DataFrame
    tables: Path | None = None
    days: pd.Index | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_days(self) -> int:
        return self.runs.instance.nunique()

    @property
    def k1(self) -> pd.DataFrame:
        """kappa_dev = kappa_cost = 1: one scenario per (day, eps_bar)."""
        r = self.runs
        return r[(r.kappa_dev == 1) & (r.kappa_cost == 1)]

    @cached_property
    def inter(self) -> pd.DataFrame:
        if self.kind != "full":
            raise LookupError(f"{self.name}: no intermediary table")
        i = pd.read_csv(self.tables / "intermediaries.csv.gz", float_precision="round_trip")
        i = i.merge(self.runs[KEY + ["V", "inefficient", "price_per_ton"]], on=KEY)   # also applies the day filter
        # rho_t = n_t + min(eps_t, Q - n_t) is stored as a float sum, so a value that is exactly 5, 9 or 12 t can sit
        # ~1e-12 below it; round so the >= cut-offs in stats.py count it on the right side
        i["rho_t"] = i.rho_t.round(6)
        return i

    @cached_property
    def farmers(self) -> pd.DataFrame:
        if self.kind != "full":
            raise LookupError(f"{self.name}: no farmer table")
        f = pd.read_csv(self.tables / "farmers.csv.gz", float_precision="round_trip")
        return f[f.instance.isin(self.runs.instance.unique())]

    @cached_property
    def instances(self) -> pd.DataFrame:
        if self.kind != "full":
            raise LookupError(f"{self.name}: no instance table")
        i = pd.read_csv(self.tables / "instances.csv.gz", float_precision="round_trip")
        return i[i.instance.isin(self.runs.instance.unique())]


def _derive(runs: pd.DataFrame) -> pd.DataFrame:
    runs = runs.copy()
    if "gain" in runs:
        runs["inefficient"] = runs.gain > TAU
    for col in ["profit_opt", "WF_min", "WF_max", "WT_min", "WT_max", "WF_ref", "WT_ref"]:
        if col in runs:
            runs[col + "_share"] = runs[col] / runs.V
    for h, col in [("eff", "profit_eff"), ("npm", "profit_npm"), ("npmc", "profit_npm_capped")]:
        if col in runs:
            runs[f"gap_{h}"] = (runs.profit_opt - runs[col]) / runs.V
    return runs


def _restrict(runs: pd.DataFrame, min_covered: int | None) -> pd.DataFrame:
    if min_covered is None:
        return runs
    cov = covered_days().covered
    return runs[runs.instance.map(cov) >= min_covered]


def load_tables(name, label, folder, group, min_covered=None, tables=None) -> Run:
    path = RES / tables if tables else TABLES / folder
    if not (path / "runs.csv.gz").exists():
        raise FileNotFoundError(f"{path}: run build_tables.py on results/{folder}")
    runs = pd.read_csv(path / "runs.csv.gz", float_precision="round_trip")
    runs = runs[runs.kappa_dev.isin(KAPPAS) & runs.kappa_cost.isin(KAPPAS)]
    runs = _derive(_restrict(runs, min_covered))
    return Run(name, label, "full", group, runs, tables=path)


def load_frac(name, label, folder, whole: Run) -> Run:
    """Fractional runs: profit and farmer welfare of the fractional optimum, on the whole-farmer run's scenarios."""
    rows = []
    for path in sorted((RES / folder).glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            job = json.load(file)
        for r in job["runs"]:
            f = r["frac"]
            # welfare as the main run (build_tables): the reference is the max-W_T tie-break, so
            # WF_ref = WF_min; schema-1 files lack it, and their arbitrary-optimum welfare is not comparable
            mi, mf = f.get("max_intermediary_welfare"), f.get("max_farmer_welfare")
            nan = float("nan")
            rows.append({"instance": job["instance"]["name"], **r["scenario"], "status": f["status"],
                         "profit_opt": f["profit"],
                         "WF_ref": mi["farmer_welfare"] if mi else nan, "WT_ref": mi["intermediary_welfare"] if mi else nan,
                         "WF_min": mi["farmer_welfare"] if mi else nan, "WF_max": mf["farmer_welfare"] if mf else nan,
                         "WT_min": mf["intermediary_welfare"] if mf else nan, "WT_max": mi["intermediary_welfare"] if mi else nan})
    frac = pd.DataFrame(rows).merge(whole.runs[KEY + ["V", "price_per_ton", "n_farmers", "tons"]], on=KEY,
                                    validate="one_to_one")
    return Run(name, label, "frac", "fractional", _derive(frac))


def load_sens(name, label, csv, set_name) -> Run:
    """Pipeline-sensitivity runs (kappa = 1 only), from experiments/case_study/sensitivity.py's table."""
    s = pd.read_csv(RES / csv)
    s = s[s.set == set_name].rename(columns={"day": "instance", "profit": "profit_opt", "fruit_value": "V",
                                             "p": "price_per_ton"})
    s["kappa_dev"] = s["kappa_cost"] = 1.0
    return Run(name, label, "sens", "pipeline", _derive(s))


# ------------------------------------------------------------------------------------------- registry
# (name, label, column group, loader). Order = column order in the robustness tables.
SENS_SETS = [("rate", "18.2 min/t"), ("hinge", "hinge fit"), ("nolandcover", "no land-cover rules"),
             ("q080", "tons ×0.8"), ("q090", "tons ×0.9"), ("q110", "tons ×1.1")]
RESTRICTED = [(f"{mode}_{act}", f"{mode.replace('_', ' + ')}, {act}", f"{BF}case_study_v2_mill_main_{mode}_{act}")
              for mode in ["match", "match_stability", "drop"] for act in ["covered", "collecting"]]


def variant_specs():
    specs = [
        (MAIN, "mill_main (main)", "mills", lambda: load_tables(MAIN, "mill_main", BF + "case_study_v2_mill_main", "mills")),
        # display ids: mill_alt1 = results' mill_7, mill_alt2 = results' mill_alt (raw folders keep the old ids)
        ("mill_alt1", "mill_alt1", "mills", lambda: load_tables("mill_alt1", "mill_alt1", BF + "case_study_v2", "mills")),
        ("mill_alt2", "mill_alt2", "mills",
         lambda: load_tables("mill_alt2", "mill_alt2", BF + "case_study_v2_mill_alt", "mills")),
        ("m9", "m ≥ 9 (94 days)", "days",
         lambda: load_tables("m9", "m ≥ 9", BF + "case_study_v2_mill_main", "days", min_covered=9)),
        ("m10", "m ≥ 10 (61 days)", "days",
         lambda: load_tables("m10", "m ≥ 10", BF + "case_study_v2_mill_main", "days", min_covered=10)),
        ("frac", "fractional", "fractional",
         lambda: load_frac("frac", "fractional", BF + "case_study_v2_mill_main_frac", get(MAIN))),  # schema 2: welfare tie-breaks
    ]
    specs += [(f"sens_{k}", lab, "pipeline",
               lambda k=k, lab=lab: load_sens(f"sens_{k}", lab, BF + "sensitivity_kappa1_mill_main.csv", k))
              for k, lab in SENS_SETS]
    specs += [(n, lab, "restricted", lambda n=n, lab=lab, f=f: load_tables(n, lab, f, "restricted"))
              for n, lab, f in RESTRICTED]
    return specs


_LOADED: dict[str, Run] = {}


def get(name: str) -> Run:
    if name not in _LOADED:
        loader = {n: f for n, _, _, f in variant_specs()}[name]
        _LOADED[name] = loader()
    return _LOADED[name]


def available() -> list[str]:
    """Variants whose results are on disk (a missing one is reported, not an error)."""
    out = []
    for n, _, _, f in variant_specs():
        try:
            get(n)
            out.append(n)
        except FileNotFoundError as e:
            print(f"skipped {n}: {e}")
    return out


def labels() -> dict[str, tuple[str, str]]:
    return {n: (lab, grp) for n, lab, grp, _ in variant_specs()}


def day_mean_se(data: pd.DataFrame, value: str, by: list[str] = ()) -> pd.DataFrame | pd.Series:
    """Per-day mean of `value` (within each group), then mean and s.e. over days."""
    by = list(by)
    per_day = data.groupby(by + ["instance"])[value].mean()
    g = per_day.groupby(level=by) if by else per_day
    out = {"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.count()), "days": g.count()}
    return pd.DataFrame(out) if by else pd.Series(out)
