"""
Shared paths, constants and helpers for the daily-instance pipeline (note "Case study: daily
instances and the identification of farmers", v1, Dec 6 2026).

Pipeline, run from the repository root in this order:
    python3 experiments/archive/daily_instances/extract_pickups.py   # gps_data.p -> anonymized pickups
    python3 experiments/archive/daily_instances/step1_pipeline_facts.py
    python3 experiments/archive/daily_instances/step2_farmers.py
    python3 experiments/archive/daily_instances/build_instances.py
    python3 experiments/archive/daily_instances/step3_days.py

Data products go to data/daily_instances/ and reports to results/daily_instances/ (both
git-ignored). Nothing here prints or writes a real intermediary name: trucks carry the
anonymized ids of data/anon_all_instances from the moment they are read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data" / "daily_instances"
RESULTS = REPO / "results" / "daily_instances"
GPS_DATA = REPO.parent / "AllDatesInstances" / "gps_data.p"
COVERAGE = REPO / "data" / "anon_routes" / "daily_coverage.csv"
ANON_ALL = REPO / "data" / "anon_all_instances"

PICKUPS = DATA / "pickups.csv.gz"  # one row per classified pickup stop (extract_pickups.py)
STATIC = DATA / "static.json"  # trucks (id, number, location), mill
THRESHOLDS = DATA / "thresholds.json"  # r and g (step1_pipeline_facts.py)

# the existing pipeline (AllDatesInstances/build_all_instances.py)
LOADING_TIME = 18.6 * 60  # seconds of dwell time per ton
MIN_LOAD = 0.33  # tons: shorter stops are dropped
MAX_LOAD = 4.5  # tons: longer stops are capped
MIN_TOTAL = 2.0  # tons: a truck's daily total is scaled up to at least this
MAX_TOTAL = 9.0  # tons: ... and down to at most this (truck capacity)
MEDIAN_GAP_DAYS = 4  # regularity: median gap between pickup days must exceed this

# the note
COMPLETE_SHARE = 0.9  # complete coverage: >= 90% of the 144 ten-minute slots
M_LEVELS = (8, 9, 10, 11, 12)
M_RUNS = 8
R_GRID = (25.0, 50.0, 100.0)  # metres, reported besides the main r
CAPACITY = 9.0

EARTH_RADIUS_M = 6_371_000.0


def xy_metres(lat, lon, lat0: float = -0.6) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection around lat0 (error far below a metre over the study area)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = np.radians(lon) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
    y = np.radians(lat) * EARTH_RADIUS_M
    return x, y


def regular(dates) -> bool:
    """The existing regularity filter on a list of pickup dates: at least two pickups, and the
    median of the positive gaps between consecutive pickup days exceeds MEDIAN_GAP_DAYS. Gaps of
    zero (same-day pickups) are left out of the median. No bound applies to a single gap."""
    days = np.sort(pd.to_datetime(pd.Series(dates)).dt.normalize().values)
    if len(days) < 2:
        return False
    gaps = np.diff(days).astype("timedelta64[D]").astype(int)
    gaps = gaps[gaps > 0]
    return bool(len(gaps)) and float(np.median(gaps)) > MEDIAN_GAP_DAYS


def load_pickups() -> pd.DataFrame:
    df = pd.read_csv(PICKUPS, parse_dates=["time"])
    df["date"] = df.time.dt.normalize()
    return df


def load_static() -> dict:
    return json.loads(STATIC.read_text())


def load_thresholds() -> dict:
    return json.loads(THRESHOLDS.read_text())


def complete_coverage() -> pd.DataFrame:
    """One row per truck and day with `complete` (>= 90% of the ten-minute slots)."""
    cov = pd.read_csv(COVERAGE, parse_dates=["date"])
    need = int(np.ceil(COMPLETE_SHARE * 144))
    assert (cov.complete == (cov.slots_10min >= need)).all()
    return cov


def covered_set(cov: pd.DataFrame | None = None) -> set[tuple[str, pd.Timestamp]]:
    cov = complete_coverage() if cov is None else cov
    return set(map(tuple, cov.loc[cov.complete, ["truck", "date"]].itertuples(index=False)))


def r_label(r: float) -> str:
    return f"{r:g}".replace(".", "p")


def farmers_dir(r: float, g: int, undetermined_as_one: bool = False) -> Path:
    """Output of step2_farmers.py for place diameter r (metres), interval g (days) and the
    treatment of undetermined places (Step 6 robustness: one farmer instead of two)."""
    return DATA / (f"farmers_r{r_label(r)}_g{g}" + ("_undet1" if undetermined_as_one else ""))


def pickup_tons(duration_s) -> np.ndarray:
    """Tons of a kept pickup: dwell time / LOADING_TIME, capped at MAX_LOAD."""
    return np.minimum(np.asarray(duration_s, float), MAX_LOAD * LOADING_TIME) / LOADING_TIME


def load_ok(duration_s) -> np.ndarray:
    """The existing load filter: a stop is kept if it implies at least MIN_LOAD tons."""
    return np.asarray(duration_s, float) >= MIN_LOAD * LOADING_TIME
