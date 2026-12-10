"""
Clean and anonymize the raw truck GPS pings (ValentijnRoutes/) into data/anon_routes/.

Input: ValentijnRoutes/<month folder>/<truck name> <start> To <end>.xls, one file per truck and
month. The files are HTML "Daily Distance Report" exports, one table row per ping:
No., date-time, longitude, latitude, speed (km/h), street (reverse-geocoded), course (degrees).

Anonymization: trucks get the intermediary ids of data/anon_all_instances (the mapping made by
SyntheticInstanceGenerator/data/anonymize_instances.ipynb, read from that notebook's saved output
and re-verified here against all 236 builder / anonymized instance pairs). File names spell the
14 truck names in 24 ways; within each month folder the spellings are matched one-to-one to the
builder's names by string similarity (an assignment, so two files can never map to one truck),
and the match must be the same in every folder. No real name is written to the output or printed.

Cleaning, in order:
  1. every row of every file is parsed (and counted against the file's date-time cells);
  2. exact duplicates (same truck, time, position, speed, course) are dropped: this removes the
     overlap between folders, including the "1 Nov 2020 - 30 Nov 2020" folder, whose files hold
     December 2020 / January 2021 pings that are all also in those months' folders;
  3. rows are ordered by truck, time, then source order (file start date, row number). Records
     that share a second but differ (bursts the device logs with one timestamp) are all kept;
     `same_second` counts them;
  4. isolated spikes are removed: a ping more than 1 km from both neighbours, reached and left at
     more than 150 km/h, while the two neighbours are close to each other (repeated until none).
     The neighbours are the pings of the previous and next second, so a ping inside a same-second
     burst is judged against the pings around the burst, never against its own burst;
  5. a speed of 255 (the device's maximum value) is set to missing;
  6. the street column and the row number are dropped; time is kept as recorded (local time).

Output (data/ is git-ignored):
  data/anon_routes/pings/<anon id>.csv.gz   t, lon, lat, speed_kmh, course_deg, same_second
  data/anon_routes/daily_coverage.csv       one row per truck and calendar day 2020-05-01 .. 2021-04-30
  data/anon_routes/sources.csv              one row per source file (no names)
  data/anon_routes/README.md

Run from the repository root:  python3 experiments/archive/gps_routes/build_anon_routes.py
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "ValentijnRoutes"
OUT = REPO / "data" / "anon_routes"
ANON_NOTEBOOK = REPO.parent / "SyntheticInstanceGenerator" / "data" / "anonymize_instances.ipynb"
BUILDER_INSTANCES = REPO.parent / "AllDatesInstances" / "instances"
ANON_INSTANCES = REPO / "data" / "anon_all_instances"

YEAR = pd.date_range("2020-05-01", "2021-04-30")
SLOTS_PER_DAY = 144  # 10-minute slots
COMPLETE_SHARE = 0.9
SPIKE_KMH, SPIKE_KM = 150.0, 1.0
SPEED_SENTINEL = 255

ROW = re.compile(r"<tr><td>(\d+)</td><td>(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})</td><td[^>]*>([^<]*)</td>"
                 r"<td[^>]*>([^<]*)</td><td>([^<]*)</td><td[^>]*>[^<]*</td><td>([^<]*)</td>")
TS_CELL = re.compile(r"<td[^>]*>\s*\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\s*</td>")
FILE_NAME = re.compile(r"^(.*?)\s+(\d{4}-\d{2}-\d{2})\s*To\s*(\d{4}-\d{2}-\d{2})\s*\.xls$", re.I)
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_mapping() -> dict[str, str]:
    """Real intermediary name -> anonymized id, from the anonymization notebook, verified."""
    nb = json.loads(ANON_NOTEBOOK.read_text())
    out = nb["cells"][3]["outputs"][0]
    anon_to_real = ast.literal_eval("".join(out.get("data", {}).get("text/plain") or out["text"]))
    real_to_anon = {real: anon for anon, real in anon_to_real.items()}
    assert len(real_to_anon) == len(anon_to_real) == 14
    checked = 0
    for path in sorted(BUILDER_INSTANCES.glob("*.yaml")):
        real = yaml.load(path.read_text(), Loader=YAML_LOADER)
        anon = yaml.load((ANON_INSTANCES / path.name).read_text(), Loader=YAML_LOADER)
        anon_farmers = {(f["farmer_id"], tuple(f["location"]), f["quantity"]) for f in anon["farmers"]}
        for f in real["farmers"]:
            m = f["intermediary"]
            assert (f["id"].replace(m, real_to_anon[m], 1), tuple(f["location"]), f["quantity"]) in anon_farmers
            checked += 1
    assert checked == 3271, checked
    return real_to_anon


def similarity(spelling: str, name: str) -> float:
    name = name.lower()
    same_start = spelling.split()[0][:4] == name.split()[0][:4]
    return difflib.SequenceMatcher(None, spelling, name).ratio() + (0.5 if same_start else 0.0)


def match_spellings(files: pd.DataFrame, names: list[str]) -> dict[str, str]:
    """Spelling in a file name -> builder name, one-to-one within each month folder."""
    spelling_to_name: dict[str, str] = {}
    for _, group in files.groupby("folder"):
        spellings = sorted(group.spelling.unique())
        assert len(spellings) == len(group), "two files of one truck in a folder"
        score = np.array([[similarity(s, n) for n in names] for s in spellings])
        rows, cols = linear_sum_assignment(-score)
        for i, j in zip(rows, cols):
            assert spelling_to_name.setdefault(spellings[i], names[j]) == names[j], "inconsistent match"
    return spelling_to_name


def read_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    files, frames = [], []
    for k, path in enumerate(sorted(RAW.rglob("*.xls"))):
        m = FILE_NAME.match(path.name)
        assert m, f"unexpected file name in {path.parent.name}"
        html = path.read_text(encoding="utf-8", errors="replace")
        rows = ROW.findall(html)
        assert len(rows) == len(TS_CELL.findall(html)), f"unparsed rows in file {k}"
        files.append({"source_file": k, "folder": path.parent.name, "spelling": m.group(1).strip().lower(),
                      "stated_start": m.group(2), "stated_end": m.group(3), "rows": len(rows)})
        frame = pd.DataFrame(rows, columns=["no", "t", "lon", "lat", "speed_kmh", "course_deg"])
        frame["source_file"] = k
        frames.append(frame)
    pings = pd.concat(frames, ignore_index=True)
    pings["no"] = pings.no.astype(int)
    pings["t"] = pd.to_datetime(pings.t)
    for col in ["lon", "lat", "speed_kmh", "course_deg"]:
        pings[col] = pd.to_numeric(pings[col], errors="raise")
    return pd.DataFrame(files), pings


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def spike_mask(d: pd.DataFrame) -> pd.Series:
    """Neighbours are the last ping of the previous second and the first ping of the next second
    (so a ping inside a same-second burst is compared with the pings around the burst)."""
    sec = d.groupby(["truck", "t"], sort=False).agg(first_lat=("lat", "first"), first_lon=("lon", "first"),
                                                    last_lat=("lat", "last"), last_lon=("lon", "last")).reset_index()
    g = sec.groupby("truck", sort=False)
    sec["plat"], sec["plon"], sec["pt"] = g.last_lat.shift(1), g.last_lon.shift(1), g.t.shift(1)
    sec["nlat"], sec["nlon"], sec["nt"] = g.first_lat.shift(-1), g.first_lon.shift(-1), g.t.shift(-1)
    x = d[["truck", "t", "lat", "lon"]].merge(sec[["truck", "t", "plat", "plon", "pt", "nlat", "nlon", "nt"]],
                                              on=["truck", "t"], how="left")
    hours_prev = (x.t - x.pt).dt.total_seconds() / 3600
    hours_next = (x.nt - x.t).dt.total_seconds() / 3600
    d_prev = haversine_km(x.plat, x.plon, x.lat, x.lon)
    d_next = haversine_km(x.lat, x.lon, x.nlat, x.nlon)
    d_neighbours = haversine_km(x.plat, x.plon, x.nlat, x.nlon)
    spike = ((d_prev / hours_prev > SPIKE_KMH) & (d_next / hours_next > SPIKE_KMH)
             & (d_prev > SPIKE_KM) & (d_next > SPIKE_KM) & (d_neighbours < np.minimum(d_prev, d_next) / 2))
    return pd.Series(spike.fillna(False).to_numpy(), index=d.index)


def main() -> None:
    real_to_anon = load_mapping()
    files, pings = read_raw()
    spelling_to_name = match_spellings(files, sorted(real_to_anon))
    files["truck"] = files.spelling.map(spelling_to_name).map(real_to_anon)
    assert files.truck.notna().all() and files.truck.nunique() == 14
    pings = pings.merge(files[["source_file", "truck", "stated_start", "stated_end"]], on="source_file")

    day = pings.t.dt.strftime("%Y-%m-%d")
    pings["outside_stated"] = (day < pings.stated_start) | (day > pings.stated_end)
    files = files.merge(pings.groupby("source_file").outside_stated.sum().rename("rows_outside_stated_dates"),
                        on="source_file")
    n_raw = len(pings)

    # 2-3. exact duplicates out; order by truck, time, source order
    pings = pings.sort_values(["truck", "t", "stated_start", "no"], kind="stable")
    pings = pings.drop_duplicates(["truck", "t", "lon", "lat", "speed_kmh", "course_deg"]).reset_index(drop=True)
    n_dedup = len(pings)
    pings["same_second"] = pings.groupby(["truck", "t"]).t.transform("size")

    # 4. isolated spikes
    n_spikes = 0
    while (mask := spike_mask(pings)).any():
        n_spikes += int(mask.sum())
        pings = pings[~mask].reset_index(drop=True)
        pings["same_second"] = pings.groupby(["truck", "t"]).t.transform("size")

    # 5. speed sentinel
    n_sentinel = int((pings.speed_kmh == SPEED_SENTINEL).sum())
    pings.loc[pings.speed_kmh == SPEED_SENTINEL, "speed_kmh"] = np.nan

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pings").mkdir(exist_ok=True)
    cols = ["t", "lon", "lat", "speed_kmh", "course_deg", "same_second"]
    for truck, g in pings.groupby("truck"):
        g[cols].to_csv(OUT / "pings" / f"{truck}.csv.gz", index=False, date_format="%Y-%m-%d %H:%M:%S")

    slot = pings.t.dt.hour * 6 + pings.t.dt.minute // 10
    cov = (pings.assign(date=pings.t.dt.normalize(), slot=slot)
           .groupby(["truck", "date"]).agg(pings=("t", "size"), slots_10min=("slot", "nunique")))
    full = pd.MultiIndex.from_product([sorted(real_to_anon.values()), YEAR], names=["truck", "date"])
    cov = cov.reindex(full, fill_value=0).reset_index()
    cov["complete"] = cov.slots_10min >= int(np.ceil(COMPLETE_SHARE * SLOTS_PER_DAY))
    cov.to_csv(OUT / "daily_coverage.csv", index=False, date_format="%Y-%m-%d")

    files[["source_file", "folder", "truck", "stated_start", "stated_end", "rows", "rows_outside_stated_dates"]] \
        .to_csv(OUT / "sources.csv", index=False)

    per_day = cov.groupby("date").complete.sum()
    summary = {
        "source files": len(files), "rows parsed": n_raw, "exact duplicates dropped": n_raw - n_dedup,
        "isolated spikes dropped": n_spikes, "speeds of 255 set to missing": n_sentinel,
        "pings kept": len(pings), "distinct (truck, second)": int(pings[["truck", "t"]].drop_duplicates().shape[0]),
        "first ping": str(pings.t.min()), "last ping": str(pings.t.max()),
        **{f"days with >= {m} complete trucks": int((per_day >= m).sum()) for m in (7, 8, 9, 10)},
    }
    write_readme(summary)
    for k, v in summary.items():
        print(f"{k}: {v}")


def write_readme(summary: dict) -> None:
    lines = "\n".join(f"| {k} | {v} |" for k, v in summary.items())
    (OUT / "README.md").write_text(f"""# Anonymized truck GPS pings

Built by `experiments/archive/gps_routes/build_anon_routes.py` from the raw exports in `ValentijnRoutes/`
(one HTML "Daily Distance Report" per truck and month, May 2020 - April 2021). The cleaning rules
are in the script's docstring.

Trucks carry the intermediary ids of `data/anon_all_instances` (same mapping, re-verified when the
script runs). Positions and times are as recorded (times in local time), so routes and bases can
still be located; only the names are removed.

## Files

- `pings/<truck>.csv.gz`: one row per ping. `t` (YYYY-MM-DD HH:MM:SS), `lon`, `lat` (degrees),
  `speed_kmh` (device speed; missing where it read 255), `course_deg`, `same_second` (number of
  records sharing that truck and second, kept in source order).
- `daily_coverage.csv`: one row per truck and calendar day, 2020-05-01 .. 2021-04-30: `pings`,
  `slots_10min` (10-minute slots of the day, out of 144, with at least one ping) and `complete`
  (at least 90% of the slots, i.e. 130).
- `sources.csv`: one row per source file: month folder, truck id, the dates in the file name, rows,
  and rows dated outside those dates.

## Known gaps

- November 2020: no pings. The "1 Nov 2020 - 30 Nov 2020" folder holds December 2020 / January
  2021 pings that also appear in those months' folders.
- 18-31 January 2021: no file covers these days.

## Summary

| | |
|---|---|
{lines}
""")


if __name__ == "__main__":
    main()
