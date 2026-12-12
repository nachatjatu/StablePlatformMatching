"""Compare generated instance days with the v2 case-study days the generator is calibrated on.

For each T in T_VALUES, generates N sets of intermediaries and calendars as make_scaling_instances.py does (two
14-day cycles; the instance days are the second cycle) and pools every instance day: farmers and
tons per active intermediary-day, tons per farmer, share of intermediaries active, farmers per
day, and farmer-intermediary distance. T = 14 is the like-for-like comparison with the v2 days.

    python experiments/scaling/validate_generator.py [--sets 10] [--out results/generator_v2_validation.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_scaling_instances as cfg  # noqa: E402  the experiment's paths and calendar constants


T_VALUES = [14, 30, 75, 150]
SEED = 20261211


def summarize(farmers: pd.DataFrame, days: list, n_int: int) -> dict:
    """farmers: one row per farmer (date, iid, quantity, distance in m); days: every day, also empty ones."""
    cell = farmers.groupby(["date", "iid"]).quantity.agg(farmers="size", tons="sum")
    per_day = farmers.groupby("date").agg(active=("iid", "nunique"), farmers=("iid", "size")).reindex(days, fill_value=0)
    return {
        "farmers per active int-day, mean": cell.farmers.mean(),
        "farmers per active int-day, median": cell.farmers.median(),
        "farmers per active int-day, p90": cell.farmers.quantile(0.9),
        "tons per active int-day, mean": cell.tons.mean(),
        "share of active int-days at 9 t": (cell.tons >= 9 - 1e-9).mean(),
        "tons per farmer, mean": farmers.quantity.mean(),
        "tons per farmer, sd": farmers.quantity.std(),
        "share of ints active per day": (per_day.active / n_int).mean(),
        "farmers per day per int": (per_day.farmers / n_int).mean(),
        "farmers per day, p10": per_day.farmers.quantile(0.1),
        "farmers per day, mean": per_day.farmers.mean(),
        "farmers per day, p90": per_day.farmers.quantile(0.9),
        "farmer-int distance km, median": farmers.distance.median() / 1000,
        "farmer-int distance km, p90": farmers.distance.quantile(0.9) / 1000,
    }


def sample_set(task: tuple[int, int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One generated set for the validation notebook: (k, T, seed) -> every day of the last cycle.

    T intermediaries and a calendar as make_scaling_instances.py generates them, with seeds spawned from
    `seed` (independent of the scaling instances). Returns the farmers (day, iid, q, lat, lon) and the
    intermediaries (iid, type, base x/y in the generator's CRS, lat/lon); ids are prefixed with k.
    Module level, so a process pool can run it.
    """
    k, T, seed = task
    gen = cfg._generator()
    s_int, s_cal = (int(c.generate_state(1, dtype=np.uint32)[0]) for c in np.random.SeedSequence([seed, k]).spawn(2))
    gen.gen_intermediaries(n_intermediaries=T, seed=s_int)
    gen.gen_calendar(n_cycles=cfg.N_CYCLES, cycle_length=cfg.CYCLE_LENGTH, seed=s_cal)
    cal = gen.calendar_df[gen.calendar_df.day.isin(cfg.INSTANCE_DAYS)]
    farmers = pd.DataFrame({"day": [f"{k}_{d}" for d in cal.day], "iid": [f"{k}_{t}" for t in cal.intermediary_id],
                            "q": cal.scaled_quantity.to_numpy(float), "lat": cal.farmer_lat.to_numpy(float),
                            "lon": cal.farmer_lon.to_numpy(float)})
    bases = pd.DataFrame([{"set": k, "iid": f"{k}_{t}", "type": str(d["type"]), "bx": float(d["xy"][0]),
                           "by": float(d["xy"][1]), "lat": float(d["ll"][0]), "lon": float(d["ll"][1])}
                          for t, d in gen.intermediaries.items()])
    return farmers, bases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/generator_v2_validation.csv"))
    args = parser.parse_args()

    obs = pd.read_csv(cfg.FARMERS_CSV_PATH).rename(columns={"intermediary_id": "iid"})
    cols = {"v2 observed (14)": summarize(obs, sorted(obs.date.unique()), 14)}

    gen = cfg._generator()  # the builder's generator (support, base exclusion, inactivity)
    ss = np.random.SeedSequence(SEED)
    for T in T_VALUES:
        frames, days = [], []
        for k, child in enumerate(ss.spawn(args.sets)):
            s_int, s_cal = (int(c.generate_state(1)[0]) for c in child.spawn(2))
            gen.gen_intermediaries(n_intermediaries=T, seed=s_int)
            gen.gen_calendar(n_cycles=cfg.N_CYCLES, cycle_length=cfg.CYCLE_LENGTH, seed=s_cal)
            cal = gen.calendar_df[gen.calendar_df.day.isin(cfg.INSTANCE_DAYS)]
            x, y = gen.ll_to_xy.transform(cal.farmer_lon.to_numpy(), cal.farmer_lat.to_numpy())
            base = np.array([gen.intermediaries[i]["xy"] for i in cal.intermediary_id]).reshape(-1, 2)
            frames.append(pd.DataFrame({"date": cal.day.to_numpy() + 1000 * k, "iid": cal.intermediary_id.to_numpy(),
                                        "quantity": cal.scaled_quantity.to_numpy(dtype=float),
                                        "distance": np.hypot(x - base[:, 0], y - base[:, 1])}))
            days += [d + 1000 * k for d in cfg.INSTANCE_DAYS]
        farmers = pd.concat(frames, ignore_index=True)
        cols[f"generated T = {T}"] = summarize(farmers, days, T)
        print(f"T = {T}: {len(farmers):,} farmers over {len(days)} instance days", flush=True)

    table = pd.DataFrame(cols)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)
    with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
        print(table)


if __name__ == "__main__":
    main()
