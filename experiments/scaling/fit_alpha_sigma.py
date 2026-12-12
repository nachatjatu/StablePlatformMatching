"""Fit the instance generator's alpha and per-intermediary sigmas to the v2 calibration data.

The method of SyntheticInstanceGenerator/notebooks/tune_alpha_sigma.ipynb (which produced
data/precomputed_{alpha,sigmas}.json), with the base prior of the package generator:
    log p_base = log p_dist (the intermediary's distance KDE, per grid cell) + alpha log p_spatial
    farmer k of a truck-day is drawn from p_base x (mean Gaussian kernel of width sigma around the
    day's earlier farmers), as in InstanceGenerator.gen_farmer_xys
The likelihood is that of every v2 truck-day's farmers in file order, on the generator's support:
--support grid (the 250 m grid; each farmer at its nearest cell) or road_nodes (the road-graph
nodes weighted by road length; each farmer at its nearest node, as the solver snaps it), with the
candidate locations within --base-exclusion-m of any of the 14 bases excluded. Every observed farmer
is more than 200 m from every base (the case study drops stops within 200 m of a base), but snapping
can move one onto an excluded node; each farmer is therefore placed at its nearest candidate
location that is not excluded. For
each alpha, each intermediary's sigma maximises its own likelihood (bounded search on log sigma in
[500, 100000] m); alpha minimises the sum (profile likelihood, bounded search).

Writes alpha.json, sigmas.json and fit_log.json to --out (default: make_scaling_instances.FIT_DIR,
with its SUPPORT and BASE_EXCLUSION_M as the defaults).

    python experiments/scaling/fit_alpha_sigma.py [--workers 8] [--support road_nodes] [--base-exclusion-m 180] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from stable_platform_matchings import InstanceGenerator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_scaling_instances as msi  # noqa: E402  the support, exclusion and fit directory the instances use

DATA = Path("data/generator_v2")
GRAPH = Path("data/graph_0-14960_00_new.pickle")
ALPHA_BOUNDS = (0.0, 1.0)
SIGMA_BOUNDS = (500.0, 100_000.0)
XATOL = 1e-3
TOL = 1e-10  # as the generator

_GRID = None  # grid points (n, 2), set in each worker


def _init_worker(grid: np.ndarray) -> None:
    global _GRID
    _GRID = grid


def nll(log_p_base: np.ndarray, days: list[np.ndarray], sigma: float) -> float:
    """Negative log likelihood of the truck-days `days` (grid indices in order) given sigma."""
    total, two_s2 = 0.0, 2.0 * sigma**2
    for idx in days:
        acc = np.zeros(len(_GRID))
        for k, i in enumerate(idx):
            if k == 0:
                log_p = log_p_base
            else:
                log_p = log_p_base + np.log(acc + TOL) - np.log(k)
                log_p = log_p - logsumexp(log_p)
            total += log_p[i]
            acc += np.exp(-np.sum((_GRID - _GRID[i]) ** 2, axis=1) / two_s2)
    return -total


def fit_sigma(args: tuple[str, np.ndarray, list[np.ndarray]]) -> tuple[str, float, float, int]:
    iid, log_p_base, days = args
    res = minimize_scalar(lambda ls: nll(log_p_base, days, float(np.exp(ls))),
                          bounds=tuple(np.log(SIGMA_BOUNDS)), method="bounded",
                          options={"xatol": XATOL, "maxiter": 100})
    return iid, float(np.exp(res.x)), float(res.fun), int(res.nfev)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--support", default=msi.SUPPORT, choices=["grid", "road_nodes"])
    parser.add_argument("--base-exclusion-m", type=float, default=msi.BASE_EXCLUSION_M)
    parser.add_argument("--out", type=Path, default=msi.FIT_DIR)
    args = parser.parse_args()
    workers, out = args.workers, args.out

    # alpha/sigma files are required by the constructor but unused here
    gen = InstanceGenerator(DATA / "farmers.csv", DATA / "farmers.csv", DATA / "intermediaries.csv",
                            GRAPH, Path("data/precomputed_alpha.json"), Path("data/precomputed_sigmas.json"),
                            support=args.support, base_exclusion_m=args.base_exclusion_m)
    grid = np.ascontiguousarray(gen.grid_coords.T)
    df = gen.farmers_full_df
    ints = gen.intermediaries_df.set_index("intermediary_id")
    excluded = gen.exclusion_mask(ints[["intermediary_x", "intermediary_y"]].to_numpy(float))
    farmer_xy = df[["farmer_x", "farmer_y"]].to_numpy()
    base_dist, _ = cKDTree(ints[["intermediary_x", "intermediary_y"]].to_numpy(float)).query(farmer_xy)
    if args.base_exclusion_m > 0 and (base_dist <= args.base_exclusion_m).any():
        raise SystemExit(f"{int((base_dist <= args.base_exclusion_m).sum())} observed farmers lie within "
                         f"{args.base_exclusion_m:g} m of a base")
    # each farmer at its nearest candidate location (grid cell or road node) that is not excluded
    allowed = np.flatnonzero(~excluded)
    _, cell_nearest = cKDTree(grid).query(farmer_xy)
    snap, k = cKDTree(grid[allowed]).query(farmer_xy)
    df = df.assign(cell=allowed[k])
    n_in_excluded = int(excluded[cell_nearest].sum())  # farmers whose nearest location is excluded
    days = {iid: [g.cell.to_numpy() for _, g in d.groupby("date", sort=True)]
            for iid, d in df.groupby("intermediary_id")}
    print(f"{len(df):,} farmers, {sum(map(len, days.values()))} truck-days, {len(days)} intermediaries; "
          f"support {args.support}: {len(grid):,} locations, {int(excluded.sum())} excluded within "
          f"{args.base_exclusion_m:g} m of a base ({n_in_excluded} farmers' nearest location there, placed at the nearest allowed one); snap median "
          f"{np.median(snap):.0f} m, max {snap.max():.0f} m; {workers} workers", flush=True)

    log, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(grid,)) as pool:
        def profile(alpha: float) -> tuple[float, dict[str, float]]:
            tasks = [(iid, gen._compute_log_base_grid_prior(
                ints.loc[iid, ["intermediary_x", "intermediary_y"]].to_numpy(float), iid, alpha, excluded), d)
                for iid, d in days.items()]
            out = list(pool.map(fit_sigma, tasks))
            total = sum(o[2] for o in out)
            log.append({"alpha": alpha, "nll": total, "sigmas": {o[0]: o[1] for o in out},
                        "nll_by_intermediary": {o[0]: o[2] for o in out}})
            print(f"alpha {alpha:.5f}: NLL {total:,.3f} ({time.time() - t0:.0f} s)", flush=True)
            return total, {o[0]: o[1] for o in out}

        res = minimize_scalar(lambda a: profile(float(a))[0], bounds=ALPHA_BOUNDS, method="bounded",
                              options={"xatol": XATOL, "maxiter": 50})
        alpha = float(res.x)
        best = min(log, key=lambda r: abs(r["alpha"] - alpha))
        if abs(best["alpha"] - alpha) > 0:
            best_nll, sigmas = profile(alpha)
        else:
            best_nll, sigmas = best["nll"], best["sigmas"]

    out.mkdir(parents=True, exist_ok=True)
    (out / "alpha.json").write_text(json.dumps(alpha) + "\n")
    (out / "sigmas.json").write_text(json.dumps(dict(sorted(sigmas.items())), indent=2) + "\n")
    (out / "fit_log.json").write_text(json.dumps({
        "alpha": alpha, "nll": best_nll, "support": args.support, "base_exclusion_m": args.base_exclusion_m,
        "n_support": len(grid), "n_excluded": int(excluded.sum()), "farmers_nearest_location_excluded": n_in_excluded,
        "calibration_data": str(DATA), "alpha_bounds": ALPHA_BOUNDS, "sigma_bounds": SIGMA_BOUNDS,
        "xatol": XATOL, "success": bool(res.success), "evaluations": log}, indent=2) + "\n")
    print(f"alpha = {alpha:.5f}, NLL {best_nll:,.3f}; sigmas:")
    for k, v in sorted(sigmas.items()):
        print(f"  {k:20s} {v:10,.0f} m")


if __name__ == "__main__":
    main()
