"""Fit the instance generator's alpha and per-intermediary sigmas to the v2 calibration data.

The method of SyntheticInstanceGenerator/notebooks/tune_alpha_sigma.ipynb (which produced
data/precomputed_{alpha,sigmas}.json), with the base prior of the package generator:
    log p_base = log p_dist (the intermediary's distance KDE, per grid cell) + alpha log p_spatial
    farmer k of a truck-day is drawn from p_base x (mean Gaussian kernel of width sigma around the
    day's earlier farmers), as in InstanceGenerator.gen_farmer_xys
The likelihood is that of every v2 truck-day's farmers in file order, on the generator's 250 m
grid. For each alpha, each intermediary's sigma maximises its own likelihood (bounded search on
log sigma in [500, 100000] m); alpha minimises the sum (profile likelihood, bounded search).

Writes data/generator_v2/alpha.json, sigmas.json and fit_log.json.

    python experiments/scaling/fit_alpha_sigma.py [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from stable_platform_matchings import InstanceGenerator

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
    workers = parser.parse_args().workers

    # alpha/sigma files are required by the constructor but unused here
    gen = InstanceGenerator(DATA / "farmers.csv", DATA / "farmers.csv", DATA / "intermediaries.csv",
                            GRAPH, Path("data/precomputed_alpha.json"), Path("data/precomputed_sigmas.json"))
    grid = np.ascontiguousarray(gen.grid_coords.T)
    df = gen.farmers_full_df
    xy = df[["farmer_x", "farmer_y"]].to_numpy()
    # nearest grid cell of each farmer (the grid is regular: snap each coordinate)
    x_ax, y_ax = np.unique(grid[:, 0]), np.unique(grid[:, 1])
    ix = np.clip(np.rint((xy[:, 0] - x_ax[0]) / (x_ax[1] - x_ax[0])).astype(int), 0, len(x_ax) - 1)
    iy = np.clip(np.rint((xy[:, 1] - y_ax[0]) / (y_ax[1] - y_ax[0])).astype(int), 0, len(y_ax) - 1)
    df = df.assign(cell=ix * len(y_ax) + iy)  # meshgrid indexing="ij", raveled
    assert np.allclose(grid[df.cell.to_numpy()], np.c_[x_ax[ix], y_ax[iy]])
    days = {iid: [g.cell.to_numpy() for _, g in d.groupby("date", sort=True)]
            for iid, d in df.groupby("intermediary_id")}
    ints = gen.intermediaries_df.set_index("intermediary_id")
    print(f"{len(df):,} farmers, {sum(map(len, days.values()))} truck-days, {len(days)} intermediaries; "
          f"grid {len(grid):,} cells; {workers} workers", flush=True)

    log, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(grid,)) as pool:
        def profile(alpha: float) -> tuple[float, dict[str, float]]:
            tasks = [(iid, gen._compute_log_base_grid_prior(
                ints.loc[iid, ["intermediary_x", "intermediary_y"]].to_numpy(float), iid, alpha), d)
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

    (DATA / "alpha.json").write_text(json.dumps(alpha) + "\n")
    (DATA / "sigmas.json").write_text(json.dumps(dict(sorted(sigmas.items())), indent=2) + "\n")
    (DATA / "fit_log.json").write_text(json.dumps({
        "alpha": alpha, "nll": best_nll, "alpha_bounds": ALPHA_BOUNDS, "sigma_bounds": SIGMA_BOUNDS,
        "xatol": XATOL, "success": bool(res.success), "evaluations": log}, indent=2) + "\n")
    print(f"alpha = {alpha:.5f}, NLL {best_nll:,.3f}; sigmas:")
    for k, v in sorted(sigmas.items()):
        print(f"  {k:20s} {v:10,.0f} m")


if __name__ == "__main__":
    main()
