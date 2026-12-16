"""
The stylized model (S-PFP) of paper §3.2, solved numerically as one LP per matched composition.

For a fixed matched set T, (S-PFP) is the linear program

    max  sum_f v_f - sum_{t in T} (sigma_t + pi_t)
    s.t. pi_t - eps_t*eta_t - K*lam_t - sum_f w_tf >= -sigma_t        for all t
         w_tf + lam_t + eta_t * 1[f not in H_t]   >= v_f             for all t, f
         v_f <= p - c_f,  pi_t >= 0 (t in T),  pi_t = 0 (t not in T),  eta, lam, w >= 0,

where (eta_t, lam_t, w_t) are the dual multipliers of the deviation LP (EC29): the first two rows say
pi_t >= pi~_t(v), and for t not in T (pi_t = 0) they are the stability constraint pi~_t(v) <= 0.
Intermediaries of a type are interchangeable (same sigma, n, eps; unit quantities; c_f = 0), so the
value depends only on the composition (x_h, x_l). Nothing here uses Assumption 1.

Units: money (the solver's), with sigma_l = Instance.TRUCK_FIXED_COST, sigma_h = rho * sigma_l,
p = Instance.FRUIT_PRICE_PER_TON and c_f = 0 (the "zero" routing arm). Profit equals the solver's
platform profit in either linear-cost arm; in the star arm farmer welfare shifts by -sum_f c_f.
"""

from __future__ import annotations

from typing import Any, Mapping

import gurobipy as gp

from ..domain.instance import Instance

SIGMA_ELL = float(Instance.TRUCK_FIXED_COST)
PRICE = float(Instance.FRUIT_PRICE_PER_TON)
TOL = 1.0  # Rp; the optimizer's re-optimization slack when exp_18/19 ran (now 1e-8 V)

_ENV: gp.Env | None = None


def _env() -> gp.Env:
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(params={"OutputFlag": 0})
    return _ENV


class CompositionLP:
    """(S-PFP) with the matched set fixed to the first x_h high and first x_l low types."""

    def __init__(self, row: Mapping[str, Any], x_h: int, x_l: int, sigma_ell: float = SIGMA_ELL, price: float = PRICE):
        T_h, T_l = int(row["T_h"]), int(row["T_l"])
        n_h, n_l, K = int(row["n_h"]), int(row["n_l"]), float(row["K"])
        types = ["h"] * T_h + ["l"] * T_l
        owner = [t for t, ty in enumerate(types) for _ in range(n_h if ty == "h" else n_l)]
        matched = [(t < x_h) if ty == "h" else (t - T_h < x_l) for t, ty in enumerate(types)]
        sigma = [float(row["rho"]) * sigma_ell if ty == "h" else sigma_ell for ty in types]
        n_t, n_f = len(types), len(owner)

        m = gp.Model(env=_env())
        v = m.addVars(n_f, lb=-gp.GRB.INFINITY, ub=price)  # v_f <= p - c_f with c_f = 0
        pi = m.addVars(n_t, lb=0.0)
        eta = m.addVars(n_t, lb=0.0)
        lam = m.addVars(n_t, lb=0.0)
        w = m.addVars(n_t, n_f, lb=0.0)
        stab = {}
        for t in range(n_t):
            if not matched[t]:
                pi[t].UB = 0.0  # unmatched: no pay, so pi~_t(v) <= 0
            eps_t = float(row["eps_l"]) if types[t] == "l" else 0.0  # eps_h is set per solve
            stab[t] = m.addConstr(pi[t] - eps_t * eta[t] - K * lam[t] - w.sum(t, "*") >= -sigma[t])
            for f in range(n_f):
                m.addConstr(w[t, f] + lam[t] + (eta[t] if owner[f] != t else 0) >= v[f])

        self.m, self.v, self.pi, self.eta, self.stab = m, v, pi, eta, stab
        self.high = [t for t in range(n_t) if types[t] == "h"]
        self.low = [t for t in range(n_t) if types[t] == "l"]
        self.n_farmers, self.price = n_f, price
        self.profit = v.sum() - gp.quicksum(pi[t] + sigma[t] for t in range(n_t) if matched[t])
        self.sum_v = v.sum()
        self.sum_pi = pi.sum()
        self.sum_pi_low = gp.quicksum(pi[t] for t in self.low)

    def set_eps_h(self, eps_h: float) -> None:
        for t in self.high:
            self.m.chgCoeff(self.stab[t], self.eta[t], -eps_h)

    def max_profit(self) -> float | None:
        self.m.setObjective(self.profit, gp.GRB.MAXIMIZE)
        self.m.optimize()
        return self.m.ObjVal if self.m.Status == gp.GRB.OPTIMAL else None

    def welfare_ranges(self, profit_floor: float) -> dict[str, float]:
        """Extreme welfare over solutions of this composition with platform profit >= profit_floor."""
        c = self.m.addConstr(self.profit >= profit_floor)
        out = {}
        for key, expr, sense in [
            ("sum_v_min", self.sum_v, gp.GRB.MINIMIZE),
            ("sum_v_max", self.sum_v, gp.GRB.MAXIMIZE),
            ("iw_min", self.sum_pi, gp.GRB.MINIMIZE),
            ("iw_max", self.sum_pi, gp.GRB.MAXIMIZE),
            ("iw_low_max", self.sum_pi_low, gp.GRB.MAXIMIZE),
        ]:
            self.m.setObjective(expr, sense)
            self.m.optimize()
            out[key] = self.m.ObjVal
        self.m.remove(c)
        total = self.n_farmers * self.price
        # farmer welfare (zero arm) = sum_f (p - v_f): max FW <-> min sum v
        out["fw_max"] = total - out.pop("sum_v_min")
        out["fw_min"] = total - out.pop("sum_v_max")
        return out


def build_lps(row: Mapping[str, Any], **kwargs) -> dict[tuple[int, int], CompositionLP]:
    """One LP per feasible composition (x_h, x_l): enough truck capacity, (x_h + x_l) K >= |F|."""
    T_h, T_l, K = int(row["T_h"]), int(row["T_l"]), float(row["K"])
    F = int(row["T_h"]) * int(row["n_h"]) + int(row["T_l"]) * int(row["n_l"])
    return {
        (x_h, x_l): CompositionLP(row, x_h, x_l, **kwargs)
        for x_h in range(T_h + 1) for x_l in range(T_l + 1) if (x_h + x_l) * K >= F
    }


def solve_point(lps: Mapping[tuple[int, int], CompositionLP], eps_h: float, tol: float = TOL):
    """
    Optimal profit at eps_h, and for every optimal composition (within tol of the best) its profit and
    welfare ranges: fw_min/fw_max, iw_min/iw_max, iw_low_max (most the low types can earn jointly).
    """
    for lp in lps.values():
        lp.set_eps_h(eps_h)
    profits = {c: lp.max_profit() for c, lp in lps.items()}
    profits = {c: p for c, p in profits.items() if p is not None}
    best = max(profits.values())
    comps = {}
    for c, p in profits.items():
        if p >= best - tol:
            comps[c] = {"profit": p, **lps[c].welfare_ranges(p - tol)}
    return best, comps


def sweep_row(comps: Mapping[tuple[int, int], dict], T_h: int) -> dict[str, Any]:
    """Aggregate one point: ranges over all optimal compositions, plus those of the best one."""
    chosen = max(comps, key=lambda c: comps[c]["profit"])
    x_hs = sorted({c[0] for c in comps})
    return dict(
        optimal_compositions=";".join(f"{a}-{b}" for a, b in sorted(comps)),
        n_optimal=len(comps), high_matched_min=x_hs[0], high_matched_max=x_hs[-1], T_h=T_h,
        fw_min=min(v["fw_min"] for v in comps.values()), fw_max=max(v["fw_max"] for v in comps.values()),
        iw_min=min(v["iw_min"] for v in comps.values()), iw_max=max(v["iw_max"] for v in comps.values()),
        iw_low_max=max(v["iw_low_max"] for v in comps.values()),
        **{f"{k}_chosen": comps[chosen][k] for k in ["fw_min", "fw_max", "iw_min", "iw_max"]},
    )
