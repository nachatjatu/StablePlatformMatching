"""
The paper's figures as functions of a `Run`, in the house style (seaborn deep, ticks, despined, no grid, short
title-case panel titles). Every function returns the figure and the numbers behind it, so the
notebook can draw the same figure for any robustness variant.

    fig1_welfare(run, whiskers)  Figure 1: profit and min/max welfare against eps_bar (kappa = 1); 'tukey' or 'p5p95' boxes
    fig2_matching(run)       Figure 2: share of trucks matched in y*, by cost and rho_t (two layouts x two samples)
    fig2_paper(run, stacked) Figure 2 for the paper: fraction inefficient (two heatmaps) + layout 2, versions (a)/(b)
    fig2_rents(run)          Figure 2, optional panel: share of matched trucks earning a rent
    fig2_inefficiency(run)   share inefficient (two heatmaps) and ranks of swapped trucks (the earlier Figure 2)
    fig3_heuristics(run)     Figure 3: heuristic gaps and share optimal, inefficient instances
    fig_premium(values)      Robustness: premium needed at eps_bar = 9 for every variant
"""

from __future__ import annotations

import textwrap
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .data import KEY, TAU, Run

DEEP = sns.color_palette("deep")
EPS_LABEL = r"Mean ambiguity level $\bar\epsilon$ (tons)"
DEV_LABEL = r"Spread in deviation potential $\kappa_{\mathrm{dev}}$"
COST_LABEL = r"Spread in fixed cost $\kappa_\text{cost}$"
PCT = PercentFormatter(xmax=1.0, decimals=0)
FRAME = {"axes.spines.top": True, "axes.spines.right": True}   # heatmaps keep their frame
TITLE = 9   # panel-title font size (same as axis labels)


def setup():
    sns.set_theme(context="paper", style="ticks", palette="deep")
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))


# ------------------------------------------------------------------------------------------- Figure 1
def _profit_box(ax, d: pd.DataFrame):
    """Pi*/V by eps_bar (one box per eps_bar, over days)."""
    sns.boxplot(data=d, x="eps_bar", y="profit_opt_share", color=DEEP[7], showfliers=False, ax=ax, linewidth=0.7)


# Payments at y* are not unique, so each welfare panel shows the max and the min of that panel's welfare over
# the optimal solutions: blue = max, orange = min (W_F max and W_T min come from the same solution, and vice versa).
BY_BOUND = {"WF": ["WF_max_share", "WF_min_share"], "WT": ["WT_max_share", "WT_min_share"]}  # [max, min]


def _welfare_box(ax, d: pd.DataFrame, who: str):
    """W_F/V or W_T/V by eps_bar: max over optimal solutions (left, blue) and min (right, orange)."""
    cols = BY_BOUND[who]
    m = d.melt(id_vars="eps_bar", value_vars=cols, var_name="b", value_name="w")
    sns.boxplot(data=m, x="eps_bar", y="w", hue="b", hue_order=cols,
                palette=[DEEP[0], DEEP[1]], showfliers=False, ax=ax, linewidth=0.7, legend=False)


def _share_axis(ax, eps, ticks=None):
    """Zero line (if in range), % ticks, eps_bar tick labels (all, or only those in `ticks`)."""
    lo, hi = ax.get_ylim()
    if lo <= 0 <= hi:
        ax.axhline(0, color="0.55", ls=":", lw=0.8, zorder=0)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(range(len(eps)), [f"{e:g}" if ticks is None or e in ticks else "" for e in eps])
    ax.set_ylabel("")


WELFARE_LEGEND = ([Patch(facecolor=c, edgecolor="0.25") for c in (DEEP[7], DEEP[0], DEEP[1])],
                  ["Optimal solution", "Max. over optimal solutions", "Min. over optimal solutions"])


def _pct_boxes(ax, d: pd.DataFrame, cols: list[str], colors: list, eps, width=0.8):
    """Figure 3's convention: box P25-P75, line = median, whiskers P5-P95, crosses at the min and max over days
    (in the box's colour). One box per eps_bar and column, dodged like seaborn's hue boxes."""
    w = width / len(cols)
    for j, (col, color) in enumerate(zip(cols, colors)):
        pos = np.arange(len(eps)) + (j - (len(cols) - 1) / 2) * w
        stats, lo, hi = [], [], []
        for e in eps:
            v = d.loc[d.eps_bar == e, col].dropna()
            q = v.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            stats.append({"whislo": q[0.05], "q1": q[0.25], "med": q[0.5], "q3": q[0.75], "whishi": q[0.95],
                          "fliers": []})
            lo.append(v.min()); hi.append(v.max())
        ax.bxp(stats, positions=pos, widths=0.8 * w, showfliers=False, patch_artist=True,
               boxprops={"facecolor": color, "edgecolor": "0.25", "linewidth": 0.7},
               medianprops={"color": "0.1", "linewidth": 1}, whiskerprops={"color": "0.25", "linewidth": 0.7},
               capprops={"color": "0.25", "linewidth": 0.7})
        for ys in (lo, hi):
            ax.scatter(pos, ys, marker="x", s=10, color=color, linewidths=0.9, zorder=3)


def fig1_welfare(run: Run, whiskers: str = "tukey"):
    """whiskers='tukey': seaborn boxes (whiskers to the last day within 1.5 IQR, outliers not drawn);
    whiskers='p5p95': Figure 3's convention (whiskers P5-P95, crosses at the min and max over days)."""
    d = run.k1
    eps = sorted(d.eps_bar.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), layout="constrained")
    if whiskers == "p5p95":
        _pct_boxes(axes[0], d, ["profit_opt_share"], [DEEP[7]], eps, width=0.6)
        _pct_boxes(axes[1], d, BY_BOUND["WF"], [DEEP[0], DEEP[1]], eps)
        _pct_boxes(axes[2], d, BY_BOUND["WT"], [DEEP[0], DEEP[1]], eps)
    else:
        _profit_box(axes[0], d)
        _welfare_box(axes[1], d, "WF")
        _welfare_box(axes[2], d, "WT")
    for ax, title in zip(axes, ["Platform Profit", "Farmer Welfare", "Intermediary Welfare"]):
        ax.set_title(title, fontsize=TITLE)
        _share_axis(ax, eps)
        ax.set_xlabel(EPS_LABEL)
    axes[0].set_ylabel("Share of total fruit value")
    sns.despine(fig)
    fig.legend(*WELFARE_LEGEND, loc="outside lower center", ncol=3)
    numbers = d.groupby("eps_bar")[["profit_opt_share", "WF_min_share", "WF_max_share", "WT_min_share",
                                    "WT_max_share", "WF_ref_share"]].mean()
    return fig, numbers


# ------------------------------------------------------------------------------------------- Figure 2
def _rank_profile(rows: pd.DataFrame, col: str, n: int) -> np.ndarray:
    """Share of rows at each within-scenario rank 1..n; a tie spreads its weight evenly over the ranks it spans."""
    w = np.zeros(n)
    for lo, hi in rows[[f"lo_{col}", f"hi_{col}"]].to_numpy():
        w[lo - 1:hi] += 1 / (hi - lo + 1)
    return w / max(len(rows), 1)


def _ineff_tables(run: Run) -> list[pd.DataFrame]:
    """Share inefficient by (kappa_dev x eps_bar) at kappa_cost = 1, and by (kappa_dev x kappa_cost) at eps_bar = 3."""
    r = run.runs
    return [r[r.kappa_cost == 1].pivot_table(index="kappa_dev", columns="eps_bar", values="inefficient"),
            r[r.eps_bar == 3].pivot_table(index="kappa_dev", columns="kappa_cost", values="inefficient")]


def _swap_profiles(run: Run):
    """Rank profiles (by rho_t and sigma_t) of swapped-in / swapped-out intermediaries, inefficient kappa = 1 scenarios."""
    i = run.inter
    ii = i[i.inefficient & (i.kappa_dev == 1) & (i.kappa_cost == 1)].copy()
    g = ii.groupby(KEY)
    n = int(g.size().max())
    for v in ["rho_t", "sigma_t"]:
        ii[f"lo_{v}"] = g[v].rank(method="min").astype(int)
        ii[f"hi_{v}"] = g[v].rank(method="max").astype(int)
    roles = {"In": ii[ii.in_opt & ~ii.in_eff], "Out": ii[~ii.in_opt & ii.in_eff]}
    prof = {v: np.vstack([_rank_profile(roles[k], v, n) for k in roles]) for v in ["rho_t", "sigma_t"]}
    return prof, list(roles), n, g.ngroups


# Heatmaps: one hue, white = 0% to dark blue = the figure's maximum (one scale per figure), the value in % printed
# in each cell (`annot`), and masked cells (too few observations) in light gray.
HEAT = sns.color_palette("Blues", as_cmap=True).with_extremes(bad="0.88")
MIN_OBS = 30   # cells with fewer (weighted) observations are masked


def _annotate(ax, values: np.ndarray, vmax: float, fontsize: float, extent=None):
    """Write 100 * value (no decimals) in each unmasked cell; white text on dark cells."""
    nr, nc = values.shape
    for i in range(nr):
        for j in range(nc):
            v = values[i, j]
            if np.isfinite(v):
                x, y = (j, i) if extent is None else (extent[0] + 0.5 + j, extent[3] + 0.5 + i)
                ax.text(x, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=fontsize,
                        color="white" if v > 0.6 * vmax else "0.15")


def _heat(ax, values, vmax: float, annot: float | None = None, **kw):
    """imshow on HEAT; NaN cells are masked (gray). annot = font size of the cell labels, None = no labels."""
    a = np.asarray(values, float)
    im = ax.imshow(np.ma.masked_invalid(a), aspect="auto", cmap=HEAT, vmin=0, vmax=vmax, **kw)
    if annot:
        _annotate(ax, a, vmax, annot, kw.get("extent"))
    return im


def _ineff_heat(ax, t: pd.DataFrame, vmax: float, annot: float | None = None):
    im = _heat(ax, t.values, vmax, annot, origin="lower")
    ax.set_xticks(range(t.shape[1]), [f"{v:g}" for v in t.columns])
    ax.set_yticks(range(t.shape[0]), [f"{v:g}" for v in t.index])
    return im


def _rank_heat(ax, p: np.ndarray, roles: list[str], n: int, vmax: float, annot: float | None = None):
    im = _heat(ax, p, vmax, annot, extent=(0.5, n + 0.5, 1.5, -0.5))
    ax.axhline(0.5, color="white", lw=1)
    ax.set_yticks([0, 1], roles)
    ax.tick_params(axis="y", length=0)
    return im


def _colorbar(fig, im, axes, label=None, **kw):
    cb = fig.colorbar(im, ax=axes, **kw)
    cb.ax.yaxis.set_major_formatter(PCT)
    cb.outline.set_linewidth(0.5)
    if label:
        cb.set_label(label)
    return cb


# --------------------------------------------------------------------- Figure 2: who is matched (heatmaps)
# One observation = one truck in one instance (14 per instance). Cell value = share of observations matched in y*.
# Layout 1: x = rank of sigma_t(kappa_cost) within the instance (1 = cheapest), y = rank of rho_t (1 = lowest).
# Layout 2: x = cost rank - k, k = |y_eff| (y_eff is always the k cheapest trucks, so x <= 0 means in y_eff),
#           tails pooled at -3 and +5; y = rho_t in tons, binned [0, 5), [5, 9), [9, 12), [12, inf), K = 9 marked.
# Ties: rho_t ties are common (trucks with no farmers have rho_t = eps_t). A truck whose value is tied over ranks
# lo..hi is spread evenly over those ranks, weight 1 / (hi - lo + 1) on each: the tie's average rank, without
# forcing the tie into one row. sigma_t has no ties in the case-study runs; it gets the same treatment if it had.
SHIFT_LO, SHIFT_HI = -3, 5
SHIFT_LABELS = [f"≤{SHIFT_LO}".replace("-", "−")] + [str(s).replace("-", "−") for s in range(SHIFT_LO + 1, SHIFT_HI)] + [f"≥{SHIFT_HI}"]
RHO_EDGES, RHO_BIN_LABELS = [0, 5, 9, 12, np.inf], ["<5", "5–9", "9–12", "≥12"]
K_TONS = 9.0


def _spread(d: pd.DataFrame, lo: str, hi: str, out: str) -> pd.DataFrame:
    """One row per (observation, rank in lo..hi), the weight w divided evenly over the ranks."""
    size = (d[hi] - d[lo] + 1).to_numpy()
    e = d.loc[d.index.repeat(size)].copy()
    e[out] = e[lo].to_numpy() + np.concatenate([np.arange(s) for s in size])
    e["w"] = e["w"].to_numpy() / np.repeat(size, size)
    return e.reset_index(drop=True)


def match_obs(run: Run, inefficient_only: bool = False) -> pd.DataFrame:
    """Truck-instance observations with ranks, k = |y_eff|, matched (in y*) and profit (max-W_T solution)."""
    i = run.inter
    if inefficient_only:
        i = i[i.inefficient]
    g = i.groupby(KEY)
    d = pd.DataFrame({
        "c_lo": g.sigma_t.rank(method="min").astype(int), "c_hi": g.sigma_t.rank(method="max").astype(int),
        "r_lo": g.rho_t.rank(method="min").astype(int), "r_hi": g.rho_t.rank(method="max").astype(int),
        "k": g.in_eff.transform("sum").astype(int), "rho": i.rho_t, "matched": i.in_opt.astype(float),
        "earns": (i.profit_ref > 1e3).astype(float), "w": 1.0})
    return _spread(d, "c_lo", "c_hi", "cost_rank")


def _wmean(e: pd.DataFrame, row: str, col: str, value: str, rows, cols):
    """Weighted share of `value` and weighted counts by (row, col), reindexed to the full grid."""
    g = e.assign(wv=e.w * e[value]).groupby([row, col], observed=False)[["wv", "w"]].sum()
    n = g.w.unstack(col).reindex(index=rows, columns=cols).fillna(0.0)
    s = (g.wv / g.w).unstack(col).reindex(index=rows, columns=cols)
    return s, n


def match_tables(run: Run, inefficient_only: bool = False, value: str = "matched", matched_only: bool = False):
    """(layout 1 share, layout 1 counts, layout 2 share, layout 2 counts); rows = rho, columns = cost."""
    e = match_obs(run, inefficient_only)
    if matched_only:
        e = e[e.matched == 1]
    n_tr = int(e.cost_rank.max())
    e1 = _spread(e, "r_lo", "r_hi", "rho_rank")
    s1, n1 = _wmean(e1, "rho_rank", "cost_rank", value, range(1, n_tr + 1), range(1, n_tr + 1))
    e2 = e.assign(shift=pd.Categorical.from_codes((e.cost_rank - e.k).clip(SHIFT_LO, SHIFT_HI) - SHIFT_LO,
                                                  SHIFT_LABELS),
                  rho_bin=pd.cut(e.rho, RHO_EDGES, labels=RHO_BIN_LABELS, right=False))
    s2, n2 = _wmean(e2, "rho_bin", "shift", value, RHO_BIN_LABELS, SHIFT_LABELS)
    for t in (s1, n1, s2, n2):
        t.index.name, t.columns.name = ("ρ_t rank", "cost rank") if t.shape[0] == n_tr else ("ρ_t (t)", "cost rank − k")
    return s1, n1, s2, n2


def _layout1_axes(ax, n):
    ax.set_xticks(range(n), [str(v) if v in (1, 5, 10, n) else "" for v in range(1, n + 1)])
    ax.set_yticks(range(n), [str(v) if v in (1, 5, 10, n) else "" for v in range(1, n + 1)])


def _layout2_axes(ax, extend: float = 0.0):
    """Ticks and the K line (rho_t = K = 9 t, between the 5-9 and 9-12 bins); extend = how far (axes fraction) the
    line runs past each side of the panel."""
    ax.set_xticks(range(len(SHIFT_LABELS)), SHIFT_LABELS)
    ax.set_yticks(range(len(RHO_BIN_LABELS)), RHO_BIN_LABELS)
    ax.plot([-extend, 1 + extend], [1.5, 1.5], transform=ax.get_yaxis_transform(), color=DEEP[3], lw=1.2,
            ls="--", clip_on=False)
    ax.text(1 + extend + 0.01, 1.5, r"$K$", transform=ax.get_yaxis_transform(), color=DEEP[3], fontsize=8,
            ha="left", va="center")


def fig2_matching(run: Run, annot=(4.0, 6.5)):
    """Figure 2: share matched in y*, two layouts (columns) x two samples (rows: all, inefficient instances)."""
    rows = [("All instances", False), ("Inefficient instances", True)]
    tabs = {lab: match_tables(run, ineff) for lab, ineff in rows}
    masked = {lab: (s1.where(n1 >= MIN_OBS), s2.where(n2 >= MIN_OBS)) for lab, (s1, n1, s2, n2) in tabs.items()}
    vmax = max(np.nanmax(t.values) for pair in masked.values() for t in pair)
    with plt.rc_context(FRAME):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), width_ratios=[1.25, 1], layout="constrained")
        for r, (lab, _) in enumerate(rows):
            m1, m2 = masked[lab]
            n_inst = int(tabs[lab][1].values.sum() / tabs[lab][1].shape[0])
            im = _heat(axes[r, 0], m1.values, vmax, annot[0], origin="lower")
            _layout1_axes(axes[r, 0], m1.shape[0])
            _heat(axes[r, 1], m2.values, vmax, annot[1], origin="lower")
            _layout2_axes(axes[r, 1])
            axes[r, 0].set_ylabel(f"{lab} ({n_inst:,})\n" + r"Rank of $\rho_t$ (1 = lowest)")
            axes[r, 1].set_ylabel(r"$\rho_t$ (tons)")
        axes[0, 0].set_title("Cost Rank and Deviation-Potential Rank", fontsize=TITLE)
        axes[0, 1].set_title(r"Cost Rank Relative to $|y_{\mathrm{eff}}|$", fontsize=TITLE)
        axes[1, 0].set_xlabel("Rank of fixed cost (1 = cheapest)")
        axes[1, 1].set_xlabel(r"Rank of fixed cost $-$ $|y_{\mathrm{eff}}|$")
        _colorbar(fig, im, axes, r"Share matched in $y^\star$", aspect=40, shrink=0.8)
    numbers = {f"{lab}: {part}": t for lab, ts in tabs.items()
               for part, t in zip(["layout 1 share", "layout 1 count", "layout 2 share", "layout 2 count"], ts)}
    return fig, numbers


# The paper's Figure 2 (no y_eff in the text, so the layout-2 axes are in words)
LAYOUT2_X = "Fixed cost rank relative to efficient matching"
LAYOUT2_Y = r"Deviation potential $\rho_t$ (tons)"
EPS_LABEL_2 = "Mean ambiguity level\n" + r"$\bar\epsilon$ (tons)"
DEV_LABEL_2 = "Spread in deviation\n" + r"potential $\kappa_{\mathrm{dev}}$"
# layout-2 ticks with signs on the positive side (+1 ... >=+5)
SHIFT_LABELS_SIGNED = [lab if lab.startswith(("≤", "−", "0")) else ("≥+" + lab[1:] if lab.startswith("≥") else "+" + lab)
                       for lab in SHIFT_LABELS]
EFF_EDGE = SHIFT_LABELS.index("0") + 0.5   # between ranks 0 and +1: x <= 0 is the efficient matching


def _efficient_boundary(ax, label: bool, extend: float = 0.06):
    """Dashed vertical line between ranks 0 and +1 (the K line's style), running `extend` (axes fraction) past
    the panel's bottom and, with label=True, up between the two sides' names, written next to it above the
    columns."""
    tr = ax.get_xaxis_transform()
    ax.plot([EFF_EDGE, EFF_EDGE], [-extend, 1 + (2.0 if label else 1) * extend], transform=tr, color=DEEP[3],
            lw=1.2, ls="--", clip_on=False)
    if label:
        ax.text(EFF_EDGE - 0.15, 1.015, "in the efficient matching", transform=tr, ha="right", va="bottom",
                fontsize=8)
        ax.text(EFF_EDGE + 0.15, 1.015, "outside", transform=tr, ha="left", va="bottom", fontsize=8)


def fig2_paper(run: Run, stacked: bool = False, annot=7.0):
    """One row: the two heatmaps of the share of instances with an inefficient optimal matching (left: by eps_bar,
    centre: by kappa_cost, both by kappa_dev) and, on the right, layout 2 (share of intermediaries matched in y*)
    on all instances (stacked=False, version a) or on all instances above inefficient instances (stacked=True,
    version b). No colour bars: every cell prints its value (two colour scales, one per group). The centre panel
    is half as wide as the left one; panels are placed by hand on one grid (not constrained layout)."""
    left = _ineff_tables(run)
    samples = [("All Instances", False)] + ([("Inefficient Instances", True)] if stacked else [])
    tabs = {lab: match_tables(run, ineff) for lab, ineff in samples}
    right = {lab: s2.where(n2 >= MIN_OBS) for lab, (_, _, s2, n2) in tabs.items()}
    nr = len(samples)
    with plt.rc_context(FRAME):
        fig = plt.figure(figsize=(7.0, 3.2 if stacked else 2.6))
        top, bottom = (0.78, 0.19) if stacked else (0.83, 0.25)
        # [inefficiency group | gap (right panel's y label and ticks) | who-is-matched panel]
        outer = fig.add_gridspec(1, 3, width_ratios=[1.62, 0.36, 1.12], wspace=0.0,
                                 left=0.105, right=0.97, bottom=bottom, top=top)
        gl = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.5], wspace=0.06)
        gr = outer[0, 2].subgridspec(nr, 1, hspace=0.35)
        axes = [fig.add_subplot(gl[0, 0])]
        axes.append(fig.add_subplot(gl[0, 1], sharey=axes[0]))
        vmax = max(t.values.max() for t in left)
        for ax, t, xl in zip(axes, left, [EPS_LABEL_2, COST_LABEL]):
            _ineff_heat(ax, t, vmax, annot=annot)
            ax.set_xlabel(xl)
        axes[1].tick_params(axis="y", labelleft=False)
        axes[0].set_ylabel(DEV_LABEL_2)
        axr = [fig.add_subplot(gr[k, 0]) for k in range(nr)]
        vmax = max(np.nanmax(m.values) for m in right.values())
        for k, (ax, (lab, _)) in enumerate(zip(axr, samples)):
            _heat(ax, right[lab].values, vmax, annot, origin="lower")
            _layout2_axes(ax, extend=0.03)
            ax.set_xticks(range(len(SHIFT_LABELS_SIGNED)), SHIFT_LABELS_SIGNED)
            _efficient_boundary(ax, label=k == 0)
            if stacked:   # sample name centred above the panel (above the column labels on the first)
                ax.text(0.5, 1.20 if k == 0 else 1.04, lab, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=8, style="italic")
        for ax in axr[:-1]:
            ax.tick_params(axis="x", length=0, labelbottom=False)
        axr[-1].set_xlabel(LAYOUT2_X)
        if stacked:
            fig.text(axr[0].get_position().x0 - 0.075, 0.5 * (bottom + top), LAYOUT2_Y, rotation=90,
                     ha="center", va="center", fontsize=9)
        else:
            axr[0].set_ylabel(LAYOUT2_Y)
        # group titles centred over each group's panels, at a common height above the column labels
        for group, title in [(axes, "Instances with an Inefficient Optimal Matching (%)"),
                             (axr, "Intermediaries Who Are Matched (%)")]:
            x0, x1 = group[0].get_position().x0, group[-1].get_position().x1
            fig.text(0.5 * (x0 + x1), top + (0.11 if stacked else 0.075), title, ha="center", va="bottom",
                     fontsize=TITLE)
    numbers = {"share_inefficient_kcost1": left[0], "share_inefficient_eps3": left[1]}
    numbers |= {f"{lab}: layout 2 {part}": t for lab, (_, _, s2, n2) in tabs.items()
                for part, t in [("share", s2), ("count", n2)]}
    return fig, numbers


def fig2_rents(run: Run, annot=6.5, words: bool = False):
    """Optional fifth panel: layout 2, all instances, share of matched trucks earning > 1,000 IDR (max-W_T)."""
    _, _, s2, n2 = match_tables(run, value="earns", matched_only=True)
    m = s2.where(n2 >= MIN_OBS)
    with plt.rc_context(FRAME):
        fig, ax = plt.subplots(figsize=(3.6, 2.2), layout="constrained")
        im = _heat(ax, m.values, np.nanmax(m.values), annot, origin="lower")
        _layout2_axes(ax)
        ax.set_ylabel(LAYOUT2_Y if words else r"$\rho_t$ (tons)")
        ax.set_xlabel(LAYOUT2_X if words else r"Rank of fixed cost $-$ $|y_{\mathrm{eff}}|$")
        ax.set_title("Matched Trucks Earning a Rent", fontsize=TITLE)
        _colorbar(fig, im, ax, "Share of matched trucks")
    return fig, {"share earning > 1,000 IDR": s2, "matched trucks (count)": n2}


def fig2_inefficiency(run: Run):
    """Share of inefficient instances (two heatmaps) and the ranks of swapped trucks (the earlier Figure 2)."""
    left = _ineff_tables(run)
    prof, roles, n, n_scen = _swap_profiles(run)

    with plt.rc_context(FRAME):
        fig = plt.figure(figsize=(7.0, 2.3), layout="constrained")
        sl, sr = fig.subfigures(1, 2, width_ratios=[2.1, 1], wspace=0.02)
        axes = sl.subplots(1, 2, sharey=True)
        vmax = max(t.values.max() for t in left)
        for ax, t, xl in zip(axes, left, [EPS_LABEL, COST_LABEL]):
            im = _ineff_heat(ax, t, vmax, annot=5.5)
            ax.set_xlabel(xl)
        axes[0].set_ylabel(DEV_LABEL)
        sl.suptitle("Fraction Inefficient", fontsize=TITLE)
        _colorbar(sl, im, axes, aspect=20)
        sr.suptitle("Swapped", fontsize=TITLE)
        axes = sr.subplots(2, 1, sharex=True)
        vmax = max(p.max() for p in prof.values())
        for ax, v, lab in zip(axes, ["rho_t", "sigma_t"], [r"$\rho_t$", r"$\sigma_t$"]):
            im = _rank_heat(ax, prof[v], roles, n, vmax, annot=4.0)
            ax.set_ylabel(lab, rotation=0, ha="right", va="center")
        axes[1].set_xticks([1, n], ["Lowest", "Highest"])
        axes[1].set_xlabel("Rank among intermediaries")
        axes[0].tick_params(axis="x", length=0)
        _colorbar(sr, im, axes, aspect=20)
    numbers = {"share_inefficient_kcost1": left[0], "share_inefficient_eps3": left[1],
               "rank_rho": pd.DataFrame(prof["rho_t"], index=roles, columns=range(1, n + 1)),
               "rank_sigma": pd.DataFrame(prof["sigma_t"], index=roles, columns=range(1, n + 1)),
               "inefficient_instances_k1": n_scen}
    return fig, numbers


# ------------------------------------------------------------------------------------------- Figure 3
GAP_BOXES = [("Minimum-cost matching", "gap_eff", DEEP[0]), ("Network-prioritized", "gap_npmc", DEEP[2])]


def _gap_boxes(axL, ii: pd.DataFrame, eps) -> dict:
    """Heuristic gaps (% of V) by eps_bar over inefficient scenarios: boxes P25-P75, whiskers P5-P95, x = max."""
    boxes = GAP_BOXES
    W = 0.78 / len(boxes) - 0.02
    rows = {}
    for j, (lab, col, color) in enumerate(boxes):
        stats = []
        for e in eps:
            gp = 100 * ii.loc[ii.eps_bar == e, col].clip(lower=0)
            q = gp.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            stats.append({"whislo": q[0.05], "q1": q[0.25], "med": q[0.5], "q3": q[0.75], "whishi": q[0.95],
                          "fliers": []})
            rows[(lab, e)] = {"median": q[0.5], "p95": q[0.95], "max": gp.max()}
        pos = np.arange(len(eps)) + (j - (len(boxes) - 1) / 2) * (W + 0.02)
        axL.bxp(stats, positions=pos, widths=W, showfliers=False, patch_artist=True,
                boxprops={"facecolor": color, "edgecolor": "0.25", "linewidth": 0.7},
                medianprops={"color": "0.1", "linewidth": 1}, whiskerprops={"color": "0.25", "linewidth": 0.7},
                capprops={"color": "0.25", "linewidth": 0.7})
        axL.scatter(pos, [rows[(lab, e)]["max"] for e in eps], marker="x", s=14, color=color, linewidths=1.0,
                    zorder=3)
        for p_, st in zip(pos, stats):
            if st["q3"] < 100 * TAU:   # a box collapsed at zero: a thick bar on the zero line
                axL.plot([p_ - W / 2, p_ + W / 2], [0, 0], color=color, lw=4, solid_capstyle="butt", zorder=4)
    axL.set_yscale("symlog", linthresh=0.01, linscale=0.6)
    axL.set_ylim(-0.002, 15)
    axL.set_yticks([0, 0.01, 0.1, 1, 10], ["0", "0.01", "0.1", "1", "10"])
    return rows


def _gap_legend():
    handles = [Patch(facecolor=c, edgecolor="0.25") for _, _, c in GAP_BOXES]
    handles.append(plt.Line2D([], [], marker="x", color="0.25", ls="none", markersize=4))
    return handles, [b[0] for b in GAP_BOXES] + ["Maximum"]


def _npm_optimal(ii: pd.DataFrame) -> pd.Series:
    """Share of inefficient scenarios in which capped NPM is within tau of Pi*, by eps_bar."""
    return ii.assign(ok=ii.gap_npmc < TAU).groupby("eps_bar").ok.mean()


def fig3_heuristics(run: Run):
    ii = run.runs[run.runs.inefficient]
    eps = sorted(ii.eps_bar.unique())
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1, 1]},
                                   layout="constrained")
    rows = _gap_boxes(axL, ii, eps)
    axL.set_xticks(range(len(eps)), [f"{e:g}" for e in eps])
    axL.set_xlabel(EPS_LABEL)
    axL.set_ylabel(r"Gap to $\Pi^\star$ (% of $V$)")
    fig.legend(*_gap_legend(), loc="outside lower center", ncol=3)
    axL.set_title("Gap to Optimum", fontsize=TITLE)
    ok = _npm_optimal(ii)
    axR.plot(ok.index, 100 * ok, color=DEEP[2], marker="s", lw=1.6, ms=3.5)
    axR.set_xticks(eps)
    axR.set_ylim(0, 102)
    axR.set_xlabel(EPS_LABEL)
    axR.set_ylabel("Share of inefficient instances (%)")
    axR.set_title("Network-Prioritized Optimal", fontsize=TITLE)
    sns.despine(fig)
    numbers = pd.DataFrame(rows).T
    numbers.index.names = ["heuristic", "eps_bar"]
    return fig, {"gaps (% of V)": numbers, "npm optimal": ok}


# ----------------------------------------------------------------------------------- robustness figure
def fig_premium(values: pd.Series, labels: dict[str, tuple[str, str]], main="main", dist: pd.DataFrame | None = None):
    """Premium needed at eps_bar = 9 (share of fruit value), one bar per variant (the headline: mean over days),
    grouped as in the tables. With `dist` (index = variants; columns min, median, P95, max of the daily premium),
    each bar also carries the spread over days: a line from min to max, a dot at the median and a tick at P95."""
    v = values.dropna()
    groups = list(dict.fromkeys(labels[k][1] for k in v.index))
    colour = dict(zip(groups, DEEP))
    fig, ax = plt.subplots(figsize=(5.2 if dist is not None else 4.6, 0.24 * len(v) + 0.7), layout="constrained")
    y = np.arange(len(v))[::-1]
    ax.barh(y, 100 * v.values, color=[colour[labels[k][1]] for k in v.index], height=0.7, alpha=0.85 if dist is not None else 1)
    ax.axvline(100 * values[main], color=DEEP[3], ls="--", lw=0.9)
    handles, names = [Patch(color=colour[g]) for g in groups], list(groups)
    if dist is not None:
        d = dist.reindex(v.index)
        ax.hlines(y, 100 * d["min"], 100 * d["max"], color="0.2", lw=0.9, zorder=3)
        ax.plot(100 * d["median"], y, "o", ms=3.2, mfc="white", mec="0.2", mew=0.9, zorder=4)
        ax.plot(100 * d["P95"], y, "|", ms=7, mew=1.4, color="0.2", zorder=4)
        handles += [Patch(color="0.6"), plt.Line2D([], [], color="0.2", lw=0.9),
                    plt.Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="0.2"),
                    plt.Line2D([], [], marker="|", ls="", ms=7, mew=1.4, color="0.2")]
        names += ["Mean over days (bar)", "Min to max over days", "Median", "P95"]
    ax.set_yticks(y, [labels[k][0] for k in v.index])
    ax.set_xlabel(r"Premium needed at $\bar\epsilon = 9$ (% of fruit value)")
    ax.legend(handles, names, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    sns.despine(fig)
    return fig


# ------------------------------------------------------------------------------- robustness grids
# One figure per paper panel, one subplot per variant. Rows are the variant groups of the robustness
# tables (mills, days, fractional, pipeline, restricted); axes are shared so the variants compare at a
# glance. Where a reference helps, the main run's values are drawn on every subplot as a gray dotted line.
EPS_TICKS = (1, 5, 9)
NCOLS = 6


def _grid(runs: list[Run], labels: dict, row_h=1.15, sharex=True, sharey=True):
    """Subplots for `runs`, one row per group in the order the groups first appear. Returns fig, {name: ax}."""
    groups: dict[str, list[Run]] = {}
    for r in runs:
        groups.setdefault(labels[r.name][1], []).append(r)
    fig, axes = plt.subplots(len(groups), NCOLS, figsize=(7.0, row_h * len(groups) + 0.7), sharex=sharex,
                             sharey=sharey, layout="constrained", squeeze=False)
    out, spare = {}, []
    for i, (g, rs) in enumerate(groups.items()):
        for j in range(NCOLS):
            ax = axes[i, j]
            if j < len(rs):
                out[rs[j].name] = ax
                ax.set_title(_wrap(labels[rs[j].name][0]), fontsize=8)
            else:
                ax.axis("off")
                spare.append(ax)
        axes[i, 0].set_ylabel(g, fontsize=8)
    fig.spare = spare   # empty cells; the legend goes in the first row's last one
    return fig, out


def _wrap(label: str) -> str:
    return textwrap.fill(label, 17)


def _legend(fig, handles, labels):
    """Legend in an empty grid cell (top right) if there is one, else below the figure."""
    if fig.spare:
        ax = fig.spare[0 if len(fig.spare) == 1 else _first_row_last(fig)]
        ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.0, 1.0)).set_in_layout(False)   # do not widen that grid column
    else:
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels))


def _first_row_last(fig) -> int:
    top = max(ax.get_position().y0 for ax in fig.spare)
    cands = [i for i, ax in enumerate(fig.spare) if ax.get_position().y0 == top]
    return max(cands, key=lambda i: fig.spare[i].get_position().x0)


def _finish(fig, title, xlabel, ylabel=None):
    fig.suptitle(title, fontsize=TITLE)
    fig.supxlabel(xlabel, fontsize=9)
    if ylabel:
        fig.supylabel(ylabel, fontsize=9)


def rob_profit(runs: list[Run], labels: dict, main: Run):
    """Pi*/V by eps_bar (kappa = 1), every variant; dotted = main-run medians."""
    eps = sorted(main.k1.eps_bar.unique())
    ref = main.k1.groupby("eps_bar").profit_opt_share.median().reindex(eps)
    fig, axes = _grid(runs, labels)
    for r in runs:
        ax = axes[r.name]
        _profit_box(ax, r.k1)
        ax.plot(range(len(eps)), ref.values, color="0.55", ls=":", lw=1, zorder=5)
        _share_axis(ax, eps, EPS_TICKS)
        ax.set_xlabel("")
    _relabel_rows(axes, runs, labels)
    sns.despine(fig)
    _finish(fig, "Platform Profit", EPS_LABEL, "Share of total fruit value")
    _legend(fig, [Patch(facecolor=DEEP[7], edgecolor="0.25"), plt.Line2D([], [], color="0.55", ls=":")],
            ["Optimal solution", "Main run, median"])
    return fig


def rob_welfare(runs: list[Run], labels: dict, who: str):
    """W_F/V (who='WF') or W_T/V (who='WT') by eps_bar (kappa = 1), max-W_F and max-W_T solutions."""
    eps = sorted(runs[0].k1.eps_bar.unique())
    fig, axes = _grid(runs, labels)
    for r in runs:
        ax = axes[r.name]
        _welfare_box(ax, r.k1, who)
        _share_axis(ax, eps, EPS_TICKS)
        ax.set_xlabel("")
    _relabel_rows(axes, runs, labels)
    sns.despine(fig)
    _finish(fig, {"WF": "Farmer Welfare", "WT": "Intermediary Welfare"}[who], EPS_LABEL, "Share of total fruit value")
    _legend(fig, WELFARE_LEGEND[0][1:], WELFARE_LEGEND[1][1:])
    return fig


def rob_inefficiency(runs: list[Run], labels: dict, which: int):
    """Share inefficient heatmap: which=0 (kappa_dev x eps_bar, kappa_cost = 1), 1 (kappa_dev x kappa_cost, eps_bar = 3)."""
    tabs = {r.name: _ineff_tables(r)[which] for r in runs}
    vmax = max(t.values.max() for t in tabs.values())
    with plt.rc_context(FRAME):
        fig, axes = _grid(runs, labels)
        for r in runs:
            t = tabs[r.name]
            im = _ineff_heat(axes[r.name], t, vmax)
            if which == 0:
                axes[r.name].set_xticks(range(t.shape[1]), [f"{v:g}" if v in EPS_TICKS else "" for v in t.columns])
        _relabel_rows(axes, runs, labels)
        _colorbar(fig, im, list(axes.values()), aspect=30)
    title = ["Fraction Inefficient, κ_cost = 1", "Fraction Inefficient, ε̄ = 3"][which]
    _finish(fig, title, [EPS_LABEL, COST_LABEL][which], DEV_LABEL)
    return fig


def rob_swaps(runs: list[Run], labels: dict, var: str):
    """Rank profile (by var = 'rho_t' or 'sigma_t') of swapped-in / swapped-out intermediaries, inefficient kappa = 1."""
    sw = {r.name: _swap_profiles(r) for r in runs}
    vmax = max(p[0][var].max() for p in sw.values())
    with plt.rc_context(FRAME):
        fig, axes = _grid(runs, labels, row_h=1.0, sharex=False)
        for r in runs:
            prof, roles, n, n_scen = sw[r.name]
            ax = axes[r.name]
            im = _rank_heat(ax, prof[var], roles, n, vmax)
            ax.set_xticks([1, n], ["Low", "High"])
            ax.set_title(f"{_wrap(labels[r.name][0])}\n({n_scen} instances)", fontsize=8)
        _relabel_rows(axes, runs, labels)
        _colorbar(fig, im, list(axes.values()), aspect=30)
    _finish(fig, {"rho_t": r"Swapped, by $\rho_t$", "sigma_t": r"Swapped, by $\sigma_t$"}[var],
            "Rank among intermediaries")
    return fig


def rob_gaps(runs: list[Run], labels: dict):
    """Heuristic gaps by eps_bar over each variant's inefficient scenarios."""
    fig, axes = _grid(runs, labels, row_h=1.3)
    for r in runs:
        ii = r.runs[r.runs.inefficient]
        eps = sorted(r.runs.eps_bar.unique())
        _gap_boxes(axes[r.name], ii, eps)
        axes[r.name].set_xticks(range(len(eps)), [f"{e:g}" if e in EPS_TICKS else "" for e in eps])
    _relabel_rows(axes, runs, labels)
    sns.despine(fig)
    _finish(fig, "Gap to Optimum", EPS_LABEL, r"Gap to $\Pi^\star$ (% of $V$)")
    _legend(fig, *_gap_legend())
    return fig


def rob_npm(runs: list[Run], labels: dict, main: Run):
    """Share of inefficient scenarios where capped NPM attains Pi* within tau; dotted = main run."""
    ref = _npm_optimal(main.runs[main.runs.inefficient])
    fig, axes = _grid(runs, labels)
    for r in runs:
        ax = axes[r.name]
        ok = _npm_optimal(r.runs[r.runs.inefficient])
        ax.plot(ref.index, 100 * ref, color="0.55", ls=":", lw=1)
        ax.plot(ok.index, 100 * ok, color=DEEP[2], marker="s", lw=1.2, ms=2.5)
        ax.set_xticks(list(EPS_TICKS))
        ax.set_ylim(0, 102)
    _relabel_rows(axes, runs, labels)
    sns.despine(fig)
    _finish(fig, "Network-Prioritized Optimal", EPS_LABEL, "Share of inefficient instances (%)")
    _legend(fig, [plt.Line2D([], [], color=DEEP[2], marker="s", ms=2.5), plt.Line2D([], [], color="0.55", ls=":")],
            ["Variant", "Main run"])
    return fig


def rob_matching(runs: list[Run], labels: dict, layout: int, inefficient_only: bool):
    """New Figure 2 as a grid: share matched in y*, layout 1 (cost rank x rho_t rank) or 2 (cost rank - k x rho_t
    bins), on all or on inefficient instances; common colour scale, cells with < MIN_OBS observations masked."""
    tabs = {}
    for r in runs:
        s1, n1, s2, n2 = match_tables(r, inefficient_only)
        tabs[r.name] = s1.where(n1 >= MIN_OBS) if layout == 1 else s2.where(n2 >= MIN_OBS)
    vmax = max(np.nanmax(t.values) for t in tabs.values())
    with plt.rc_context(FRAME):
        fig, axes = _grid(runs, labels, row_h=1.15)
        for r in runs:
            t, ax = tabs[r.name], axes[r.name]
            im = _heat(ax, t.values, vmax, origin="lower")
            if layout == 1:
                n = t.shape[0]
                ax.set_xticks([0, n - 1], ["1", str(n)])
                ax.set_yticks([0, n - 1], ["1", str(n)])
            else:
                ax.set_xticks([0, -SHIFT_LO, len(SHIFT_LABELS) - 1],
                              [SHIFT_LABELS[0], "0", SHIFT_LABELS[-1]])
                ax.set_yticks(range(len(RHO_BIN_LABELS)), RHO_BIN_LABELS)
                ax.axhline(1.5, color=DEEP[3], lw=0.8, ls="--")
            ax.tick_params(labelsize=7)
        _relabel_rows(axes, runs, labels)
        _colorbar(fig, im, list(axes.values()), r"Share matched in $y^\star$", aspect=30)
    sample = "Inefficient Instances" if inefficient_only else "All Instances"
    if layout == 1:
        _finish(fig, f"Matched in $y^\\star$ by Cost and $\\rho_t$ Rank, {sample}",
                "Rank of fixed cost (1 = cheapest)", r"Rank of $\rho_t$ (1 = lowest)")
    else:
        _finish(fig, f"Matched in $y^\\star$ by Cost Rank Relative to $|y_{{\\mathrm{{eff}}}}|$, {sample}",
                r"Rank of fixed cost $-$ $|y_{\mathrm{eff}}|$", r"$\rho_t$ (tons)")
    return fig


def _relabel_rows(axes: dict, runs: list[Run], labels: dict):
    """Row (group) label on the first subplot of each row."""
    seen = set()
    for r in runs:
        g = labels[r.name][1]
        if g not in seen:
            seen.add(g)
            axes[r.name].set_ylabel(g, fontsize=8)
