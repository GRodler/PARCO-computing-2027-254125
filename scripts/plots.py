#!/usr/bin/env python3
"""
Summaries and figures from the raw benchmark samples.

Reads  results/raw_timings.csv  (scripts/bench.py)
       results/datasets.csv, results/degree_ccdf.csv  (scripts/dataset_stats.py)
Writes results/summary.csv   median, p90, speedup and efficiency per config
       results/fig_*.png     figures used in the report and in nav_tools

Speedup is always relative to the *sequential* binary's median counting time
on the same graph (not to the parallel binary on 1 thread), so OpenMP
overhead counts against the parallel version.

Usage: python scripts/plots.py [--raw results/raw_timings.csv] [--prefix fig]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# validated categorical order (blue, orange, aqua, yellow, magenta)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GRAPH_ORDER = ["ca-HepTh", "ego-Facebook", "ca-CondMat", "ca-AstroPh", "com-DBLP"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5,
})


def label(schedule):
    """'static,0' -> 'static' (one block per thread); others unchanged."""
    return "static" if schedule == "static,0" else schedule


def p90(x):
    return np.percentile(x, 90)


def summarize(raw):
    """One row per (graph, variant, binary, threads, schedule)."""
    keys = ["graph", "variant", "binary", "threads", "schedule"]
    s = (raw.groupby(keys)["counting_s"]
            .agg(median="median", p90=p90, mean="mean", std="std", runs="count")
            .reset_index())
    pre = raw.groupby(keys)["preprocessing_s"].median().reset_index(name="preprocessing_s")
    s = s.merge(pre, on=keys)
    seq = (raw[raw.binary == "seq"].groupby("graph")["counting_s"].median()
              .rename("seq_median"))
    s = s.merge(seq, left_on="graph", right_index=True, how="left")
    s["speedup"] = s["seq_median"] / s["median"]
    s["efficiency"] = s["speedup"] / s["threads"]
    seq_pre = raw[raw.binary == "seq"].groupby("graph")["preprocessing_s"].median()
    s["end_to_end_speedup"] = ((s["graph"].map(seq_pre) + s["seq_median"])
                               / (s["preprocessing_s"] + s["median"]))
    return s


def graphs_in(df):
    return [g for g in GRAPH_ORDER if g in set(df["graph"])]


def fig_speedup(s, out, cores=8):
    """Small multiples: one panel per graph, one line per schedule."""
    par = s[s.binary == "par"]
    gs, scheds = graphs_in(par), sorted(par["schedule"].unique())
    fig, axes = plt.subplots(1, len(gs), figsize=(2.6 * len(gs), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    tmax = par["threads"].max()
    for ax, g in zip(axes, gs):
        ax.plot([1, tmax], [1, tmax], ls="--", lw=1, color=INK2, label="ideal")
        ax.axvline(cores, color=GRID, lw=1.5, zorder=0)
        for i, sc in enumerate(scheds):
            d = par[(par.graph == g) & (par.schedule == sc)].sort_values("threads")
            ax.plot(d["threads"], d["speedup"], marker="o", color=SERIES[i], label=label(sc))
        ax.set_title(g)
        ax.set_xlabel("threads")
        ax.set_xticks([1, 4, 8, 12, 16])
    axes[0].set_ylabel("counting speedup vs sequential (×)")
    axes[-1].text(cores + 0.3, axes[-1].get_ylim()[1] * 0.92, "8 physical\ncores",
                  fontsize=7, color=INK2, va="top")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Strong scaling of the counting phase, by OpenMP schedule (median of 10 runs)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_efficiency(s, out):
    """Best schedule per graph and thread count -> parallel efficiency."""
    par = s[s.binary == "par"]
    best = par.loc[par.groupby(["graph", "threads"])["median"].idxmin()]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for i, g in enumerate(graphs_in(best)):
        d = best[best.graph == g].sort_values("threads")
        ax.plot(d["threads"], d["efficiency"], marker="o", color=SERIES[i], label=g)
    ax.axhline(1, ls="--", lw=1, color=INK2)
    ax.set_xlabel("threads")
    ax.set_ylabel("parallel efficiency (speedup / threads)")
    ax.set_xticks(sorted(best["threads"].unique()))
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Parallel efficiency, best schedule per point", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_schedules(s, raw, out, threads=16):
    """Grouped bars: speedup at `threads` threads per schedule; whisker = p90."""
    par = s[(s.binary == "par") & (s.threads == threads)]
    gs, scheds = graphs_in(par), sorted(par["schedule"].unique())
    x = np.arange(len(gs))
    w = 0.8 / len(scheds)
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for i, sc in enumerate(scheds):
        d = par[par.schedule == sc].set_index("graph").reindex(gs)
        lo = d["seq_median"] / d["p90"]          # speedup at the p90 time
        ax.bar(x + (i - (len(scheds) - 1) / 2) * w, d["speedup"], w * 0.92,
               color=SERIES[i], label=label(sc),
               yerr=[d["speedup"] - lo, np.zeros(len(gs))], error_kw={"lw": 1, "ecolor": INK2})
    ax.set_xticks(x, gs)
    ax.set_ylabel(f"counting speedup at {threads} threads (×)")
    ax.legend(fontsize=7, ncols=len(scheds), loc="upper left")
    ax.set_title(f"Schedule comparison at {threads} threads (bar = median, whisker down to p90)", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_breakdown(s, out):
    """Where the sequential time goes, and what that means for end-to-end speedup."""
    seq = s[s.binary == "seq"].set_index("graph")
    par = s[s.binary == "par"]
    best = par.loc[par.groupby("graph")["median"].idxmin()].set_index("graph")
    gs = graphs_in(seq.reset_index())
    pre = seq.loc[gs, "preprocessing_s"]
    cnt = seq.loc[gs, "median"]
    share = cnt / (pre + cnt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.9))
    y = np.arange(len(gs))
    a1.barh(y, 1 - share, color=SERIES[0], label="preprocessing (load+clean+CSR)")
    a1.barh(y, share, left=1 - share, color=SERIES[1], label="counting")
    a1.set_yticks(y, gs)
    a1.invert_yaxis()
    a1.set_xlim(0, 1)
    a1.set_xlabel("share of sequential run time")
    a1.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    a1.grid(axis="y", visible=False)
    a2.barh(y - 0.2, best.loc[gs, "speedup"], 0.38, color=SERIES[1], label="counting only")
    a2.barh(y + 0.2, best.loc[gs, "end_to_end_speedup"], 0.38, color=SERIES[0], label="end-to-end")
    for yi, g in zip(y, gs):
        a2.text(best.loc[g, "speedup"] + 0.1, yi - 0.2, f"{best.loc[g, 'speedup']:.1f}×", va="center", fontsize=7)
        a2.text(best.loc[g, "end_to_end_speedup"] + 0.1, yi + 0.2, f"{best.loc[g, 'end_to_end_speedup']:.2f}×", va="center", fontsize=7)
    a2.set_yticks(y, [""] * len(gs))
    a2.invert_yaxis()
    a2.set_xlabel("best speedup (×)")
    a2.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_work_profile(s, out, threads=16):
    """Cumulative work vs vertex ID, plus predicted vs measured static speedup."""
    prof = pd.read_csv(RES / "work_profile.csv")
    ds = pd.read_csv(RES / "datasets.csv").set_index("graph")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.0))
    a1.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2, label="uniform work")
    for i, g in enumerate(graphs_in(prof)):
        d = prof[prof.graph == g]
        a1.plot(d["vertex_fraction"], d["work_fraction"], color=SERIES[i], label=g, lw=1.6)
    a1.set_xlabel("fraction of vertices (in ID order)")
    a1.set_ylabel("fraction of counting work")
    a1.set_title("Where the work is (forward CSR, u < v)", loc="left")
    a1.legend(fontsize=6.5, loc="lower right")
    par = s[(s.binary == "par") & (s.threads == threads) & (s.schedule.str.startswith("static"))]
    par = par.set_index("graph")
    gs = [g for g in graphs_in(prof) if g in par.index]
    y = np.arange(len(gs))
    a2.barh(y - 0.2, ds.loc[gs, f"static_pred_speedup_{threads}"], 0.38, color=SERIES[0], label="predicted T/(max/mean)")
    a2.barh(y + 0.2, par.loc[gs, "speedup"], 0.38, color=SERIES[1], label="measured (static)")
    a2.set_yticks(y, gs)
    a2.invert_yaxis()
    a2.grid(axis="y", visible=False)
    a2.set_xlabel(f"static speedup at {threads} threads (×)")
    a2.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_degree(out):
    ccdf = pd.read_csv(RES / "degree_ccdf.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, g in enumerate(graphs_in(ccdf)):
        d = ccdf[ccdf.graph == g]
        ax.loglog(d["degree"], d["ccdf"], color=SERIES[i], label=g, lw=1.6)
    ax.set_xlabel("degree d")
    ax.set_ylabel("P(degree ≥ d)")
    ax.set_title("Degree distribution (complementary CDF, log-log)", loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", default=str(RES / "raw_timings.csv"))
    ap.add_argument("--prefix", default="fig")
    opts = ap.parse_args()

    raw = pd.read_csv(opts.raw)
    s = summarize(raw)
    s.to_csv(RES / "summary.csv", index=False, float_format="%.6g")

    fig_speedup(s, RES / f"{opts.prefix}_speedup.png")
    fig_efficiency(s, RES / f"{opts.prefix}_efficiency.png")
    fig_schedules(s, raw, RES / f"{opts.prefix}_schedules.png", threads=raw["threads"].max())
    fig_breakdown(s, RES / f"{opts.prefix}_breakdown.png")
    if (RES / "degree_ccdf.csv").exists():
        fig_degree(RES / f"{opts.prefix}_degree_ccdf.png")
    if (RES / "work_profile.csv").exists() and opts.prefix == "fig":
        fig_work_profile(s, RES / f"{opts.prefix}_work_profile.png", threads=raw["threads"].max())

    par = s[s.binary == "par"]
    best = par.loc[par.groupby("graph")["median"].idxmin()]
    cols = ["graph", "threads", "schedule", "median", "p90", "speedup", "efficiency",
            "end_to_end_speedup"]
    with pd.option_context("display.width", 140, "display.precision", 4):
        print("best configuration per graph:")
        print(best[cols].to_string(index=False))


if __name__ == "__main__":
    main()
