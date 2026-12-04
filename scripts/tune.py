#!/usr/bin/env python3
"""
Tuning experiments: one controlled comparison per alternative, each
against the baseline, with the extra preprocessing cost included.

  E1 preprocessing   -l getline|fast  x  -c qsort|radix      (1 thread,
                     R launches each; load / clean / order / csr times)
  E2 counting        -o id|degree  x  -k merge|hybrid  x  threads 1,8,16
                     x  static | dynamic,64   (-w 1 -r R per launch)
  E3 chunk size      dynamic,c for c in 1..4096 and guided, 16 threads,
                     -o id and -o degree
  E4 end to end      sequential baseline vs the tuned configuration,
                     preprocessing + counting

Writes results/tuning_raw.csv (one row per sample), tuning_summary.csv and
the fig_tuning_*.png figures. --plot-only redraws from the existing CSV.

Usage: python scripts/tune.py [--runs 10] [--graphs ...] [--plot-only]
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
from bench import run  # noqa: E402
from dataset_stats import DATASETS  # noqa: E402
from plots import SERIES, INK2, GRID, GRAPH_ORDER  # noqa: E402  (also sets rcParams)

PAR = str(ROOT / "triangles_par")
SEQ = str(ROOT / "triangles")
STAGES = ["load", "clean", "order", "csr"]
CHUNKS = [1, 4, 16, 64, 256, 1024, 4096]


def env_for(threads, schedule):
    return dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close",
                OMP_NUM_THREADS=str(threads), OMP_SCHEDULE=schedule)


def stage_times(out):
    return {f"{s}_s": float(out[f"{s} time"].split()[0]) for s in STAGES}


def experiments(graphs, R):
    rows = []
    files = {label: str(ROOT / "data" / f) for f, label in DATASETS.items()}

    def add(exp, g, cfg, out, samples):
        base = {"experiment": exp, "graph": g, **cfg,
                "threads": int(out["threads"]), "schedule": out["schedule"],
                "triangles": int(out["triangles"]),
                "preprocessing_s": float(out["preprocessing time"].split()[0]),
                **stage_times(out)}
        for i, s in enumerate(samples):
            rows.append({**base, "run": i, "counting_s": s})

    for g in graphs:
        path = files[g]
        # E1: preprocessing variants, one sample per launch
        for load in ["getline", "fast"]:
            for clean in ["qsort", "radix"]:
                cfg = {"load": load, "clean": clean, "order": "id", "kernel": "merge"}
                run([PAR, "-l", load, "-c", clean, path], env_for(1, "static"))  # warm-up
                for i in range(R):
                    out = run([PAR, "-l", load, "-c", clean, path], env_for(1, "static"))
                    add("E1_preprocessing", g, cfg, out, [float(out["counting time"].split()[0])])
        print(f"{g:13s} E1 done", flush=True)

        # E2: orientation x kernel x threads x schedule
        for order in ["id", "degree"]:
            for kernel in ["merge", "hybrid"]:
                for sched in ["static", "dynamic,64"]:
                    for t in [1, 8, 16]:
                        cfg = {"load": "fast", "clean": "radix", "order": order, "kernel": kernel}
                        out = run([PAR, "-l", "fast", "-c", "radix", "-o", order, "-k", kernel,
                                   "-w", "1", "-r", str(R), path], env_for(t, sched))
                        add("E2_counting", g, cfg, out, [float(x) for x in out["counting runs"].split()])
        print(f"{g:13s} E2 done", flush=True)

        # E3: chunk size sweep at 16 threads
        for order in ["id", "degree"]:
            for sched in [f"dynamic,{c}" for c in CHUNKS] + ["guided,1", "guided,64", "static", "static,1"]:
                cfg = {"load": "fast", "clean": "radix", "order": order, "kernel": "merge"}
                out = run([PAR, "-l", "fast", "-c", "radix", "-o", order,
                           "-w", "1", "-r", str(R), path], env_for(16, sched))
                add("E3_chunks", g, cfg, out, [float(x) for x in out["counting runs"].split()])
        print(f"{g:13s} E3 done", flush=True)

        # E4: end to end, sequential baseline vs tuned (R launches each)
        for i in range(R):
            out = run([SEQ, path], env_for(1, "static"))
            rows.append({"experiment": "E4_end_to_end", "graph": g, "load": "getline", "clean": "qsort",
                         "order": "id", "kernel": "merge", "threads": 1, "schedule": "seq",
                         "triangles": int(out["triangles"]), "run": i,
                         "preprocessing_s": float(out["preprocessing time"].split()[0]),
                         "counting_s": float(out["counting time"].split()[0])})
            for order in ["id", "degree"]:
                cfg = {"load": "fast", "clean": "radix", "order": order, "kernel": "merge"}
                out = run([PAR, "-l", "fast", "-c", "radix", "-o", order, "-w", "1", "-r", "1", path],
                          env_for(16, "dynamic,64"))
                base = {"experiment": "E4_end_to_end", "graph": g, **cfg, "threads": 16,
                        "schedule": out["schedule"], "triangles": int(out["triangles"]), "run": i,
                        "preprocessing_s": float(out["preprocessing time"].split()[0]),
                        "counting_s": float(out["counting time"].split()[0]), **stage_times(out)}
                rows.append(base)
        print(f"{g:13s} E4 done", flush=True)
    return pd.DataFrame(rows)


def summarize(raw):
    keys = ["experiment", "graph", "load", "clean", "order", "kernel", "threads", "schedule"]
    agg = {"counting_s": ["median", lambda x: np.percentile(x, 90)],
           "preprocessing_s": "median"}
    for s in STAGES:
        if f"{s}_s" in raw:
            agg[f"{s}_s"] = "median"
    s = raw.groupby(keys, dropna=False).agg(agg)
    s.columns = ["counting_median", "counting_p90", "preprocessing_median"] + \
                [f"{c}_median" for c in STAGES if f"{c}_s" in raw]
    s = s.reset_index()
    s["total_median"] = s["preprocessing_median"] + s["counting_median"]
    return s


def graphs_in(df):
    return [g for g in GRAPH_ORDER if g in set(df["graph"])]


def fig_preprocessing(s, out):
    d = s[s.experiment == "E1_preprocessing"]
    gs = graphs_in(d)
    variants = [("getline", "qsort"), ("getline", "radix"), ("fast", "qsort"), ("fast", "radix")]
    fig, axes = plt.subplots(1, len(gs), figsize=(2.5 * len(gs), 2.9), sharey=False)
    for ax, g in zip(np.atleast_1d(axes), gs):
        x = np.arange(len(variants))
        bottom = np.zeros(len(variants))
        for i, st in enumerate(["load", "clean", "csr"]):
            vals = np.array([d[(d.graph == g) & (d.load == lo) & (d.clean == cl)][f"{st}_median"].iloc[0] * 1000
                             for lo, cl in variants])
            ax.bar(x, vals, 0.7, bottom=bottom, color=SERIES[i], label=st, edgecolor="white", linewidth=1)
            bottom += vals
        base = bottom[0]
        for xi, b in zip(x, bottom):
            ax.text(xi, b, f"{base / b:.1f}×" if xi else "", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [f"{lo}\n{cl}" for lo, cl in variants], fontsize=6.5)
        ax.set_title(g)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("preprocessing time (ms, median)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Preprocessing variants: load × clean (label = speedup vs getline+qsort)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_counting(s, out):
    d = s[s.experiment == "E2_counting"]
    gs = graphs_in(d)
    combos = [("id", "merge"), ("id", "hybrid"), ("degree", "merge"), ("degree", "hybrid")]
    fig, axes = plt.subplots(2, len(gs), figsize=(2.5 * len(gs), 4.6), sharex=True)
    for row, sched in enumerate(["static,0", "dynamic,64"]):
        for ax, g in zip(axes[row], gs):
            base1 = d[(d.graph == g) & (d.order == "id") & (d.kernel == "merge") & (d.threads == 1)
                      & (d.schedule == sched)]["counting_median"].iloc[0]
            for i, (o, k) in enumerate(combos):
                e = d[(d.graph == g) & (d.order == o) & (d.kernel == k) & (d.schedule == sched)].sort_values("threads")
                ax.plot(e["threads"], base1 / e["counting_median"], marker="o", color=SERIES[i],
                        label=f"{o} + {k}", lw=1.8)
            ax.set_xticks([1, 8, 16])
            if row == 0:
                ax.set_title(g)
            if row == 1:
                ax.set_xlabel("threads")
        axes[row][0].set_ylabel(f"{'static' if sched == 'static,0' else sched}\nspeedup vs id+merge, 1 thr")
    axes[0][0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Counting: orientation × intersection kernel (median of 10 runs)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_chunks(s, out):
    d = s[(s.experiment == "E3_chunks") & s.schedule.str.startswith("dynamic")].copy()
    d["chunk"] = d["schedule"].str.split(",").str[1].astype(int)
    gs = graphs_in(d)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
    for ax, order in zip(axes, ["id", "degree"]):
        for i, g in enumerate(gs):
            e = d[(d.graph == g) & (d.order == order)].sort_values("chunk")
            best = e["counting_median"].min()
            ax.plot(e["chunk"], e["counting_median"] / best, marker="o", color=SERIES[i], label=g, lw=1.6)
        ax.set_xscale("log", base=4)
        ax.set_xticks(CHUNKS, [str(c) for c in CHUNKS])
        ax.set_xlabel("dynamic chunk size (vertices)")
        ax.set_title(f"orientation: {order}", loc="left")
        ax.axhline(1, color=INK2, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 30], ["1", "2", "5", "10", "30"])
    axes[0].set_ylabel("counting time / best chunk\n(16 threads, log scale)")
    axes[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_end_to_end(s, out):
    d = s[s.experiment == "E4_end_to_end"]
    gs = graphs_in(d)
    cfgs = [("seq", "id", "sequential baseline"), ("dynamic,64", "id", "tuned, id order, 16 thr"),
            ("dynamic,64", "degree", "tuned, degree order, 16 thr")]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    y = np.arange(len(gs))
    h = 0.27
    for i, (sch, order, lab) in enumerate(cfgs):
        pre, cnt = [], []
        for g in gs:
            e = d[(d.graph == g) & (d.schedule == sch) & (d.order == order)].iloc[0]
            pre.append(e["preprocessing_median"] * 1000)
            cnt.append(e["counting_median"] * 1000)
        pre, cnt = np.array(pre), np.array(cnt)
        yy = y + (i - 1) * h
        ax.barh(yy, pre, h * 0.92, color=SERIES[i], label=lab)
        ax.barh(yy, cnt, h * 0.92, left=pre, color=SERIES[i], alpha=0.45, hatch="////", edgecolor="white")
        if i:
            base = np.array([d[(d.graph == g) & (d.schedule == "seq")].iloc[0]["total_median"] * 1000 for g in gs])
            for yi, tot, b in zip(yy, pre + cnt, base):
                ax.text(tot + 3, yi, f"{b / tot:.1f}×", va="center", fontsize=7)
    ax.set_yticks(y, gs)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("end-to-end time (ms, median): solid = preprocessing, hatched = counting")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("End to end: baseline vs tuned (label = speedup over sequential baseline)", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--graphs", default=",".join(DATASETS.values()))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--plot-only", action="store_true")
    opts = ap.parse_args()
    raw_path = RES / "tuning_raw.csv"
    if not opts.plot_only:
        raw = experiments([g.strip() for g in opts.graphs.split(",")], opts.runs)
        # every configuration must agree on the count of its graph
        bad = raw.groupby("graph")["triangles"].nunique()
        if (bad > 1).any():
            raise SystemExit(f"inconsistent triangle counts: {bad[bad > 1]}")
        raw.to_csv(raw_path, index=False)
    raw = pd.read_csv(raw_path)
    s = summarize(raw)
    s.to_csv(RES / "tuning_summary.csv", index=False, float_format="%.6g")
    fig_preprocessing(s, RES / "fig_tuning_preprocessing.png")
    fig_counting(s, RES / "fig_tuning_counting.png")
    fig_chunks(s, RES / "fig_tuning_chunks.png")
    fig_end_to_end(s, RES / "fig_tuning_end_to_end.png")
    print(f"{len(raw)} samples, {len(s)} configurations -> {RES}")


if __name__ == "__main__":
    main()
