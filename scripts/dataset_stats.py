#!/usr/bin/env python3
"""
Dataset statistics for the report: |V|, |E|, degree distribution and the
exact triangle count, for every SNAP edge list in data/.

For each graph:
  * the edge list is loaded with numpy and cleaned the same way the C
    program does (self-loops dropped, both directions merged, duplicates
    removed);
  * degree statistics: min / mean / median / p99 / max, standard
    deviation, coefficient of variation and max forward degree d+(u)
    (the length of the longest list count_triangles intersects);
  * the triangle count from ./triangles, checked against networkx
    (sum(nx.triangles(G).values()) // 3) unless --no-networkx is given;
  * the degree distribution, saved for the CCDF plot;
  * the work profile: per-vertex cost of the merge kernel,
    w(u) = sum over v in N+(u) of d+(u) + d+(v), and how it falls on
    T equal blocks of vertex IDs (what schedule(static) hands out).
    max/mean block work predicts static's speedup: T / (max/mean).

Outputs: results/datasets.csv, results/degree_ccdf.csv,
         results/work_profile.csv
Usage:   python scripts/dataset_stats.py [--data data] [--no-networkx]
"""
import argparse
import subprocess
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# SNAP datasets used in the report (file name -> short label)
DATASETS = {
    "CA-HepTh.txt": "ca-HepTh",
    "facebook_combined.txt": "ego-Facebook",
    "CA-CondMat.txt": "ca-CondMat",
    "CA-AstroPh.txt": "ca-AstroPh",
    "com-dblp.ungraph.txt": "com-DBLP",
}


def load_simple_edges(path):
    """Edges of the simple undirected graph as an (m, 2) array, u < v."""
    e = np.loadtxt(path, comments=("#", "%"), dtype=np.int64, ndmin=2)[:, :2]
    e = e[e[:, 0] != e[:, 1]]                 # self-loops
    e = np.sort(e, axis=1)                    # orient u < v
    return np.unique(e, axis=0)               # duplicates


def run_c_counter(path):
    out = subprocess.run([str(ROOT / "triangles"), str(path)], check=True,
                         capture_output=True, text=True).stdout
    vals = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
    return int(vals["triangles"]), float(vals["preprocessing time"].split()[0])


def stats_for(path, label, use_nx):
    e = load_simple_edges(path)
    ids, inv = np.unique(e, return_inverse=True)   # compact IDs like remap_ids
    inv = inv.reshape(e.shape)
    n, m = len(ids), len(e)
    deg = np.bincount(inv.ravel(), minlength=n)
    fwd = np.bincount(inv[:, 0], minlength=n)      # out-degree in the u < v CSR

    tri_c, pre_t = run_c_counter(path)
    row = {
        "graph": label, "file": path.name, "nodes": n, "edges": m,
        "deg_min": int(deg.min()), "deg_mean": deg.mean(),
        "deg_median": float(np.median(deg)), "deg_p99": float(np.percentile(deg, 99)),
        "deg_max": int(deg.max()), "deg_std": deg.std(),
        "deg_cv": deg.std() / deg.mean(), "fwd_deg_max": int(fwd.max()),
        # work of the merge kernel: sum over forward edges of d+(u) + d+(v)
        "merge_work": int((fwd[inv[:, 0]] + fwd[inv[:, 1]]).sum()),
        "triangles": tri_c, "c_preprocessing_s": pre_t,
    }
    w = np.bincount(inv[:, 0], weights=fwd[inv[:, 0]] + fwd[inv[:, 1]], minlength=n)
    for t in (2, 4, 8, 16):
        blocks = np.array([b.sum() for b in np.array_split(w, t)])
        row[f"static_pred_speedup_{t}"] = t / (blocks.max() / blocks.mean())
    cum = np.concatenate(([0.0], np.cumsum(w) / w.sum()))
    at = np.linspace(0, n, 201).round().astype(int)
    profile = pd.DataFrame({"graph": label, "vertex_fraction": at / n, "work_fraction": cum[at]})
    if use_nx:
        g = nx.Graph()
        g.add_edges_from(inv.tolist())
        t0 = time.perf_counter()
        row["triangles_networkx"] = sum(nx.triangles(g).values()) // 3
        row["networkx_s"] = time.perf_counter() - t0
        row["avg_clustering"] = nx.average_clustering(g)
        row["match"] = row["triangles_networkx"] == tri_c
    values, counts = np.unique(deg, return_counts=True)
    ccdf = pd.DataFrame({"graph": label, "degree": values,
                         "ccdf": 1.0 - np.concatenate(([0], np.cumsum(counts)[:-1])) / n})
    return row, ccdf, profile


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--no-networkx", action="store_true")
    opts = ap.parse_args()
    out = Path(opts.out)
    out.mkdir(exist_ok=True)

    rows, ccdfs, profiles = [], [], []
    for fname, label in DATASETS.items():
        path = Path(opts.data) / fname
        if not path.exists():
            print(f"skip {label}: {path} not found")
            continue
        print(f"{label} ...", flush=True)
        row, ccdf, profile = stats_for(path, label, not opts.no_networkx)
        rows.append(row)
        ccdfs.append(ccdf)
        profiles.append(profile)

    df = pd.DataFrame(rows)
    df.to_csv(out / "datasets.csv", index=False)
    pd.concat(ccdfs).to_csv(out / "degree_ccdf.csv", index=False)
    pd.concat(profiles).to_csv(out / "work_profile.csv", index=False)
    cols = ["graph", "nodes", "edges", "deg_mean", "deg_max", "deg_cv",
            "fwd_deg_max", "static_pred_speedup_16", "triangles"] + (["match"] if "match" in df else [])
    with pd.option_context("display.width", 140, "display.precision", 2):
        print(df[cols].to_string(index=False))
    if "match" in df and not df["match"].all():
        raise SystemExit("triangle counts differ from networkx")


if __name__ == "__main__":
    main()
