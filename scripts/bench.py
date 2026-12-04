#!/usr/bin/env python3
"""
Benchmark driver: strong scaling of the counting phase.

For every graph it runs
  * the sequential baseline ./triangles  (1 warm-up launch + R launches,
    one counting sample per launch), and
  * ./triangles_par for every thread count x schedule, with
    -w 1 -r R (one launch: 1 warm-up + R timed counts on the same CSR).

Every single timing sample is written as one row of a CSV ("raw"), so the
summaries and plots can always be regenerated from it. A JSON file next
to it records the machine, compiler, flags, OpenMP settings and the git
revision.

Affinity: OMP_PLACES=cores, OMP_PROC_BIND=close by default. Threads fill
the physical cores first, one per core up to the core count, then the
SMT siblings.

Usage:
  python scripts/bench.py                       # full grid -> results/raw_timings.csv
  python scripts/bench.py --graphs ca-HepTh --threads 1,4 --runs 5
  python scripts/bench.py --variant degree --par-args "-o degree" ...   (phase 4)
"""
import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from dataset_stats import DATASETS  # noqa: E402

DEFAULT_THREADS = "1,2,4,6,8,12,16"
DEFAULT_SCHEDULES = "static,dynamic,64,guided"


def parse_output(text):
    vals = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = v.strip()
    return vals


def run(cmd, env):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {p.stderr}")
    return parse_output(p.stdout)


def split_schedules(s):
    """'static,dynamic,64,guided' -> ['static', 'dynamic,64', 'guided']
    (a number after a comma is the chunk of the previous kind)."""
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok.isdigit() and out:
            out[-1] += "," + tok
        elif tok:
            out.append(tok)
    return out


def machine_info(opts):
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, shell=True).stdout.strip()
        except OSError:
            return ""
    return {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_revision": sh(f"git -C {ROOT} rev-parse --short HEAD"),
        "git_dirty": bool(sh(f"git -C {ROOT} status --porcelain src Makefile")),
        "cpu": sh("lscpu | sed -n 's/^Model name: *//p'"),
        "cores_threads": sh("lscpu | grep -E '^(Core|Thread)' | tr -s ' '"),
        "kernel": platform.release(),
        "compiler": sh("gcc --version | head -1"),
        "cflags": "-std=c11 -O2 -Wall -Wextra (-fopenmp for triangles_par)",
        "omp_places": opts.places, "omp_proc_bind": opts.bind,
        "warmups": 1, "runs": opts.runs, "par_args": opts.par_args,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--graphs", default=",".join(DATASETS.values()))
    ap.add_argument("--threads", default=DEFAULT_THREADS)
    ap.add_argument("--schedules", default=DEFAULT_SCHEDULES)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--places", default="cores")
    ap.add_argument("--bind", default="close")
    ap.add_argument("--par-args", default="", help="extra args for triangles_par")
    ap.add_argument("--variant", default="baseline", help="label stored in every row")
    ap.add_argument("--no-seq", action="store_true", help="skip the sequential baseline")
    ap.add_argument("--out", default=str(ROOT / "results" / "raw_timings.csv"))
    opts = ap.parse_args()

    files = {label: ROOT / "data" / f for f, label in DATASETS.items()}
    graphs = [g.strip() for g in opts.graphs.split(",")]
    threads = [int(t) for t in opts.threads.split(",")]
    schedules = split_schedules(opts.schedules)
    base_env = dict(os.environ, OMP_PLACES=opts.places, OMP_PROC_BIND=opts.bind)

    rows = []
    for g in graphs:
        path = str(files[g])
        expected = None

        def record(binary, nthreads, sched, out, samples, first_run=0):
            nonlocal expected
            tri = int(out["triangles"])
            if expected is None:
                expected = tri
            elif tri != expected:
                raise RuntimeError(f"{g}: {binary} t={nthreads} {sched} counted {tri}, expected {expected}")
            for i, s in enumerate(samples):
                rows.append({"graph": g, "variant": opts.variant, "binary": binary,
                             "threads": nthreads, "schedule": sched, "run": first_run + i,
                             "counting_s": s,
                             "preprocessing_s": float(out["preprocessing time"].split()[0]),
                             "triangles": tri})

        if not opts.no_seq:
            run([str(ROOT / "triangles"), path], base_env)       # warm-up launch
            for i in range(opts.runs):
                out = run([str(ROOT / "triangles"), path], base_env)
                record("seq", 1, "-", out, [float(out["counting time"].split()[0])], i)
            print(f"{g:13s} seq            median "
                  f"{np.median([r['counting_s'] for r in rows if r['graph'] == g and r['binary'] == 'seq']):.6f} s",
                  flush=True)

        for sched in schedules:
            for t in threads:
                env = dict(base_env, OMP_NUM_THREADS=str(t), OMP_SCHEDULE=sched)
                cmd = [str(ROOT / "triangles_par"), *opts.par_args.split(),
                       "-w", "1", "-r", str(opts.runs), path]
                out = run(cmd, env)
                samples = [float(x) for x in out["counting runs"].split()]
                record("par", int(out["threads"]), out["schedule"], out, samples)
                print(f"{g:13s} {out['schedule']:12s} t={t:2d}  median {np.median(samples):.6f} s",
                      flush=True)

    out_path = Path(opts.out)
    out_path.parent.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    out_path.with_suffix(".json").write_text(json.dumps(machine_info(opts), indent=2) + "\n")
    print(f"{len(df)} samples -> {out_path}")


if __name__ == "__main__":
    main()
