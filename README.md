Year of study 2026/2027 Parco project

# Exact triangle counting on undirected graphs

Deliverable 1: a C11 program that counts the exact number of triangles in
an undirected graph read from a SNAP-style edge list. `src/seq_triangles.c`
is the sequential baseline; `src/par_triangles.c` keeps the same file
structure and parallelizes the counting phase with OpenMP, plus the tuning
alternatives selectable from the command line.

## Build, run, test

```sh
make                 # optimized builds       -> ./triangles ./triangles_par
make debug           # ASan + UBSan builds    -> ./triangles_debug ./triangles_par_debug
make test            # run tests/ on the sequential builds
make pytest          # python suite (networkx oracle) on the sequential builds
make test-par        # both suites on the OpenMP builds, 1..16 threads x 3 schedules
make clean           # remove the binaries

./triangles <edge_list_file>
OMP_NUM_THREADS=16 OMP_SCHEDULE=dynamic,64 ./triangles_par -w 1 -r 10 <edge_list_file>
```

Example output:

```
nodes: 6
edges: 8
triangles: 3
preprocessing time: 0.000362 s
counting time: 0.000001 s
```

Requirements: a C11 compiler with OpenMP (tested with GCC 16.2, flags
`-std=c11 -O2 -Wall -Wextra [-fopenmp]`) and a POSIX system (uses `getline`,
`getopt` and `clock_gettime`). The Python scripts need the packages in
`scripts/requirements.txt` (pandas, numpy, matplotlib, networkx) in
`scripts/.venv`.

## The pipeline: load -> clean -> compress -> count

The program is organized as four stages, each with one job and a clear
input/output contract. The output of one stage is exactly the input the
next one assumes.

```
 edge list file
      |  load      read_edges     raw edges: any IDs, duplicates, self-loops
      v
 Edge array
      |  clean     clean_edges    u < v, IDs 0..n-1, sorted, no duplicates
      v
 Edge array (in place)
      |  compress  build_csr      forward adjacency lists, sorted
      v
 CSR
      |  count     count_triangles
      v
 number of triangles
```

Load + clean + compress are timed together as **preprocessing**; count is
timed separately as **counting** (monotonic clock, `CLOCK_MONOTONIC`).
Keeping them apart matters because they have different costs and will
benefit differently from parallelization.

### Data structures

```c
typedef struct { int u; int v; } Edge;

typedef struct {
    int   n;        // number of nodes
    long  m;        // number of undirected edges = length of col
    long *row_ptr;  // size n+1
    int  *col;      // size m
} CSR;
```

The CSR stores only **forward edges** (`u < v`): the neighbors of `u` are
`col[row_ptr[u] .. row_ptr[u+1]-1]`, written N+(u). Each undirected edge
is stored once, so `col` has exactly `m` entries. `row_ptr` is `long`
(64-bit on Linux) because its values go up to `m`, which can exceed
`INT_MAX` on large graphs; `col` holds node IDs (< n) so `int` is enough.

## Main functions

### Load: `Edge *read_edges(FILE *f, long *num_edges)`

Reads the file line by line with `getline`. Lines starting with `#` or
`%`, blank lines and lines that don't contain two integers are skipped.
The array starts with capacity 1024 and doubles with `realloc` when full
(amortized O(1) per edge). Returns `NULL` on allocation or read error.

### Clean: `int clean_edges(Edge *e, long num_edges, long *m_out, int *n_out)`

Works in place and returns 0, or -1 if an allocation fails. Four passes:

1. **Self-loops and orientation**: drop edges with `u == v`, swap the
   others so `u < v`.
2. **Remap IDs to 0..n-1** (`remap_ids`): copy all endpoints into a
   temporary array, sort it and remove duplicates; the new ID of a node is
   its index in that array, found with `bsearch`. Memory is O(m) however
   large or sparse the original IDs are (no array sized by the max ID).
   The mapping preserves order, so `u < v` still holds after remapping.
3. **Sort** by `(u, v)` with `qsort`, so duplicates become adjacent.
4. **Deduplicate** in one pass, keeping an edge only if it differs from
   the last one kept.

Cost: O(m log m), dominated by the two sorts.

Example (`tests/messy.txt`): IDs `10, 20, 40` become `0, 1, 2`, and the
repeated edges `10-20, 20-10, 20-40, 40-20, 10-40, 40-10` plus the
self-loop `20-20` reduce to `(0,1) (0,2) (1,2)`.

### Compress: `int build_csr(const Edge *e, long m, int n, CSR *g)` and `void free_csr(CSR *g)`

Builds the CSR from the output of `clean_edges` in three O(n + m) steps:

1. **Count out-degrees**: for each edge, `row_ptr[u+1]++`.
2. **Prefix sum**: `row_ptr[u+1] += row_ptr[u]`; now `row_ptr[u]` is the
   index in `col` where the neighbors of `u` start, and `row_ptr[n] = m`.
3. **Fill `col`**: since the edges are already sorted by `(u, v)`, edge
   `i` goes exactly to `col[i] = e[i].v`, and every N+(u) comes out sorted.

`free_csr` releases both arrays and resets the struct; it is safe on a
partially built CSR and safe to call twice.

### Count: `long long count_triangles(const CSR *g)` and `intersect`

For every forward edge `(u, v)`, the number of triangles closed by that
edge is |N+(u) ∩ N+(v)|. `intersect` computes it with a linear merge of
the two sorted lists. Because only forward edges are stored, each triangle
`a < b < c` is counted exactly once (from edge `(a, b)`, with `c` the
common neighbor), so no division by 3 or 6 is needed.

### `main`

Checks arguments, opens the file, runs the four stages, checking every
allocation and freeing what was allocated on each error path. The edge
array is freed as soon as the CSR is built, so counting runs with only the
CSR in memory. Prints `nodes`, `edges`, `triangles` and the two times.

## Tests

Each file in `tests/` is a small edge list whose first line states its
expected result (`# expected: N`; `read_edges` ignores it as a comment).
`tests/run_tests.sh [binary]` runs every file and reports PASS/FAIL; a
test passes only if the count matches and the program exits with 0.
`make test` runs the suite on both the optimized and the sanitizer build.

| File            | Graph                                                     | Expected |
|-----------------|-----------------------------------------------------------|----------|
| `triangle.txt`  | single triangle                                           | 1        |
| `square.txt`    | 4-cycle 0-1-2-3-0                                         | 0        |
| `k4.txt`        | complete graph on 4 vertices                              | 4        |
| `six_nodes.txt` | 0-1 0-2 1-2 1-3 2-3 3-4 3-5 4-5                           | 3        |
| `messy.txt`     | IDs 10/20/40, duplicates both ways, self-loop, comments, blank and malformed lines | 1 |
| `empty.txt`     | no edges                                                  | 0        |


### Python tests: `tests/test_triangles.py`

Compares the program with networkx (`sum(nx.triangles(G).values()) // 3`) on
19 graphs: the files above plus complete, cycle, wheel, star, grid, karate,
Petersen, Erdős–Rényi, Barabási–Albert and power-law clustered graphs. Random
graphs are written "messy" (IDs up to 10^7, both directions, duplicates,
self-loops, comments), so cleaning is tested too. Nodes, edges and triangles
must all match.

```sh
python tests/test_triangles.py ./triangles_par --threads 1,2,4,8,16 --args "-o degree"
```

## Parallel version: `src/par_triangles.c`

Same stages, same functions, same contracts as the sequential file. Only
`count_triangles` runs in parallel:

```c
#pragma omp parallel for schedule(runtime) reduction(+:total)
for (int u = 0; u < n; u++)
    for (long k = row_ptr[u]; k < row_ptr[u+1]; k++)
        total += intersect(N+(u), N+(col[k]));
```

PCAM design:

- **Partitioning**: one task is one vertex u (all intersections of its
  forward edges); its cost, the sum of d+(u) + d+(v), is very irregular.
- **Communication**: the CSR is read-only and shared; the only writes are the
  per-thread partial sums.
- **Agglomeration**: the schedule's chunk size groups consecutive vertices.
- **Mapping**: `schedule(runtime)`, so `OMP_SCHEDULE` picks static / dynamic /
  guided and the chunk without recompiling; `reduction(+:total)` avoids atomics.
  Affinity used in all measurements: `OMP_PLACES=cores OMP_PROC_BIND=close`.

Options (all printed back in the output, with the thread count and schedule):

| Option | Values | Meaning |
|--------|--------|---------|
| `-w N` | default 0 | untimed warm-up counts |
| `-r N` | default 1 | timed counts; all samples printed, median reported |
| `-l`   | `getline` (default), `fast` | loader: getline+sscanf, or one fread + hand parser |
| `-c`   | `qsort` (default), `radix` | cleaning: comparison sorts, or LSD radix sorts + dense ID table |
| `-o`   | `id` (default), `degree` | orientation: u < v by ID, or low -> high degree |
| `-k`   | `merge` (default), `hybrid` | intersection: merge, or galloping search when lengths differ > 16x |

Defaults reproduce the sequential baseline exactly; every combination must
return the same count (`make test-par`, and the Python suite with `--args`).

## Benchmarking: `scripts/`

```sh
make stats    # results/datasets.csv: |V|, |E|, degree stats, triangles (+ networkx check)
make bench    # results/raw_timings.csv: every timing sample, + raw_timings.json (machine, flags, git rev)
make plots    # results/summary.csv (median, p90, speedup, efficiency) + results/fig_*.png
make tune     # results/tuning_raw.csv, tuning_summary.csv, fig_tuning_*.png
```

Datasets (SNAP, put in `data/`): ca-HepTh, ego-Facebook (`facebook_combined.txt`),
ca-CondMat, ca-AstroPh, com-DBLP. Each configuration runs 1 warm-up + 10
timed counts; speedup is relative to the median of the *sequential* binary.
Threads: 1, 2, 4, 6, 8, 12, 16 on an 8-core / 16-thread Ryzen 9 5900HX.

### Main results (`results/summary.csv`, `results/fig_*.png`)

- All configurations return the SNAP triangle counts (checked against networkx too).
- `dynamic,64` gives 11-13x counting speedup at 16 threads on four graphs (7.8x on
  ego-Facebook); `static` and `guided` stop at 3-6x.
- Cause: with the u < v orientation the low IDs own most forward edges. Splitting
  the per-vertex work into T equal ID blocks predicts static's speedup
  (5.9x predicted / 5.8x measured on ca-HepTh, 2.9x / 2.7x on com-DBLP).
- Amdahl: counting is only 3-38% of the sequential run, so parallel counting
  alone gives 1.05-1.47x end to end.

## Tuning: `scripts/tune.py` (`results/tuning_*.csv`, `fig_tuning_*.png`)

Each alternative is a flag of `triangles_par`, measured against the
baseline with its extra preprocessing cost included (10 runs per config).

| Experiment | Change | Result |
|------------|--------|--------|
| E1 preprocessing | `-c radix` (radix sort + dense ID table) | 2.5-3.3x faster preprocessing (clean was 66-75% of it) |
| | `-l fast` (one fread + hand parser) | 1.2-1.35x alone; with radix 6.1-7.8x |
| E2 counting | `-o degree` (low -> high degree) | 1.7-2.4x less counting time on 1 thread; static at 16 threads 3x faster on com-DBLP |
| | `-k hybrid` (galloping when lengths differ > 16x) | 0-17% *slower*: lists are short, so the merge is already cheap (negative result) |
| E3 chunk size | `dynamic,c`, c = 1..4096, guided, static | best chunk 1-256 depending on graph; `dynamic,64` within 27% of the best (id order); 4096 up to 14x worse; `guided` is 2-5x off the best with id order but within 10% with degree order (no more front-loaded work for its big first chunk); cyclic `static,1` stays within 1.8x |
| E4 end to end | fast + radix, 16 threads, `dynamic,64` | **6.8-7.8x** over the sequential baseline with id order; degree order 4.9-6.9x: its order time (37.6 ms on com-DBLP) exceeds the counting saved by one count (2.1 ms), so it only pays off after ~18 counts on the same graph |

Recommended configuration for a single count:
`OMP_SCHEDULE=dynamic,64 ./triangles_par -l fast -c radix <file>`.

Limitations: timings under 1 ms (small graphs at 16 threads) are noisy on a
laptop with background load; the reports use medians and keep p90 to show
the spread. Results are from one machine (8 cores, 1 NUMA node).
