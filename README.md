Year of study 2026/2027 Parco project

# Exact triangle counting on undirected graphs

Deliverable 1: a sequential C11 program that counts the exact number of
triangles in an undirected graph read from a SNAP-style edge list. It will
later be parallelized with OpenMP; this version is the sequential baseline.

## Build, run, test

```sh
make                 # optimized build        -> ./triangles
make debug           # ASan + UBSan build     -> ./triangles_debug
make test            # run tests/ on both builds
make clean           # remove the binaries

./triangles <edge_list_file>
```

Example output:

```
nodes: 6
edges: 8
triangles: 3
preprocessing time: 0.000362 s
counting time: 0.000001 s
```

Requirements: a C11 compiler and a POSIX system (uses `getline` and
`clock_gettime`). No external libraries.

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

