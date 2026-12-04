/*
 * Parallel (OpenMP) implementation of the triangle counting algorithm.
 *
 * Same file structure and same pipeline as src/seq_triangles.c:
 *   load -> clean -> compress -> count
 * load, clean and compress are kept sequential (they are the baseline's
 * preprocessing); only the counting phase is parallelized.
 */
#define _POSIX_C_SOURCE 200809L   // needed for getline, must come first
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <time.h>                 // clock_gettime, CLOCK_MONOTONIC (POSIX)
#include <unistd.h>               // getopt
#include <omp.h>

/* The function here are aiming to achieve this specific operation framework
 * load->clean->compress->count
 */  
//defining types 
typedef struct {
    int u;
    int v;
}Edge; 

/* Compressed Sparse Row graph. Only "forward" edges (u < v) are stored,
 * so N+(u) = col[row_ptr[u] .. row_ptr[u+1]-1], sorted ascending.
 * row_ptr is long (64-bit on Linux) because m can exceed INT_MAX on big
 * graphs; col stays int because it holds node IDs, which are < n. */
typedef struct{
    int   n;        // number of nodes
    long  m;        // number of (undirected) edges = length of col
    long *row_ptr;  // size n+1
    int  *col;      // size m
}CSR;

//loading the file 
Edge*  read_edges(FILE* f,long* num_edges );

//Cleaning the Edges and building the CSR 
int clean_edges(Edge *e, long num_edges, long *m_out, int *n_out);
int build_csr(const Edge *e, long m, int n, CSR *g);
void free_csr(CSR *g);

//Counting triangles
long long intersect(const int *a, int na, const int *b, int nb);
long long count_triangles(const CSR *g);


//Timing
static double now_sec(void);
static int cmp_double(const void *pa, const void *pb);
static const char *schedule_name(void);

#define MAX_RUNS 1000

/* Pipeline: load -> clean -> compress (CSR) -> count.
 * Preprocessing time covers load + clean + CSR (each stage is also
 * printed on its own); counting time covers count_triangles only.
 *
 * usage: triangles_par [-w warmups] [-r runs] <edge_list_file>
 *   -w  untimed warm-up counts before measuring (default 0)
 *   -r  timed counts (default 1); "counting time" is their median and
 *       every sample is printed on the "counting runs" line
 * Threads and schedule come from OMP_NUM_THREADS and OMP_SCHEDULE. */
int main(int argc, char *argv[]){
    int warmups = 0, runs = 1, opt;
    while ((opt = getopt(argc, argv, "w:r:")) != -1) {
        switch (opt) {
        case 'w': warmups = atoi(optarg); break;
        case 'r': runs = atoi(optarg); break;
        default:  goto usage;
        }
    }
    if (optind != argc - 1 || warmups < 0 || runs < 1 || runs > MAX_RUNS) {
usage:
        fprintf(stderr, "usage: %s [-w warmups] [-r runs] <edge_list_file>\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    const char *path = argv[optind];

    double t0 = now_sec();

    /* load */
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        perror(path);
        return EXIT_FAILURE;
    }
    long num_edges;
    Edge *edges = read_edges(f, &num_edges);
    fclose(f);
    if (edges == NULL) {
        fprintf(stderr, "error: could not read edges from %s\n", path);
        return EXIT_FAILURE;
    }

    double t_load = now_sec();

    /* clean */
    long m;
    int n;
    if (clean_edges(edges, num_edges, &m, &n) != 0) {
        fprintf(stderr, "error: out of memory in clean_edges\n");
        free(edges);
        return EXIT_FAILURE;
    }

    double t_clean = now_sec();

    /* compress */
    CSR g;
    int rc = build_csr(edges, m, n, &g);
    free(edges);            /* not needed anymore, whatever the outcome */
    if (rc != 0) {
        fprintf(stderr, "error: out of memory in build_csr\n");
        return EXIT_FAILURE;
    }

    double t1 = now_sec();

    /* count: warm-up (caches, page faults, thread pool start-up) and
     * then the timed runs. Every run must give the same exact count. */
    long long triangles = -1;
    double samples[MAX_RUNS];
    for (int i = 0; i < warmups + runs; i++) {
        double s0 = now_sec();
        long long t = count_triangles(&g);
        double s1 = now_sec();
        if (triangles >= 0 && t != triangles) {
            fprintf(stderr, "error: run %d counted %lld, expected %lld\n",
                    i, t, triangles);
            free_csr(&g);
            return EXIT_FAILURE;
        }
        triangles = t;
        if (i >= warmups)
            samples[i - warmups] = s1 - s0;
    }

    printf("nodes: %d\n", g.n);
    printf("edges: %ld\n", g.m);
    printf("triangles: %lld\n", triangles);
    printf("threads: %d\n", omp_get_max_threads());
    printf("schedule: %s\n", schedule_name());
    printf("preprocessing time: %.6f s\n", t1 - t0);
    printf("load time: %.6f s\n", t_load - t0);
    printf("clean time: %.6f s\n", t_clean - t_load);
    printf("csr time: %.6f s\n", t1 - t_clean);
    printf("counting runs:");
    for (int i = 0; i < runs; i++)
        printf(" %.6f", samples[i]);
    printf("\n");
    qsort(samples, (size_t)runs, sizeof *samples, cmp_double);
    double median = runs % 2 ? samples[runs / 2]
                             : 0.5 * (samples[runs / 2 - 1] + samples[runs / 2]);
    printf("counting time: %.6f s\n", median);

    free_csr(&g);
    return EXIT_SUCCESS;
}

/* Wall-clock seconds from a monotonic clock: unaffected by changes to
 * the system time, so differences between two calls are reliable. */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *pa, const void *pb)
{
    double a = *(const double *)pa, b = *(const double *)pb;
    return (a > b) - (a < b);
}

/* The schedule set by OMP_SCHEDULE (or the default), e.g. "dynamic,64".
 * Printed so every measurement records its own configuration. */
static const char *schedule_name(void)
{
    static char buf[64];
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    const char *name;
    switch (kind & ~omp_sched_monotonic) {
    case omp_sched_static:  name = "static";  break;
    case omp_sched_dynamic: name = "dynamic"; break;
    case omp_sched_guided:  name = "guided";  break;
    case omp_sched_auto:    name = "auto";    break;
    default:                name = "other";   break;
    }
    snprintf(buf, sizeof buf, "%s,%d", name, chunk);
    return buf;
}

long long intersect(const int *a, int na, const int *b, int nb){
    /*
     * Counts the number of common neighbors (?)
     */
    int i = 0, j = 0;
    long long count = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]){
            i++;
        }else if (a[i] == b [j]){
            count++;
            i++;
            j++;
        }else {
            j++;
        }
    }
    return count;
}


/* Parallel count (PCAM):
 *  - Partitioning: one task = one vertex u, i.e. all intersections
 *    N+(u) ∩ N+(v) for v in N+(u). Its cost, sum over v of
 *    d+(u) + d+(v), varies a lot with the degree distribution.
 *  - Communication: the CSR is read-only and shared by all threads, so
 *    no locks are needed; the only write is the per-thread partial sum.
 *  - Agglomeration: consecutive vertices are grouped into chunks by the
 *    OpenMP schedule; the chunk size trades scheduling overhead
 *    against load balance.
 *  - Mapping: schedule(runtime), so the schedule and chunk size come from
 *    OMP_SCHEDULE (e.g. "static", "dynamic,64", "guided") without
 *    recompiling; reduction(+:total) gives each thread a private counter
 *    that is summed once at the end (no atomics in the hot loop). */
long long count_triangles(const CSR *g){
        const long *row_ptr = g->row_ptr;
        const int  *col     = g->col;
        const int   n       = g->n;
        long long total = 0;
        #pragma omp parallel for schedule(runtime) reduction(+:total)
        for(int u = 0 ; u < n ; u++){ // iterating over the vertices
            const int *nu = &col[row_ptr[u]];
            const int  du = (int)(row_ptr[u+1]-row_ptr[u]);
            for(long k = row_ptr[u]; k < row_ptr[u+1]; k++){ // iterating over edges
                int v = col[k];
                //counting the triangles closed by edge (u, v)
                //(a single degree is < n, so it fits in an int)
                total += intersect(nu, du,
                                   &col[row_ptr[v]],(int)(row_ptr[v+1]-row_ptr[v]));
            }
        }
        return total;
    }
 
Edge *read_edges(FILE *f, long *num_edges)
{
    long count = 0;
    long capacity = 1024;
    char *line = NULL;
    size_t line_size = 0;

    *num_edges = 0;

    Edge *edges = malloc(capacity * sizeof *edges);
    if (edges == NULL)
        return NULL;

    while (getline(&line, &line_size, f) != -1) {
        Edge e;

        /* skip comments, blank and malformed lines */
        if (line[0] == '#' || line[0] == '%' ||
            sscanf(line, "%d %d", &e.u, &e.v) != 2)
            continue;

        /* array full: double its capacity */
        if (count == capacity) {
            capacity *= 2;
            Edge *tmp = realloc(edges, capacity * sizeof *edges);
            if (tmp == NULL) {
                free(edges);
                free(line);
                return NULL;
            }
            edges = tmp;
        }

        edges[count++] = e;
    }

    free(line);

    /* getline also returns -1 on errors, not only at end of file */
    if (!feof(f)) {
        free(edges);
        return NULL;
    }

    *num_edges = count;
    return edges;
}


/* ---------------------------------------------------------------------
 * Cleaning
 * ------------------------------------------------------------------- */

/* qsort/bsearch comparator for ints.
 * (a > b) - (a < b) instead of a - b, which can overflow. */
static int cmp_int(const void *pa, const void *pb)
{
    int a = *(const int *)pa, b = *(const int *)pb;
    return (a > b) - (a < b);
}

/* qsort comparator for edges: by u, then by v */
static int cmp_edge(const void *pa, const void *pb)
{
    const Edge *a = pa, *b = pb;
    if (a->u != b->u)
        return (a->u > b->u) - (a->u < b->u);
    return (a->v > b->v) - (a->v < b->v);
}

/* Position of id inside the sorted, duplicate-free array ids.
 * id is always present, because ids was built from these same edges. */
static int lookup_id(const int *ids, int n, int id)
{
    const int *p = bsearch(&id, ids, n, sizeof *ids, cmp_int);
    return (int)(p - ids);
}

/* Remap the node IDs used in e[0..m-1] to 0..n-1.
 * 1. copy every endpoint into ids[] (2m entries)
 * 2. sort ids[] and drop duplicates -> the n distinct IDs, ascending
 * 3. new ID of a node = its index in ids[] (found with binary search)
 * The mapping is monotone (a < b  =>  new(a) < new(b)), so an edge
 * with u < v still has u < v after remapping.
 * Memory is O(m), independent of how large the original IDs are.
 * Returns 0 on success, -1 if malloc fails. */
static int remap_ids(Edge *e, long m, int *n_out)
{
    int *ids = malloc(2 * (size_t)m * sizeof *ids);
    if (ids == NULL)
        return -1;

    for (long i = 0; i < m; i++) {
        ids[2 * i]     = e[i].u;
        ids[2 * i + 1] = e[i].v;
    }
    qsort(ids, 2 * (size_t)m, sizeof *ids, cmp_int);

    /* unique: keep ids[k] only if it differs from the last kept one */
    int n = 0;
    for (long k = 0; k < 2 * m; k++)
        if (n == 0 || ids[k] != ids[n - 1])
            ids[n++] = ids[k];

    for (long i = 0; i < m; i++) {
        e[i].u = lookup_id(ids, n, e[i].u);
        e[i].v = lookup_id(ids, n, e[i].v);
    }

    free(ids);
    *n_out = n;
    return 0;
}

/* Clean the raw edge list in place. On return e[0..*m_out-1] holds
 * the undirected edges, each once, with 0 <= u < v < *n_out, sorted
 * by (u, v). Returns 0 on success, -1 on allocation failure. */
int clean_edges(Edge *e, long num_edges, long *m_out, int *n_out)
{
    long m = 0;

    /* pass 1: drop self-loops and orient every edge so that u < v */
    for (long i = 0; i < num_edges; i++) {
        int u = e[i].u, v = e[i].v;
        if (u == v)
            continue;
        if (u > v) {
            e[m].u = v;
            e[m].v = u;
        } else {
            e[m].u = u;
            e[m].v = v;
        }
        m++;
    }

    *n_out = 0;
    *m_out = 0;
    if (m == 0)                 /* empty graph: nothing else to do */
        return 0;

    /* pass 2: compact node IDs to 0..n-1 */
    if (remap_ids(e, m, n_out) != 0)
        return -1;

    /* pass 3: sort, so duplicates become adjacent */
    qsort(e, (size_t)m, sizeof *e, cmp_edge);

    /* pass 4: remove duplicates (same trick as the unique on ids) */
    long k = 0;
    for (long i = 0; i < m; i++)
        if (k == 0 || e[i].u != e[k - 1].u || e[i].v != e[k - 1].v)
            e[k++] = e[i];

    *m_out = k;
    return 0;
}

/* ---------------------------------------------------------------------
 * CSR construction
 * ------------------------------------------------------------------- */

/* Build the CSR from the output of clean_edges: e[0..m-1] with u < v,
 * sorted by (u, v), no duplicates, node IDs in 0..n-1.
 * Each edge is stored once, in the row of its smaller endpoint.
 * Returns 0 on success, -1 on allocation failure (g is then empty). */
int build_csr(const Edge *e, long m, int n, CSR *g)
{
    g->n = n;
    g->m = m;
    /* calloc: row_ptr must start at all zeros for the degree count */
    g->row_ptr = calloc((size_t)n + 1, sizeof *g->row_ptr);
    /* +1 so the size is never 0 (malloc(0) may legally return NULL) */
    g->col = malloc(((size_t)m + 1) * sizeof *g->col);
    if (g->row_ptr == NULL || g->col == NULL) {
        free_csr(g);
        return -1;
    }

    /* 1. count out-degrees, shifted by one: row_ptr[u+1] = deg+(u) */
    for (long i = 0; i < m; i++)
        g->row_ptr[e[i].u + 1]++;

    /* 2. prefix sum: row_ptr[u] = deg+(0) + ... + deg+(u-1),
     *    i.e. the index in col where the neighbors of u start */
    for (int u = 0; u < n; u++)
        g->row_ptr[u + 1] += g->row_ptr[u];

    /* 3. fill col. The edges are sorted by (u, v), so they are already
     *    grouped by row in the right order: edge i lands exactly at
     *    col[i], and every N+(u) comes out sorted by v. */
    for (long i = 0; i < m; i++)
        g->col[i] = e[i].v;

    return 0;
}

/* Release the arrays of g. Safe on a partially built CSR (free(NULL)
 * is a no-op) and safe to call twice. */
void free_csr(CSR *g)
{
    free(g->row_ptr);
    free(g->col);
    g->row_ptr = NULL;
    g->col = NULL;
    g->n = 0;
    g->m = 0;
}
