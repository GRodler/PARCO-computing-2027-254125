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
#include <stdint.h>
#include <string.h>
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
Edge*  read_edges_fast(FILE* f,long* num_edges );

//Cleaning the Edges and building the CSR 
int clean_edges(Edge *e, long num_edges, long *m_out, int *n_out);
int clean_edges_radix(Edge *e, long num_edges, long *m_out, int *n_out);
int degree_order(Edge *e, long m, int n);
int build_csr(const Edge *e, long m, int n, CSR *g);
void free_csr(CSR *g);

//Counting triangles
long long intersect(const int *a, int na, const int *b, int nb);
long long intersect_hybrid(const int *a, int na, const int *b, int nb);
enum kernel { KERNEL_MERGE, KERNEL_HYBRID };
long long count_triangles(const CSR *g, enum kernel kernel);


//Timing
static double now_sec(void);
static int cmp_double(const void *pa, const void *pb);
static const char *schedule_name(void);

#define MAX_RUNS 1000

/* Pipeline: load -> clean -> compress (CSR) -> count.
 * Preprocessing time covers load + clean + CSR (each stage is also
 * printed on its own); counting time covers count_triangles only.
 *
 * usage: triangles_par [-w warmups] [-r runs] [-c qsort|radix] [-l getline|fast]
 *                      [-o id|degree] [-k merge|hybrid] <edge_list_file>
 *   -w  untimed warm-up counts before measuring (default 0)
 *   -r  timed counts (default 1); "counting time" is their median and
 *       every sample is printed on the "counting runs" line
 *   -c  cleaning variant: qsort (baseline) or radix (tuning)
 *   -l  loading variant: getline (baseline) or fast (tuning)
 *   -o  orientation: id (u < v, baseline) or degree (low -> high degree)
 *   -k  intersection: merge (baseline) or hybrid (merge / galloping)
 * Threads and schedule come from OMP_NUM_THREADS and OMP_SCHEDULE. */
int main(int argc, char *argv[]){
    int warmups = 0, runs = 1, opt;
    const char *clean_name = "qsort", *load_name = "getline";
    Edge *(*load)(FILE *, long *) = read_edges;
    int by_degree = 0;
    enum kernel kernel = KERNEL_MERGE;
    int (*clean)(Edge *, long, long *, int *) = clean_edges;
    while ((opt = getopt(argc, argv, "w:r:c:l:o:k:")) != -1) {
        switch (opt) {
        case 'w': warmups = atoi(optarg); break;
        case 'r': runs = atoi(optarg); break;
        case 'c':
            if (strcmp(optarg, "qsort") == 0)      clean = clean_edges;
            else if (strcmp(optarg, "radix") == 0) clean = clean_edges_radix;
            else goto usage;
            clean_name = optarg;
            break;
        case 'l':
            if (strcmp(optarg, "getline") == 0)   load = read_edges;
            else if (strcmp(optarg, "fast") == 0) load = read_edges_fast;
            else goto usage;
            load_name = optarg;
            break;
        case 'o':
            if (strcmp(optarg, "id") == 0)          by_degree = 0;
            else if (strcmp(optarg, "degree") == 0) by_degree = 1;
            else goto usage;
            break;
        case 'k':
            if (strcmp(optarg, "merge") == 0)       kernel = KERNEL_MERGE;
            else if (strcmp(optarg, "hybrid") == 0) kernel = KERNEL_HYBRID;
            else goto usage;
            break;
        default:  goto usage;
        }
    }
    if (optind != argc - 1 || warmups < 0 || runs < 1 || runs > MAX_RUNS) {
usage:
        fprintf(stderr, "usage: %s [-w warmups] [-r runs] [-c qsort|radix] [-l getline|fast]\n"
                        "       [-o id|degree] [-k merge|hybrid] <edge_list_file>\n",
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
    Edge *edges = load(f, &num_edges);
    fclose(f);
    if (edges == NULL) {
        fprintf(stderr, "error: could not read edges from %s\n", path);
        return EXIT_FAILURE;
    }

    double t_load = now_sec();

    /* clean */
    long m;
    int n;
    if (clean(edges, num_edges, &m, &n) != 0) {
        fprintf(stderr, "error: out of memory in clean_edges\n");
        free(edges);
        return EXIT_FAILURE;
    }

    double t_clean = now_sec();

    /* optional: relabel by degree before compressing */
    if (by_degree && degree_order(edges, m, n) != 0) {
        fprintf(stderr, "error: out of memory in degree_order\n");
        free(edges);
        return EXIT_FAILURE;
    }
    double t_order = now_sec();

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
        long long t = count_triangles(&g, kernel);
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
    printf("load: %s\n", load_name);
    printf("clean: %s\n", clean_name);
    printf("order: %s\n", by_degree ? "degree" : "id");
    printf("kernel: %s\n", kernel == KERNEL_HYBRID ? "hybrid" : "merge");
    printf("preprocessing time: %.6f s\n", t1 - t0);
    printf("load time: %.6f s\n", t_load - t0);
    printf("clean time: %.6f s\n", t_clean - t_load);
    printf("order time: %.6f s\n", t_order - t_clean);
    printf("csr time: %.6f s\n", t1 - t_order);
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
/* Intersection, hybrid variant (tuning: -k hybrid).
 * The merge costs O(|a| + |b|): when one list is much longer than the
 * other (a low-degree vertex next to a hub) most of those steps only
 * skip elements of the long list. Then it is cheaper to look up each
 * element of the short list in the long one with a galloping
 * (exponential + binary) search, O(|small| * log |large|). Since the
 * short list is sorted, each search starts where the previous one
 * ended. HYBRID_RATIO is the length ratio where the switch happens. */
#define HYBRID_RATIO 16

static long long intersect_gallop(const int *s, int ns, const int *l, int nl)
{
    long long count = 0;
    int lo = 0;
    for (int i = 0; i < ns && lo < nl; i++) {
        int x = s[i];
        /* gallop: find a window (lo, hi] with l[hi] >= x */
        int step = 1, hi = lo;
        while (hi < nl && l[hi] < x) {
            lo = hi + 1;
            hi += step;
            step *= 2;
        }
        if (hi > nl)
            hi = nl;
        /* binary search for the first element >= x in [lo, hi) */
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (l[mid] < x) lo = mid + 1; else hi = mid;
        }
        if (lo < nl && l[lo] == x) {
            count++;
            lo++;
        }
    }
    return count;
}

long long intersect_hybrid(const int *a, int na, const int *b, int nb)
{
    if ((long)na * HYBRID_RATIO < nb)
        return intersect_gallop(a, na, b, nb);
    if ((long)nb * HYBRID_RATIO < na)
        return intersect_gallop(b, nb, a, na);
    return intersect(a, na, b, nb);
}

long long count_triangles(const CSR *g, enum kernel kernel){
        const long *row_ptr = g->row_ptr;
        const int  *col     = g->col;
        const int   n       = g->n;
        const int   hybrid  = (kernel == KERNEL_HYBRID);
        long long total = 0;
        #pragma omp parallel for schedule(runtime) reduction(+:total)
        for(int u = 0 ; u < n ; u++){ // iterating over the vertices
            const int *nu = &col[row_ptr[u]];
            const int  du = (int)(row_ptr[u+1]-row_ptr[u]);
            for(long k = row_ptr[u]; k < row_ptr[u+1]; k++){ // iterating over edges
                int v = col[k];
                const int *nv = &col[row_ptr[v]];
                const int  dv = (int)(row_ptr[v+1]-row_ptr[v]);
                //counting the triangles closed by edge (u, v)
                //(a single degree is < n, so it fits in an int;
                // the branch on hybrid is the same for every edge)
                total += hybrid ? intersect_hybrid(nu, du, nv, dv)
                                : intersect(nu, du, nv, dv);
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


/* Loading, fast variant (tuning: -l fast).
 * Same accepted format and same result as read_edges, but the file is
 * read with a single fread into one buffer and the two integers of each
 * line are parsed by hand, instead of one getline + sscanf per line
 * (sscanf re-parses its format string and handles locales on every
 * call). Lines starting with '#' or '%', blank lines and lines without
 * two integers are skipped, as before. */
static int parse_int(const char **pp, const char *end, int *out)
{
    const char *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r'))
        p++;
    int neg = 0;
    if (p < end && (*p == '-' || *p == '+'))
        neg = (*p++ == '-');
    if (p == end || *p < '0' || *p > '9')
        return 0;
    long long x = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        x = 10 * x + (*p++ - '0');
        if (x > 2147483648LL)           /* does not fit an int */
            return 0;
    }
    if (!neg && x > 2147483647LL)
        return 0;
    *out = (int)(neg ? -x : x);
    *pp = p;
    return 1;
}

Edge *read_edges_fast(FILE *f, long *num_edges)
{
    *num_edges = 0;
    if (fseek(f, 0, SEEK_END) != 0)
        return read_edges(f, num_edges);      /* not seekable: fall back */
    long size = ftell(f);
    rewind(f);
    if (size < 0)
        return NULL;

    char *buf = malloc((size_t)size + 1);
    if (buf == NULL)
        return NULL;
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        return NULL;
    }

    /* every edge line holds at least 4 bytes ("0 1\n"): an upper bound
     * on the number of edges, so no realloc is ever needed */
    long capacity = size / 4 + 1;
    Edge *edges = malloc((size_t)capacity * sizeof *edges);
    if (edges == NULL) {
        free(buf);
        return NULL;
    }

    long count = 0;
    const char *p = buf, *end = buf + size;
    while (p < end) {
        const char *eol = memchr(p, '\n', (size_t)(end - p));
        if (eol == NULL)
            eol = end;
        Edge e;
        const char *q = p;
        if (*p != '#' && *p != '%' &&
            parse_int(&q, eol, &e.u) && parse_int(&q, eol, &e.v) &&
            count < capacity)
            edges[count++] = e;
        p = eol + 1;
    }
    free(buf);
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
 * Cleaning, radix variant (tuning: -c radix)
 *
 * Same contract as clean_edges, but the two comparison sorts become
 * LSD radix sorts on integer keys:
 *   - an edge (u, v) is the 64-bit key (u << 32) | v, so sorting the
 *     keys sorts by (u, v) and duplicates become equal neighbours;
 *   - IDs are remapped with a dense table when the largest ID is
 *     O(m) (the usual case for SNAP files), otherwise with radix sort +
 *     binary search, so memory stays O(m) whatever the IDs are.
 * Radix sort is O(k * m) for k digit passes, with no comparator calls
 * and sequential memory access; passes whose digit is the same for every
 * key are skipped.
 * ------------------------------------------------------------------- */

#define RADIX_BITS 11
#define RADIX_SIZE (1u << RADIX_BITS)

/* Sort a[0..n-1] (unsigned, only the low `bits` bits used) with tmp as
 * scratch of the same size. Returns the array holding the result. */
static uint64_t *radix_sort_u64(uint64_t *a, uint64_t *tmp, long n, int bits)
{
    static long count[RADIX_SIZE];
    for (int shift = 0; shift < bits; shift += RADIX_BITS) {
        memset(count, 0, sizeof count);
        for (long i = 0; i < n; i++)
            count[(a[i] >> shift) & (RADIX_SIZE - 1)]++;
        /* every key has the same digit: this pass would not move anything */
        if (n == 0 || count[(a[0] >> shift) & (RADIX_SIZE - 1)] == n)
            continue;
        long sum = 0;
        for (unsigned d = 0; d < RADIX_SIZE; d++) {
            long c = count[d];
            count[d] = sum;
            sum += c;
        }
        for (long i = 0; i < n; i++)
            tmp[count[(a[i] >> shift) & (RADIX_SIZE - 1)]++] = a[i];
        uint64_t *swap = a; a = tmp; tmp = swap;
    }
    return a;
}

static int bits_for(uint64_t max)
{
    int b = 1;
    while (b < 64 && (max >> b) != 0)
        b++;
    return b;
}

int clean_edges_radix(Edge *e, long num_edges, long *m_out, int *n_out)
{
    long m = 0;
    int min_id = 0, max_id = 0;

    /* pass 1: drop self-loops and orient every edge so that u < v */
    for (long i = 0; i < num_edges; i++) {
        int u = e[i].u, v = e[i].v;
        if (u == v)
            continue;
        if (u > v) { int t = u; u = v; v = t; }
        if (m == 0 || u < min_id) min_id = u;
        if (m == 0 || v > max_id) max_id = v;
        e[m].u = u;
        e[m].v = v;
        m++;
    }
    *n_out = 0;
    *m_out = 0;
    if (m == 0)
        return 0;

    /* pass 2: compact IDs to 0..n-1, order preserving */
    uint64_t range = (uint64_t)((int64_t)max_id - min_id) + 1;
    int n = 0;
    if (range <= 4 * (uint64_t)m + 1024) {
        /* dense table: mark the IDs in use, then number them in order */
        int *map = calloc(range, sizeof *map);
        if (map == NULL)
            return -1;
        for (long i = 0; i < m; i++) {
            map[e[i].u - min_id] = 1;
            map[e[i].v - min_id] = 1;
        }
        for (uint64_t k = 0; k < range; k++)
            map[k] = map[k] ? n++ : -1;
        for (long i = 0; i < m; i++) {
            e[i].u = map[e[i].u - min_id];
            e[i].v = map[e[i].v - min_id];
        }
        free(map);
    } else {
        /* sparse IDs: radix sort all endpoints, unique, binary search */
        uint64_t *ids = malloc(4 * (size_t)m * sizeof *ids);
        if (ids == NULL)
            return -1;
        for (long i = 0; i < m; i++) {
            ids[2 * i]     = (uint64_t)((int64_t)e[i].u - min_id);
            ids[2 * i + 1] = (uint64_t)((int64_t)e[i].v - min_id);
        }
        uint64_t *s = radix_sort_u64(ids, ids + 2 * m, 2 * m, bits_for(range - 1));
        for (long k = 0; k < 2 * m; k++)
            if (n == 0 || s[k] != s[n - 1])
                s[n++] = s[k];
        for (long i = 0; i < m; i++) {
            uint64_t key[2] = { (uint64_t)((int64_t)e[i].u - min_id),
                                (uint64_t)((int64_t)e[i].v - min_id) };
            int out[2];
            for (int j = 0; j < 2; j++) {
                long lo = 0, hi = n;
                while (lo < hi) {
                    long mid = (lo + hi) / 2;
                    if (s[mid] < key[j]) lo = mid + 1; else hi = mid;
                }
                out[j] = (int)lo;
            }
            e[i].u = out[0];
            e[i].v = out[1];
        }
        free(ids);
    }

    /* pass 3: radix sort the (u, v) keys; pass 4: drop duplicates */
    uint64_t *keys = malloc(2 * (size_t)m * sizeof *keys);
    if (keys == NULL)
        return -1;
    for (long i = 0; i < m; i++)
        keys[i] = ((uint64_t)e[i].u << 32) | (uint32_t)e[i].v;
    int vbits = bits_for((uint64_t)n - 1);
    /* only the low vbits of v and of u are ever non-zero */
    for (long i = 0; i < m; i++)
        keys[i] = ((keys[i] >> 32) << vbits) | (keys[i] & 0xffffffffu);
    uint64_t *sorted = radix_sort_u64(keys, keys + m, m, 2 * vbits);
    long k = 0;
    for (long i = 0; i < m; i++) {
        if (k > 0 && sorted[i] == sorted[i - 1])
            continue;
        e[k].u = (int)(sorted[i] >> vbits);
        e[k].v = (int)(sorted[i] & ((1ull << vbits) - 1));
        k++;
    }
    free(keys);

    *n_out = n;
    *m_out = k;
    return 0;
}

/* ---------------------------------------------------------------------
 * Degree ordering (tuning: -o degree)
 *
 * The baseline orients every edge from the smaller to the larger ID, so
 * N+(u) holds the neighbours of u with a larger ID: vertex 0 keeps all
 * its neighbours and the work piles up on low IDs (see the work profile
 * in results/). Degree ordering relabels the vertices by increasing
 * degree (ties by old ID) before orienting, so each edge points from its
 * lower-degree to its higher-degree endpoint. Then
 *   - every forward list is short: d+(u) <= sqrt(2m) (a vertex can only
 *     point to vertices at least as big as itself), so hubs are cheap;
 *   - the total merge work sum (d+(u) + d+(v)) drops;
 *   - the per-vertex work is flatter, which helps every schedule.
 * The cost is one extra relabel + radix sort in preprocessing, which is
 * timed and printed separately ("order time").
 *
 * Input/output: same contract as clean_edges' output (0 <= u < v < n,
 * sorted by (u, v), no duplicates), with the new labels.
 * Returns 0 on success, -1 on allocation failure.
 * ------------------------------------------------------------------- */
int degree_order(Edge *e, long m, int n)
{
    if (m == 0)
        return 0;
    long *deg = calloc((size_t)n, sizeof *deg);
    uint64_t *keys = malloc(2 * ((size_t)m > (size_t)n ? (size_t)m : (size_t)n)
                            * sizeof *keys);
    int *rank = malloc((size_t)n * sizeof *rank);
    if (deg == NULL || keys == NULL || rank == NULL) {
        free(deg); free(keys); free(rank);
        return -1;
    }
    for (long i = 0; i < m; i++) {
        deg[e[i].u]++;
        deg[e[i].v]++;
    }

    /* sort vertices by (degree, id): key = degree << idbits | id */
    int idbits = bits_for((uint64_t)n - 1);
    long maxdeg = 0;
    for (int u = 0; u < n; u++)
        if (deg[u] > maxdeg) maxdeg = deg[u];
    for (int u = 0; u < n; u++)
        keys[u] = ((uint64_t)deg[u] << idbits) | (uint64_t)u;
    uint64_t *sorted = radix_sort_u64(keys, keys + n, n,
                                      idbits + bits_for((uint64_t)maxdeg));
    for (int r = 0; r < n; r++)
        rank[sorted[r] & ((1ull << idbits) - 1)] = r;

    /* relabel, orient low rank -> high rank, sort again by (u, v) */
    for (long i = 0; i < m; i++) {
        uint64_t a = (uint64_t)rank[e[i].u], b = (uint64_t)rank[e[i].v];
        keys[i] = a < b ? (a << idbits) | b : (b << idbits) | a;
    }
    sorted = radix_sort_u64(keys, keys + m, m, 2 * idbits);
    for (long i = 0; i < m; i++) {
        e[i].u = (int)(sorted[i] >> idbits);
        e[i].v = (int)(sorted[i] & ((1ull << idbits) - 1));
    }
    free(deg); free(keys); free(rank);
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
