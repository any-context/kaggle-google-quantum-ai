/* cutsearch2: exact single-AND steered cut search, multithreaded Gray-code enumeration (own code, 2026-11-24,
 * gen_chem.engine38 / build/gen/chem-minrank/NOTES.md).
 *
 * Problem: window W (basis b_1..b_N of W / const, generators U_1..U_g of the u-space), target Z = W + D (codim m).
 * A single-AND cut is u . w with u, w in W, u . w in Z, u . w not in W.  For u = sum_k s_k U_k the columns
 * c_j(u) = u . b_j mod Z (j = 1..N) satisfy the trivial relation sum_j [u]_j c_j = u . u = u = 0, so a cut exists iff
 * rank_Z(c_1..c_N) < rank_W(c_1..c_N mod W).  rank_W <= N - 1 always (same trivial relation), so the test is
 *   (a) filter: the first 64 Z-quotient coordinates have rank < N - 1 (a second column reduces to zero; a projection
 *       never raises the rank, so no hit is lost), then (b) rank_Z < rank_W on the full 128-bit columns (exact).
 *
 * stdin (binary, little endian): int32 N, g, nthreads, log2chunk; int64 maxsteps; then g blocks of N x 4 uint64
 * (image of U_k . b_j in H/Z, then in H/W; low words first).
 * stdout: every hit t of the lowest chunk that has one (u = XOR of the U_k with bit k of t ^ (t >> 1)), one per line,
 * then "steps S" (Gray steps examined by all threads, chunks in flight included).  Deterministic: every chunk up to
 * the lowest hit chunk is examined completely, so the reported hits do not depend on thread timing. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;

static int N, G, NT, LCH;
static int64_t MAXSTEPS, NCHUNK;
static u128 *D, *E;                 /* [k * N + j] */
static uint64_t *D64;               /* low 64 bits of D (hot loop) */
static int64_t next_chunk = 0, best_chunk = INT64_MAX, steps_total = 0;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
#define MAXHIT 64
static int64_t hits[MAXHIT];
static int nhits = 0;

static inline int hibit(u128 x) {
    uint64_t hi = (uint64_t)(x >> 64), lo = (uint64_t)x;
    if (hi) return 127 - __builtin_clzll(hi);
    return 63 - __builtin_clzll(lo);
}

/* rank of n columns (pivot table cleared again on return) */
static int rank_of(const u128 *col, int n, u128 *piv, int *used) {
    int r = 0;
    for (int j = 0; j < n; j++) {
        u128 x = col[j];
        while (x) {
            int b = hibit(x);
            if (!piv[b]) { piv[b] = x; used[r++] = b; break; }
            x ^= piv[b];
        }
    }
    for (int i = 0; i < r; i++) piv[used[i]] = 0;
    return r;
}

/* full exact test for u = gray(t): recompute the 128-bit columns from the generators */
static int exact_hit(int64_t t, u128 *col, u128 *colw, u128 *piv, int *used) {
    int64_t g = t ^ (t >> 1);
    memset(col, 0, sizeof(u128) * N);
    memset(colw, 0, sizeof(u128) * N);
    for (int k = 0; k < G; k++)
        if (g >> k & 1)
            for (int j = 0; j < N; j++) { col[j] ^= D[(size_t)k * N + j]; colw[j] ^= E[(size_t)k * N + j]; }
    int rz = rank_of(col, N, piv, used);
    int rw = rank_of(colw, N, piv, used);
    return rz < rw;
}

static void *worker(void *arg) {
    (void)arg;
    uint64_t *c64 = malloc(sizeof(uint64_t) * N);
    u128 *col = malloc(sizeof(u128) * N), *colw = malloc(sizeof(u128) * N);
    u128 piv[128];
    uint64_t piv64[64];
    int used[128];
    memset(piv, 0, sizeof(piv));
    memset(piv64, 0, sizeof(piv64));
    for (;;) {
        pthread_mutex_lock(&mu);
        int64_t c = next_chunk++;
        int64_t best = best_chunk;
        pthread_mutex_unlock(&mu);
        if (c >= NCHUNK || c > best) break;
        int64_t t0 = c << LCH, t1 = (c + 1) << LCH;
        if (t1 > MAXSTEPS) t1 = MAXSTEPS;
        if (t0 == 0) t0 = 1;
        int64_t g0 = t0 ^ (t0 >> 1);
        memset(c64, 0, sizeof(uint64_t) * N);
        for (int k = 0; k < G; k++)
            if (g0 >> k & 1)
                for (int j = 0; j < N; j++) c64[j] ^= D64[(size_t)k * N + j];
        int64_t local_hits[MAXHIT];
        int nl = 0;
        int64_t t;
        for (t = t0; t < t1; t++) {
            if (t > t0) {
                const uint64_t *d = D64 + (size_t)__builtin_ctzll((uint64_t)t) * N;
                for (int j = 0; j < N; j++) c64[j] ^= d[j];
            }
            /* filter on the first 64 Z-quotient coordinates (a projection: its rank never exceeds the true rank, so
             * every true hit passes): a second dependent column means projected rank <= N - 2 */
            int r = 0, dep = 0;
            for (int j = 0; j < N; j++) {
                uint64_t x = c64[j];
                while (x) {
                    int b = 63 - __builtin_clzll(x);
                    if (!piv64[b]) { piv64[b] = x; used[r++] = b; break; }
                    x ^= piv64[b];
                }
                if (!x && ++dep >= 2) break;
            }
            for (int i = 0; i < r; i++) piv64[used[i]] = 0;
            if (dep >= 2 && exact_hit(t, col, colw, piv, used) && nl < MAXHIT) local_hits[nl++] = t;
        }
        pthread_mutex_lock(&mu);
        steps_total += t - t0;
        if (nl) {
            if (c < best_chunk) { best_chunk = c; nhits = 0; }
            if (c == best_chunk)
                for (int i = 0; i < nl && nhits < MAXHIT; i++) hits[nhits++] = local_hits[i];
        }
        pthread_mutex_unlock(&mu);
    }
    free(c64);
    free(col);
    free(colw);
    return NULL;
}

static int cmp64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

int main(void) {
    int32_t hdr[4];
    if (fread(hdr, 4, 4, stdin) != 4 || fread(&MAXSTEPS, 8, 1, stdin) != 1) return 2;
    N = hdr[0]; G = hdr[1]; NT = hdr[2]; LCH = hdr[3];
    if (N > 128 || G > 62 || NT < 1 || NT > 64 || LCH < 4 || LCH > 40) return 3;
    if (MAXSTEPS > ((int64_t)1 << G)) MAXSTEPS = (int64_t)1 << G;
    D = malloc(sizeof(u128) * (size_t)G * N);
    E = malloc(sizeof(u128) * (size_t)G * N);
    for (int k = 0; k < G; k++)
        for (int j = 0; j < N; j++) {
            uint64_t w[4];
            if (fread(w, 8, 4, stdin) != 4) return 4;
            D[(size_t)k * N + j] = ((u128)w[1] << 64) | w[0];
            E[(size_t)k * N + j] = ((u128)w[3] << 64) | w[2];
        }
    D64 = malloc(sizeof(uint64_t) * (size_t)G * N);
    for (size_t i = 0; i < (size_t)G * N; i++) D64[i] = (uint64_t)D[i];
    NCHUNK = (MAXSTEPS + ((int64_t)1 << LCH) - 1) >> LCH;
    pthread_t th[64];
    for (int i = 0; i < NT; i++) pthread_create(&th[i], NULL, worker, NULL);
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
    qsort(hits, nhits, sizeof(int64_t), cmp64);
    for (int i = 0; i < nhits; i++) printf("%lld\n", (long long)hits[i]);
    printf("steps %lld\n", (long long)steps_total);
    return 0;
}
