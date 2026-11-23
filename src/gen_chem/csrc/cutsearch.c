/* cutsearch: Gray-code enumeration of u = sum_k g_k U_k (U_k given generators of the window W) for a single-AND
 * steered cut: some w in W with u.w in Z but not in W, i.e. rank of the images of u.b_j in H/Z is below their rank
 * in H/W (both quotients <= 128 bits).  Own code (gen_chem.engine38, 2026-11-24).
 *
 * stdin (binary, little endian): int32 n, m, ngen, maxhits; int64 maxsteps; then ngen blocks of n x 4 uint64
 * (image of U_k . b_j in H/Z, then in H/W; low words first).  stdout: one Gray step t per line for every hit (u = XOR of the
 * U_k with bit k of t ^ (t >> 1)), then "steps S".  Deterministic. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;

static int hibit(u128 x) {
    uint64_t hi = (uint64_t)(x >> 64), lo = (uint64_t)x;
    if (hi) return 127 - __builtin_clzll(hi);
    return 63 - __builtin_clzll(lo);
}

int main(void) {
    int32_t hdr[4];
    int64_t maxsteps;
    if (fread(hdr, 4, 4, stdin) != 4 || fread(&maxsteps, 8, 1, stdin) != 1) return 2;
    int n = hdr[0], m = hdr[1], ngen = hdr[2], maxhits = hdr[3];
    if (n > 128 || m > 128 || ngen > 62) return 3;
    u128 *D = malloc(sizeof(u128) * (size_t)ngen * n);
    u128 *E = malloc(sizeof(u128) * (size_t)ngen * n);
    for (int k = 0; k < ngen; k++)
        for (int j = 0; j < n; j++) {
            uint64_t w[4];
            if (fread(w, 8, 4, stdin) != 4) return 4;
            D[(size_t)k * n + j] = ((u128)w[1] << 64) | w[0];
            E[(size_t)k * n + j] = ((u128)w[3] << 64) | w[2];
        }
    u128 *col = calloc(n, sizeof(u128));
    u128 *colw = calloc(n, sizeof(u128));
    u128 piv[128];
    int hits = 0;
    int64_t t;
    for (t = 1; t < maxsteps && t < ((int64_t)1 << ngen); t++) {
        int k = __builtin_ctzll((uint64_t)t);           /* Gray code flips bit k at step t */
        const u128 *d = D + (size_t)k * n, *e = E + (size_t)k * n;
        for (int j = 0; j < n; j++) { col[j] ^= d[j]; colw[j] ^= e[j]; }
        memset(piv, 0, sizeof(piv));
        int rw = 0;
        for (int j = 0; j < n; j++) {
            u128 x = colw[j];
            while (x) {
                int b = hibit(x);
                if (!piv[b]) { piv[b] = x; rw++; break; }
                x ^= piv[b];
            }
        }
        memset(piv, 0, sizeof(piv));
        int rank = 0, ok = 1;
        for (int j = 0; j < n; j++) {
            u128 x = col[j];
            while (x) {
                int b = hibit(x);
                if (!piv[b]) { piv[b] = x; rank++; break; }
                x ^= piv[b];
            }
            if (rank >= rw) { ok = 0; break; }
        }
        if (ok) {
            printf("%lld\n", (long long)t);
            if (++hits >= maxhits) break;
        }
    }
    printf("steps %lld\n", (long long)t);
    (void)m;
    return 0;
}
