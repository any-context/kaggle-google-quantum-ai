/* Exact linear matroid parity over GF(2) via Lovasz' randomized rank formula in GF(2^64) (pclmul).
   Input (text): n m ; then m lines: hex(a_k) hex(b_k) (n-bit GF(2) vectors, bit j = coordinate j).
   Output: "nu <v> rank <r>" then "match <indices>" (maximum matching, verified independent over GF(2)).
   Usage: lmp <file> [seed]  */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <wmmintrin.h>
#include <emmintrin.h>
typedef uint64_t gf;
static inline gf gfmul(gf a, gf b) {
    __m128i x = _mm_set_epi64x(0, (long long)a), y = _mm_set_epi64x(0, (long long)b);
    __m128i p = _mm_clmulepi64_si128(x, y, 0x00);
    __m128i P = _mm_set_epi64x(0, 0x1B);
    __m128i hi = _mm_srli_si128(p, 8);
    __m128i r1 = _mm_clmulepi64_si128(hi, P, 0x00);
    __m128i hi2 = _mm_srli_si128(r1, 8);
    __m128i r2 = _mm_clmulepi64_si128(hi2, P, 0x00);
    __m128i res = _mm_xor_si128(_mm_xor_si128(p, r1), r2);
    return (gf)_mm_cvtsi128_si64(res);
}
static gf gfinv(gf a) { gf r = 1, s = a; for (int i = 1; i < 64; i++) { s = gfmul(s, s); r = gfmul(r, s); } return r; }
static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static int n, m;
static gf *Y, *W;
static uint8_t *A, *B; /* m x n bit vectors */
static gf *t;
static int rank_of(gf *M) {
    int r = 0;
    for (int c = 0; c < n && r < n; c++) {
        int p = -1;
        for (int i = r; i < n; i++) if (M[(size_t)i * n + c]) { p = i; break; }
        if (p < 0) continue;
        if (p != r) for (int j = 0; j < n; j++) { gf tmp = M[(size_t)p * n + j]; M[(size_t)p * n + j] = M[(size_t)r * n + j]; M[(size_t)r * n + j] = tmp; }
        gf inv = gfinv(M[(size_t)r * n + c]);
        gf *rr = M + (size_t)r * n;
        for (int i = r + 1; i < n; i++) {
            gf *ri = M + (size_t)i * n;
            gf f = ri[c]; if (!f) continue;
            f = gfmul(f, inv);
            for (int j = c; j < n; j++) ri[j] ^= gfmul(f, rr[j]);
        }
        r++;
    }
    return r;
}
static void addpair(int k) { /* Y ^= t_k (a b^T + b a^T) */
    uint8_t *a = A + (size_t)k * n, *b = B + (size_t)k * n; gf tk = t[k];
    for (int i = 0; i < n; i++) {
        if (!a[i] && !b[i]) continue;
        gf *yi = Y + (size_t)i * n;
        if (a[i]) for (int j = 0; j < n; j++) if (b[j]) yi[j] ^= tk;
        if (b[i]) for (int j = 0; j < n; j++) if (a[j]) yi[j] ^= tk;
    }
}
static int cur_rank(void) { memcpy(W, Y, (size_t)n * n * sizeof(gf)); return rank_of(W); }
/* GF(2) independence check of the kept pairs */
static int gf2_rank(int *keep, int nk) {
    int words = (n + 63) / 64; uint64_t *rows = calloc((size_t)2 * nk * words, 8); int cnt = 0;
    for (int q = 0; q < nk; q++) for (int h = 0; h < 2; h++) {
        uint8_t *v = (h ? B : A) + (size_t)keep[q] * n; uint64_t *r = rows + (size_t)cnt * words;
        for (int j = 0; j < n; j++) if (v[j]) r[j / 64] |= 1ULL << (j % 64);
        cnt++;
    }
    int r = 0;
    for (int c = 0; c < n && r < cnt; c++) {
        int p = -1;
        for (int i = r; i < cnt; i++) if (rows[(size_t)i * words + c / 64] >> (c % 64) & 1) { p = i; break; }
        if (p < 0) continue;
        for (int w = 0; w < words; w++) { uint64_t tmp = rows[(size_t)p * words + w]; rows[(size_t)p * words + w] = rows[(size_t)r * words + w]; rows[(size_t)r * words + w] = tmp; }
        for (int i = 0; i < cnt; i++) if (i != r && (rows[(size_t)i * words + c / 64] >> (c % 64) & 1))
            for (int w = 0; w < words; w++) rows[(size_t)i * words + w] ^= rows[(size_t)r * words + w];
        r++;
    }
    free(rows); return r;
}
static int hexbit(char ch) { return ch >= 'a' ? ch - 'a' + 10 : ch >= 'A' ? ch - 'A' + 10 : ch - '0'; }
static void parsehex(const char *s, uint8_t *v) { /* hex string = big integer; bit j -> v[j] */
    int L = strlen(s); memset(v, 0, n);
    for (int p = 0; p < L; p++) { int d = hexbit(s[L - 1 - p]); for (int b = 0; b < 4; b++) { int j = 4 * p + b; if (j < n && (d >> b & 1)) v[j] = 1; } }
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r"); if (!f) { perror("open"); return 1; }
    if (argc > 2) rs ^= strtoull(argv[2], 0, 10) * 0x2545F4914F6CDD1DULL;
    if (fscanf(f, "%d %d", &n, &m) != 2) return 1;
    A = malloc((size_t)m * n); B = malloc((size_t)m * n); t = malloc(m * sizeof(gf));
    char *buf = malloc(n / 4 + 64);
    for (int k = 0; k < m; k++) {
        fscanf(f, "%s", buf); parsehex(buf, A + (size_t)k * n);
        fscanf(f, "%s", buf); parsehex(buf, B + (size_t)k * n);
        do { t[k] = rnd(); } while (!t[k]);
    }
    fclose(f);
    Y = calloc((size_t)n * n, sizeof(gf)); W = malloc((size_t)n * n * sizeof(gf));
    for (int k = 0; k < m; k++) addpair(k);
    int R0 = cur_rank();
    fprintf(stderr, "n=%d m=%d rank=%d nu=%d\n", n, m, R0, R0 / 2);
    int *keep = malloc(m * sizeof(int)); int nk = 0;
    for (int k = 0; k < m; k++) {
        addpair(k); /* remove pair k (char 2) */
        int r = cur_rank();
        if (r == R0) continue; /* not needed */
        addpair(k); keep[nk++] = k;
        if (nk % 20 == 0) fprintf(stderr, "  kept %d after %d/%d\n", nk, k + 1, m);
    }
    int r2 = gf2_rank(keep, nk);
    printf("nu %d rank %d kept %d gf2rank %d %s\n", R0 / 2, R0, nk, r2, (r2 == 2 * nk && nk == R0 / 2) ? "OK" : "MISMATCH");
    printf("match"); for (int q = 0; q < nk; q++) printf(" %d", keep[q]); printf("\n");
    return 0;
}
