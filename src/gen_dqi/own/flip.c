// Own code (gen_dqi). Random walk on the flip graph of rank decompositions of a 3-tensor over GF(2)
// (method: Kauers and Moosbauer, "Flip graphs for matrix multiplication", 2022; plus transitions: Arai, Ichikawa,
// Hukushima, 2024). A decomposition is a list of terms (a, b, c) of bit masks: T = sum_t a_t (x) b_t (x) c_t.
//   flip:  two terms with an equal factor, e.g. a:  a(x)b(x)c + a(x)b'(x)c' = a(x)(b+b')(x)c + a(x)b'(x)(c+c')
//   reduce: a zero factor removes a term; two terms equal in two factors merge
//   plus:  a(x)b(x)c = (a+a')(x)b(x)c + a'(x)b(x)c with a' from another term (rank + 1, opens new flips)
// Every move keeps the tensor; the Python caller checks the result against the tensor anyway.
// usage: flip START.txt OUT.txt SEED STEPS TARGET [PLUS_AFTER]
//   START: first line r, then r lines "a b c" (unsigned decimal, each < 2^64). OUT: same format, best rank found.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
#define MAXR 512
static u64 T[3][MAXR], Bst[3][MAXR];
static int r, best;
static u64 s[2];
static inline u64 rnd(void) {            // xorshift128+
    u64 x = s[0], y = s[1]; s[0] = y; x ^= x << 23; s[1] = x ^ y ^ (x >> 17) ^ (y >> 26); return s[1] + y;
}
static void del(int i) { r--; for (int m = 0; m < 3; m++) T[m][i] = T[m][r]; }
// merge / remove around term i; returns 1 if the rank dropped
static int reduce_all(void) {
    int dropped = 0, again = 1;
    while (again) {
        again = 0;
        for (int i = 0; i < r && !again; i++) {
            if (!T[0][i] || !T[1][i] || !T[2][i]) { del(i); dropped = again = 1; break; }
            for (int j = i + 1; j < r; j++) {
                int e0 = T[0][i] == T[0][j], e1 = T[1][i] == T[1][j], e2 = T[2][i] == T[2][j];
                if (e0 + e1 + e2 >= 2) {
                    int m = !e0 ? 0 : (!e1 ? 1 : 2);          // the factor that differs (or any if all equal)
                    T[m][i] ^= T[m][j]; del(j); dropped = again = 1; break;
                }
            }
        }
    }
    return dropped;
}
int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: flip START OUT SEED STEPS TARGET [PLUS_AFTER]\n"); return 2; }
    FILE *f = fopen(argv[1], "r"); if (!f) return 2;
    if (fscanf(f, "%d", &r) != 1 || r > MAXR - 8) return 2;
    for (int i = 0; i < r; i++) if (fscanf(f, "%llu %llu %llu", &T[0][i], &T[1][i], &T[2][i]) != 3) return 2;
    fclose(f);
    u64 seed = strtoull(argv[3], 0, 10), steps = strtoull(argv[4], 0, 10);
    int target = atoi(argv[5]);
    u64 plus_after = argc > 6 ? strtoull(argv[6], 0, 10) : 200000;
    s[0] = seed * 0x9E3779B97F4A7C15ULL + 1; s[1] = seed ^ 0xD1B54A32D192ED03ULL; for (int i = 0; i < 20; i++) rnd();
    reduce_all(); best = r; memcpy(Bst, T, sizeof T);
    u64 since = 0;
    for (u64 it = 0; it < steps && best > target; it++) {
        int i = rnd() % r, m = rnd() % 3, start = rnd() % r, j = -1;
        for (int k = 0; k < r; k++) { int q = (start + k) % r; if (q != i && T[m][q] == T[m][i]) { j = q; break; } }
        if (j >= 0) {
            int x = (m + 1) % 3, y = (m + 2) % 3;
            if (rnd() & 1) { int t = x; x = y; y = t; }
            T[x][i] ^= T[x][j]; T[y][j] ^= T[y][i];
            if (reduce_all()) {
                if (r < best) { best = r; memcpy(Bst, T, sizeof T); since = 0; fprintf(stderr, "rank %d at step %llu\n", best, it); }
            }
        }
        if (++since > plus_after) {
            since = 0;
            if (r > best + 1 || r >= MAXR - 8) { r = best; memcpy(T, Bst, sizeof T); }
            else {                                             // plus transition on two random terms
                int a = rnd() % r, b = rnd() % r, mm = rnd() % 3;
                if (a != b && T[mm][a] != T[mm][b]) {
                    for (int q = 0; q < 3; q++) T[q][r] = T[q][a];
                    T[mm][r] = T[mm][b]; T[mm][a] ^= T[mm][b]; r++;
                    reduce_all();
                }
            }
        }
    }
    f = fopen(argv[2], "w"); fprintf(f, "%d\n", best);
    for (int i = 0; i < best; i++) fprintf(f, "%llu %llu %llu\n", Bst[0][i], Bst[1][i], Bst[2][i]);
    fclose(f); printf("best %d\n", best); return 0;
}
