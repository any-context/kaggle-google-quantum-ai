// qcore.h -- quadratic programs for a bilinear map over GF(2) (round 39, gf12-quadratic-ea)
// A product (a.z)(b.z), z=(x,y) in GF(2)^N, N=2n, has quadratic part = alternating form a^b in
// Lambda^2 (D = N(N-1)/2 coords, pair (i<j) bit = a_i b_j + a_j b_i). A K-product program computes the
// n target forms W_i (mod affine terms, which are free XORs) iff W <= span{a_k^b_k}.
// deficit d(P) = dim(W+P) - dim(P).  planefind(S,U): all planes a^b in U \ S (exact, all a in GF(2)^N).
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#define WD 5
typedef struct { uint64_t w[WD]; } V;
static int n, N, D, PI[32][32];
static inline void vx(V *a, const V *b) { for (int i = 0; i < WD; i++) a->w[i] ^= b->w[i]; }
static inline int vz(const V *a) { for (int i = 0; i < WD; i++) if (a->w[i]) return 0; return 1; }
static inline int vlow(const V *a) { for (int i = 0; i < WD; i++) if (a->w[i]) return i * 64 + __builtin_ctzll(a->w[i]); return -1; }
static inline int vbit(const V *a, int p) { return (a->w[p >> 6] >> (p & 63)) & 1; }
static inline void vset(V *a, int p) { a->w[p >> 6] ^= 1ULL << (p & 63); }
static void setup(int nn) {
  n = nn; N = 2 * n; D = 0;
  for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++) { PI[i][j] = PI[j][i] = D++; }
  for (int i = 0; i < N; i++) PI[i][i] = -1;
  if (D > 64 * WD) { fprintf(stderr, "D too big\n"); exit(1); }
}
static V wedge(uint32_t a, uint32_t b) {
  V r; memset(&r, 0, sizeof r);
  for (int i = 0; i < N; i++) for (int j = i + 1; j < N; j++)
    if ((((a >> i) & (b >> j)) ^ ((a >> j) & (b >> i))) & 1) vset(&r, PI[i][j]);
  return r;
}
// echelon basis with lowest-bit pivots and pivot table
typedef struct { V b[320]; int r; short piv[320]; } Ech;
static void ech_init(Ech *e) { e->r = 0; for (int i = 0; i < D; i++) e->piv[i] = -1; }
static void ech_red(const Ech *e, V *v) {
  for (int wi = 0; wi < WD; wi++) {
    uint64_t m;
    while ((m = v->w[wi])) {
      // find lowest set bit that is a pivot; bits that are not pivots are skipped
      uint64_t mm = m; int done = 1;
      while (mm) { int p = wi * 64 + __builtin_ctzll(mm); mm &= mm - 1; int k = e->piv[p]; if (k >= 0) { vx(v, &e->b[k]); done = 0; break; } }
      if (done) break;
    }
  }
}
static int ech_add(Ech *e, V v) { ech_red(e, &v); if (vz(&v)) return 0; int p = vlow(&v); e->piv[p] = e->r; e->b[e->r++] = v; return 1; }
// target forms from a bilinear reference program (u, v, w): v given as y-mask (shifted if < 2^n)
static int load_prog(const char *fn, uint32_t *A, uint32_t *B, uint32_t *C, int shift) {
  FILE *f = fopen(fn, "r"); if (!f) { perror(fn); exit(1); }
  int k = 0; unsigned long long a, b, c;
  while (fscanf(f, "%llu %llu %llu", &a, &b, &c) == 3) { A[k] = a; B[k] = b; C[k] = c; k++; }
  fclose(f);
  // raw bilinear format (all y-masks < 2^n): shift; full 2n-bit quadratic files are left alone
  int raw = 1; for (int t = 0; t < k; t++) if (B[t] >= (1u << n) || A[t] >= (1u << n)) raw = 0;
  if (shift && raw) for (int t = 0; t < k; t++) B[t] <<= n;
  return k;
}
static V Wt[32];
static void build_targets(const char *ref) {
  uint32_t A[512], B[512], C[512]; int k = load_prog(ref, A, B, C, 1);
  for (int i = 0; i < n; i++) memset(&Wt[i], 0, sizeof(V));
  for (int t = 0; t < k; t++) { V p = wedge(A[t], B[t]); for (int i = 0; i < n; i++) if ((C[t] >> i) & 1) vx(&Wt[i], &p); }
}
static int deficit(const V *P, int K) {
  static __thread Ech e; ech_init(&e); int r = 0;
  for (int k = 0; k < K; k++) r += ech_add(&e, P[k]);
  int r2 = r; for (int i = 0; i < n; i++) r2 += ech_add(&e, Wt[i]);
  return r2 - r;
}
// planefind: count/sample planes in U \ S. Hs[p], Hu[p] = canonical reductions of e_p mod S, U.
typedef struct { long cnt; uint32_t a, b; long nA; } PFres;
static int rank_small(V *vs, int m) {
  V bs[32]; int pv[32], r = 0;
  for (int j = 0; j < m; j++) {
    V v = vs[j];
    for (int t = 0; t < r; t++) if (vbit(&v, pv[t])) vx(&v, &bs[t]);
    if (!vz(&v)) { pv[r] = vlow(&v); bs[r++] = v; }
  }
  return r;
}
// kernel of b -> H(a^b) (H given by column table), returns basis masks
static int kernel_small(const V *Hc, uint32_t a, uint32_t *ker) {
  V vs[32]; for (int j = 0; j < N; j++) { memset(&vs[j], 0, sizeof(V)); for (int i = 0; i < N; i++) if (i != j && ((a >> i) & 1)) vx(&vs[j], &Hc[PI[i][j]]); }
  V bs[32]; uint32_t cm[32]; int pv[32], r = 0, nk = 0;
  for (int j = 0; j < N; j++) {
    V v = vs[j]; uint32_t c = 1u << j;
    for (int t = 0; t < r; t++) if (vbit(&v, pv[t])) { vx(&v, &bs[t]); c ^= cm[t]; }
    if (vz(&v)) ker[nk++] = c; else { pv[r] = vlow(&v); bs[r] = v; cm[r++] = c; }
  }
  return nk;
}
static uint64_t rng_s[64][2];
static inline uint64_t rnd(int t) { uint64_t s1 = rng_s[t][0]; const uint64_t s0 = rng_s[t][1]; rng_s[t][0] = s0; s1 ^= s1 << 23; rng_s[t][1] = s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26); return rng_s[t][1] + s0; }
static void seed_rng(uint64_t s) { for (int t = 0; t < 64; t++) { rng_s[t][0] = s * 0x9E3779B97F4A7C15ULL + t * 7919 + 1; rng_s[t][1] = (s + 1) * 0xBF58476D1CE4E5B9ULL ^ (t * 104729); for (int i = 0; i < 20; i++) rnd(t); } }
// Hc tables from echelon bases
static void colred(const Ech *e, V *Hc) { for (int p = 0; p < D; p++) { memset(&Hc[p], 0, sizeof(V)); vset(&Hc[p], p); ech_red(e, &Hc[p]); } }
// enumerate a in [1, 2^N): count a with rank_U(a) < rank_S(a); sample one plane uniformly over such a.
// par = use OpenMP; tid = rng stream for serial
static PFres planefind(const V *Hs, const V *Hu, int par, int tid) {
  PFres res = {0, 0, 0, 0};
  uint32_t tot = 1u << N; uint32_t CH = tot >= 4096 ? 1024 : tot;
  long nch = tot / CH;
  long cnt = 0; uint32_t pickA = 0; uint64_t bestkey = ~0ULL;
#pragma omp parallel for schedule(dynamic, 16) reduction(+:cnt) if (par)
  for (long ch = 0; ch < nch; ch++) {
    uint32_t base = ch * CH;
    V vs[32], vu[32];
    uint32_t a = base ^ (base >> 1);
    for (int j = 0; j < N; j++) { memset(&vs[j], 0, sizeof(V)); memset(&vu[j], 0, sizeof(V)); for (int i = 0; i < N; i++) if (i != j && ((a >> i) & 1)) { vx(&vs[j], &Hs[PI[i][j]]); vx(&vu[j], &Hu[PI[i][j]]); } }
    uint64_t lk = ~0ULL; uint32_t la = 0;
    for (uint32_t t = 0; t < CH; t++) {
      if (t) { int bt = __builtin_ctz(base + t); a ^= 1u << bt; for (int j = 0; j < N; j++) if (j != bt) { vx(&vs[j], &Hs[PI[bt][j]]); vx(&vu[j], &Hu[PI[bt][j]]); } }
      if (!a) continue;
      V t1[32], t2[32]; memcpy(t1, vu, N * sizeof(V));
      int ru = rank_small(t1, N);
      if (ru == N - 1) continue;            // kernel_U = {0,a}: no plane with this a
      memcpy(t2, vs, N * sizeof(V));
      int rs = rank_small(t2, N);
      if (ru < rs) { cnt++; uint64_t key = (uint64_t)(a * 0x9E3779B1u) ^ ((uint64_t)tid << 40); key = key * 0xD6E8FEB86659FD93ULL ^ rng_s[tid][0]; if (key < lk) { lk = key; la = a; } }
    }
    if (lk != ~0ULL) {
#pragma omp critical
      { if (lk < bestkey) { bestkey = lk; pickA = la; } }
    }
  }
  res.cnt = cnt;
  if (cnt) {
    uint32_t ku[32], ks[32]; int nu = kernel_small(Hu, pickA, ku); (void)ks;
    // pick random combination of U-kernel not in S-kernel
    for (int tries = 0; tries < 1000; tries++) {
      uint32_t b = 0; for (int i = 0; i < nu; i++) if (rnd(tid) & 1) b ^= ku[i];
      if (b == 0 || b == pickA) continue;
      V w = wedge(pickA, b); V w2 = w; // test not in S: reduce via Hs columns
      V red; memset(&red, 0, sizeof red); for (int p = 0; p < D; p++) if (vbit(&w2, p)) vx(&red, &Hs[p]);
      if (!vz(&red)) { res.a = pickA; res.b = b; break; }
    }
  }
  return res;
}
// list all distinct planes in U \ S (cap). planes canonical (min vector, middle) -> stored as (a,b) with a<b<a^b? use sorted triple
static int pf_lista(const V *Hs, const V *Hu, uint32_t *as, int cap) {
  uint32_t tot = 1u << N; uint32_t CH = tot >= 4096 ? 1024 : tot; long nch = tot / CH; int na = 0;
#pragma omp parallel for schedule(dynamic, 16)
  for (long ch = 0; ch < nch; ch++) {
    uint32_t base = ch * CH; V vs[32], vu[32]; uint32_t a = base ^ (base >> 1);
    for (int j = 0; j < N; j++) { memset(&vs[j], 0, sizeof(V)); memset(&vu[j], 0, sizeof(V)); for (int i = 0; i < N; i++) if (i != j && ((a >> i) & 1)) { vx(&vs[j], &Hs[PI[i][j]]); vx(&vu[j], &Hu[PI[i][j]]); } }
    for (uint32_t t = 0; t < CH; t++) {
      if (t) { int bt = __builtin_ctz(base + t); a ^= 1u << bt; for (int j = 0; j < N; j++) if (j != bt) { vx(&vs[j], &Hs[PI[bt][j]]); vx(&vu[j], &Hu[PI[bt][j]]); } }
      if (!a) continue;
      V t1[32], t2[32]; memcpy(t1, vu, N * sizeof(V)); int ru = rank_small(t1, N); if (ru == N - 1) continue;
      memcpy(t2, vs, N * sizeof(V)); int rs = rank_small(t2, N);
      if (ru < rs) {
#pragma omp critical
        { if (na < cap) as[na] = a; na++; }
      }
    }
  }
  return na;
}
static int inS(const V *Hs, V w) { V red; memset(&red, 0, sizeof red); for (int p = 0; p < D; p++) if (vbit(&w, p)) vx(&red, &Hs[p]); return !vz(&red) ? 0 : 1; }
// all planes (a<b<a^b canonical) in U\S from a-list
static int pf_planes(const V *Hs, const V *Hu, uint32_t *as, int na, uint32_t *pa, uint32_t *pb, int cap) {
  int np = 0;
  for (int i = 0; i < na; i++) { uint32_t a = as[i], ku[32]; int nu = kernel_small(Hu, a, ku);
    if (nu > 16) continue;
    for (uint32_t m = 1; m < (1u << nu); m++) { uint32_t b = 0; for (int j = 0; j < nu; j++) if ((m >> j) & 1) b ^= ku[j];
      if (b == 0 || b == a) continue; uint32_t x = a, y = b, z = a ^ b, t;
      if (x > y) { t = x; x = y; y = t; } if (y > z) { t = y; y = z; z = t; } if (x > y) { t = x; x = y; y = t; }
      if (x != a) continue; // count each plane once from its min vector
      if (b > (a ^ b)) continue; // b = middle
      if (inS(Hs, wedge(a, b))) continue;
      int dup = 0; for (int q = 0; q < np; q++) if (pa[q] == x && pb[q] == y) { dup = 1; break; }
      if (!dup && np < cap) { pa[np] = x; pb[np] = y; np++; } } }
  return np;
}
