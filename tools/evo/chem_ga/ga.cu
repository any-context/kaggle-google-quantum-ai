// census.cu -- exact linear-matroid-parity (nu) evaluator for chem-loader junk sets, GPU-batched Lovasz rank.
// Host: GF(2) prep (spans, kernels, intersections, candidate-pair groups) from inst_k.txt (export.py).
// GPU: build Y = sum_k t_k (a_k b_k^T + b_k a_k^T) over GF(2^32) and Gaussian-eliminate (rank = 2 nu, error <= n/2^32,
// one-sided: a reported nu can only be lower than the truth). CPU path: GF(2^64) pclmul rank (exact to 2^-64) for verification.
// modes:
//   census.cu inst eval <junkfile>              -- evaluate junk configs (lines: 5 groups "i:hex,hex;..."), CPU exact rank
//   census.cu inst census <i> <t> [out]         -- block i, retained vector t (0:j0 1:j1 2:j0^j1), all v in C_i: GPU histogram
//   census.cu inst batch <file> [out]           -- evaluate a file of junk configs on the GPU (EA fitness), prints nu per line
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <map>
#include <wmmintrin.h>
#include <emmintrin.h>
#include <omp.h>
#include <cuda_runtime.h>
typedef unsigned __int128 u128;
typedef uint64_t u64;
static inline int topbit(u128 v) { u64 hi = (u64)(v >> 64); return hi ? 127 - __builtin_clzll(hi) : 63 - __builtin_clzll((u64)v); }
static inline u128 vecx(int x, u64 s) { u128 v = 0; for (int t = 0; t < 3; t++) if (x >> t & 1) v ^= ((u128)s) << (35 * t); return v; }
static u128 parsehex(const char* s) { u128 v = 0; for (; *s; s++) { int c; if (*s >= '0' && *s <= '9') c = *s - '0'; else if (*s >= 'a' && *s <= 'f') c = *s - 'a' + 10; else if (*s >= 'A' && *s <= 'F') c = *s - 'A' + 10; else break; v = (v << 4) | c; } return v; }
static std::string hex128(u128 v) { char b[40]; int n = 0; if (!v) return "0"; char tmp[40]; while (v) { tmp[n++] = "0123456789abcdef"[(int)(v & 15)]; v >>= 4; } for (int i = 0; i < n; i++) b[i] = tmp[n - 1 - i]; b[n] = 0; return b; }

// ---------- labelled pivot table over GF(2)^105 with labels in GF(2)^128 ----------
struct Tab { u128 vec[105]; u128 lab[105]; unsigned char has[105]; int dim; void clear() { memset(has, 0, sizeof has); dim = 0; } };
static inline u128 reduce_lab(const Tab& T, u128 v, u128& lab) {  // full (canonical) reduction
    u128 r = 0;
    while (v) { int p = topbit(v); if (!T.has[p]) { r |= (u128)1 << p; v ^= (u128)1 << p; } else { v ^= T.vec[p]; lab ^= T.lab[p]; } }
    return r;
}
static inline int insert_lab(Tab& T, u128 v, u128 lab) {
    while (v) { int p = topbit(v); if (!T.has[p]) { T.vec[p] = v; T.lab[p] = lab; T.has[p] = 1; T.dim++; return 1; } v ^= T.vec[p]; lab ^= T.lab[p]; }
    return 0;
}
// nullspace of the map s (35 bits) -> sum_o s_o w[o]; returns basis (<= 35 vectors of 35 bits)
static int nullspace35(const u128* w, int m, u64* out) {
    u128 vec[105]; u64 lab[105]; unsigned char has[105]; memset(has, 0, sizeof has); int k = 0;
    for (int o = 0; o < m; o++) {
        u128 v = w[o]; u64 l = 1ULL << o;
        while (v) { int p = topbit(v); if (!has[p]) { vec[p] = v; lab[p] = l; has[p] = 1; break; } v ^= vec[p]; l ^= lab[p]; }
        if (!v) out[k++] = l;
    }
    return k;
}
// intersection of subspaces of GF(2)^35 given bases K1 (d1), K2 (d2); returns basis of K1 cap K2
static int intersect35(const u64* K1, int d1, const u64* K2, int d2, u64* out) {
    u64 vec[35], lab[35]; unsigned char has[35]; memset(has, 0, sizeof has); int k = 0;
    for (int j = 0; j < d1 + d2; j++) {
        u64 v = j < d1 ? K1[j] : K2[j - d1]; u64 l = 1ULL << j;
        while (v) { int p = 63 - __builtin_clzll(v); if (!has[p]) { vec[p] = v; lab[p] = l; has[p] = 1; break; } v ^= vec[p]; l ^= lab[p]; }
        if (!v) { u64 e = 0; for (int a = 0; a < d1; a++) if (l >> a & 1) e ^= K1[a]; out[k++] = e; }
    }
    return k;
}

// ---------- instance ----------
struct Block { int r, nc, elin, nj; u128 R[80]; u128 C[20]; u128 q[8][35]; u128 J[8]; Tab RT; };
struct Inst { int k; Block B[5]; };
static void load_inst(const char* fn, Inst& I) {
    FILE* f = fopen(fn, "r"); if (!f) { perror(fn); exit(1); }
    int nb; if (fscanf(f, "%d %d", &I.k, &nb) != 2 || nb != 5) { fprintf(stderr, "bad header\n"); exit(1); }
    char buf[128];
    for (int i = 0; i < 5; i++) {
        Block& b = I.B[i]; int bi;
        if (fscanf(f, " block %d r %d c %d elin %d junk %d", &bi, &b.r, &b.nc, &b.elin, &b.nj) != 5 || bi != i) { fprintf(stderr, "bad block %d\n", i); exit(1); }
        for (int j = 0; j < b.r; j++) { fscanf(f, "%s", buf); b.R[j] = parsehex(buf); }
        for (int j = 0; j < b.nc; j++) { fscanf(f, "%s", buf); b.C[j] = parsehex(buf); }
        for (int x = 1; x < 8; x++) for (int o = 0; o < 35; o++) { fscanf(f, "%s", buf); b.q[x][o] = parsehex(buf); }
        for (int j = 0; j < b.nj; j++) { fscanf(f, "%s", buf); b.J[j] = parsehex(buf); }
        b.RT.clear();
        for (int j = 0; j < b.r; j++) if (!insert_lab(b.RT, b.R[j], (u128)1 << j)) { fprintf(stderr, "dependent R row\n"); exit(1); }
    }
    fclose(f);
}

// ---------- per-block state for a junk configuration ----------
struct BState { Tab T; int dim; int kd[8]; u64 K[8][40]; };
static void build_block(const Block& b, const u128* J, int nj, BState& st) {
    st.T = b.RT; int d = b.r;
    for (int j = 0; j < nj; j++) if (insert_lab(st.T, J[j], (u128)1 << d)) d++;
    st.dim = d;
    for (int x = 1; x < 8; x++) {
        u128 w[35];
        for (int o = 0; o < 35; o++) { u128 lab = 0; w[o] = reduce_lab(st.T, vecx(x, 1ULL << o), lab); }
        st.kd[x] = nullspace35(w, 35, st.K[x]);
    }
}
// candidate-pair groups: stream of u64 words: header (ba | bb<<8 | d<<16 | xa<<24 | xb<<32), then d x (Ua0 Ua1 Va0 Va1)
static int CAP = 6;
static long g_capskip = 0; // groups dropped by the cap (stat)
static int emit_groups(const BState* S, int a, int xa, int bb, int xb, u64* out) {
    u64 I[40]; int d = intersect35(S[a].K[xa], S[a].kd[xa], S[bb].K[xb], S[bb].kd[xb], I);
    if (d > CAP) { __atomic_fetch_add(&g_capskip, 1, __ATOMIC_RELAXED); return 0; }
    if (d == 0) return 0;
    out[0] = (u64)a | ((u64)bb << 8) | ((u64)d << 16) | ((u64)xa << 24) | ((u64)xb << 32);
    int w = 1;
    for (int j = 0; j < d; j++) {
        u128 lu = 0, lv = 0;
        u128 ru = reduce_lab(S[a].T, vecx(xa, I[j]), lu); u128 rv = reduce_lab(S[bb].T, vecx(xb, I[j]), lv);
        if (ru || rv) { fprintf(stderr, "express failed\n"); exit(2); }
        out[w++] = (u64)lu; out[w++] = (u64)(lu >> 64); out[w++] = (u64)lv; out[w++] = (u64)(lv >> 64);
    }
    return w;
}
// all groups for key pairs with at least one key in block set 'mask' (bit i) and both keys ... see callers
static int emit_all(const BState* S, int want_mask, int skip_mask, u64* out) {
    int w = 0;
    for (int a = 0; a < 5; a++) for (int xa = 1; xa < 8; xa++) for (int b = a; b < 5; b++) for (int xb = (b == a ? xa + 1 : 1); xb < 8; xb++) {
        int inv = (1 << a) | (1 << b);
        if (!(inv & want_mask)) continue;
        if (inv & skip_mask) continue;
        w += emit_groups(S, a, xa, b, xb, out + w);
    }
    return w;
}

// ---------- CPU exact rank over GF(2^64) (pclmul) ----------
typedef u64 gf;
static inline gf gfmul(gf a, gf b) {
    __m128i x = _mm_set_epi64x(0, (long long)a), y = _mm_set_epi64x(0, (long long)b);
    __m128i p = _mm_clmulepi64_si128(x, y, 0x00); __m128i P = _mm_set_epi64x(0, 0x1B);
    __m128i hi = _mm_srli_si128(p, 8); __m128i r1 = _mm_clmulepi64_si128(hi, P, 0x00);
    __m128i hi2 = _mm_srli_si128(r1, 8); __m128i r2 = _mm_clmulepi64_si128(hi2, P, 0x00);
    return (gf)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(p, r1), r2));
}
static gf gfinv(gf a) { gf r = 1, s = a; for (int i = 1; i < 64; i++) { s = gfmul(s, s); r = gfmul(r, s); } return r; }
static int rank64(gf* M, int n) {
    int r = 0;
    for (int c = 0; c < n && r < n; c++) {
        int p = -1; for (int i = r; i < n; i++) if (M[(size_t)i * n + c]) { p = i; break; }
        if (p < 0) continue;
        if (p != r) for (int j = 0; j < n; j++) std::swap(M[(size_t)p * n + j], M[(size_t)r * n + j]);
        gf inv = gfinv(M[(size_t)r * n + c]); gf* rr = M + (size_t)r * n;
        for (int i = r + 1; i < n; i++) { gf* ri = M + (size_t)i * n; gf f = ri[c]; if (!f) continue; f = gfmul(f, inv); for (int j = c; j < n; j++) ri[j] ^= gfmul(f, rr[j]); }
        r++;
    }
    return r;
}
static inline u64 splitmix(u64 z) { z += 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
// expand groups into Y (n x n GF(2^64)); off[] = block offsets
static int cpu_nu(const u64* stream, int nw, const int* off, int n, u64 seed, int* npairs) {
    std::vector<gf> Y((size_t)n * n, 0); int w = 0, m = 0; int ai[128], bi[128];
    while (w < nw) {
        u64 h = stream[w++]; int a = h & 255, b = (h >> 8) & 255, d = (h >> 16) & 255;
        const u64* U = stream + w; w += 4 * d;
        for (int mask = 1; mask < (1 << d); mask++) {
            u128 u = 0, v = 0;
            for (int j = 0; j < d; j++) if (mask >> j & 1) { u ^= (u128)U[4 * j] | ((u128)U[4 * j + 1] << 64); v ^= (u128)U[4 * j + 2] | ((u128)U[4 * j + 3] << 64); }
            gf t = splitmix(seed * 0x1234567ULL + (u64)m * 7919ULL + 1); if (!t) t = 1; m++;
            int na = 0, nb = 0;
            for (int j = 0; j < 80; j++) { if ((u >> j) & 1) ai[na++] = off[a] + j; if ((v >> j) & 1) bi[nb++] = off[b] + j; }
            for (int p = 0; p < na; p++) for (int q = 0; q < nb; q++) { Y[(size_t)ai[p] * n + bi[q]] ^= t; Y[(size_t)bi[q] * n + ai[p]] ^= t; }
        }
    }
    if (npairs) *npairs = m;
    return rank64(Y.data(), n) / 2;
}

// ---------- GPU ----------
#define NT 512
__device__ __forceinline__ uint32_t gfmul32(uint32_t a, uint32_t b) {
    uint32_t r = 0;
#pragma unroll 8
    for (int i = 0; i < 32; i++) { r ^= (b & 1u) ? a : 0u; b >>= 1; a = (a << 1) ^ ((a >> 31) ? 0x8Du : 0u); }
    return r;
}
__device__ __forceinline__ u64 dsplitmix(u64 z) { z += 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
// build: one block per config; column-major M[j*n + i]
__global__ void build_kernel(uint32_t* mats, size_t stride, const u64* fixed, int nfixed, const u64* dyn, size_t dstride, const int* dcount,
                             const int* ns, const int* offs /* 5 per config */, u64 seed) {
    int cfg = blockIdx.x; uint32_t* M = mats + (size_t)cfg * stride; int n = ns[cfg]; const int* off = offs + 5 * cfg;
    int t = threadIdx.x;
    for (size_t e = t; e < (size_t)n * n; e += NT) M[e] = 0;
    __syncthreads();
    if (t >= n) return;
    // which block does row t belong to
    int myb = 4; for (int b = 0; b < 4; b++) if (t < off[b + 1]) { myb = b; break; }
    int lt = t - off[myb];
    for (int pass = 0; pass < 2; pass++) {
        const u64* st = pass ? dyn + (size_t)cfg * dstride : fixed; int nw = pass ? dcount[cfg] : nfixed; int w = 0; int gidx = pass ? (1 << 20) : 0;
        while (w < nw) {
            u64 h = st[w++]; int a = h & 255, b = (h >> 8) & 255, d = (h >> 16) & 255;
            const u64* U = st + w; w += 4 * d;
            if (a != myb && b != myb) { gidx += (1 << d) - 1; continue; }
            for (int mask = 1; mask < (1 << d); mask++, gidx++) {
                u64 u0 = 0, u1 = 0, v0 = 0, v1 = 0;
                for (int j = 0; j < d; j++) if (mask >> j & 1) { u0 ^= U[4 * j]; u1 ^= U[4 * j + 1]; v0 ^= U[4 * j + 2]; v1 ^= U[4 * j + 3]; }
                uint32_t tk = (uint32_t)dsplitmix(seed ^ ((u64)gidx * 0x9E3779B97F4A7C15ULL)); if (!tk) tk = 1;
                if (a == myb && ((lt < 64) ? (u0 >> lt & 1) : (u1 >> (lt - 64) & 1))) {
                    for (int q = 0; q < 64; q++) if (v0 >> q & 1) M[(size_t)(off[b] + q) * n + t] ^= tk;
                    for (int q = 0; q < 16; q++) if (v1 >> q & 1) M[(size_t)(off[b] + 64 + q) * n + t] ^= tk;
                }
                if (b == myb && ((lt < 64) ? (v0 >> lt & 1) : (v1 >> (lt - 64) & 1))) {
                    for (int q = 0; q < 64; q++) if (u0 >> q & 1) M[(size_t)(off[a] + q) * n + t] ^= tk;
                    for (int q = 0; q < 16; q++) if (u1 >> q & 1) M[(size_t)(off[a] + 64 + q) * n + t] ^= tk;
                }
            }
        }
    }
}
__global__ void rank_kernel(uint32_t* mats, size_t stride, const int* ns, int* ranks) {
    int cfg = blockIdx.x; uint32_t* M = mats + (size_t)cfg * stride; int n = ns[cfg]; int t = threadIdx.x;
    __shared__ int piv; int r = 0;
    for (int c = 0; c < n && r < n; c++) {
        if (t == 0) { int p = -1; const uint32_t* col = M + (size_t)c * n; for (int i = r; i < n; i++) if (col[i]) { p = i; break; } piv = p; }
        __syncthreads();
        int p = piv;
        if (p < 0) { __syncthreads(); continue; }
        if (p != r) { for (int j = c + t; j < n; j += NT) { uint32_t* cj = M + (size_t)j * n; uint32_t tmp = cj[p]; cj[p] = cj[r]; cj[r] = tmp; } }
        __syncthreads();
        uint32_t pv = M[(size_t)c * n + r];
        if (t > r && t < n) {
            uint32_t f = M[(size_t)c * n + t];
            if (f) {
                M[(size_t)c * n + t] = 0;
                for (int j = c + 1; j < n; j++) { uint32_t* cj = M + (size_t)j * n; cj[t] = gfmul32(pv, cj[t]) ^ gfmul32(f, cj[r]); }
            }
        }
        __syncthreads();
        r++;
    }
    if (t == 0) ranks[cfg] = r;
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(3); } } while (0)
struct Gpu {
    int B, nmax; size_t stride, dstride; uint32_t* mats; u64 *fixed, *dyn; int *dcount, *ns, *offs, *ranks;
    u64* h_dyn; int *h_dcount, *h_ns, *h_offs, *h_ranks;
    void init(int B_, int nmax_, size_t dwords, int nfixed_max) {
        B = B_; nmax = nmax_; stride = (size_t)nmax * nmax; dstride = dwords;
        CK(cudaMalloc(&mats, stride * B * 4)); CK(cudaMalloc(&fixed, (nfixed_max + 1) * 8)); CK(cudaMalloc(&dyn, dstride * B * 8));
        CK(cudaMalloc(&dcount, B * 4)); CK(cudaMalloc(&ns, B * 4)); CK(cudaMalloc(&offs, B * 5 * 4)); CK(cudaMalloc(&ranks, B * 4));
        CK(cudaMallocHost(&h_dyn, dstride * B * 8)); CK(cudaMallocHost(&h_dcount, B * 4)); CK(cudaMallocHost(&h_ns, B * 4)); CK(cudaMallocHost(&h_offs, B * 5 * 4)); CK(cudaMallocHost(&h_ranks, B * 4));
    }
    void set_fixed(const u64* f, int nf) { if (nf) CK(cudaMemcpy(fixed, f, nf * 8, cudaMemcpyHostToDevice)); }
    void run(int nb, int nfixed, u64 seed) {
        CK(cudaMemcpy(dyn, h_dyn, dstride * nb * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dcount, h_dcount, nb * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ns, h_ns, nb * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(offs, h_offs, nb * 5 * 4, cudaMemcpyHostToDevice));
        build_kernel<<<nb, NT>>>(mats, stride, fixed, nfixed, dyn, dstride, dcount, ns, offs, seed); CK(cudaGetLastError());
        rank_kernel<<<nb, NT>>>(mats, stride, ns, ranks); CK(cudaGetLastError());
        CK(cudaMemcpy(h_ranks, ranks, nb * 4, cudaMemcpyDeviceToHost));
    }
};

// ---------- config helpers ----------
struct Config { int nj[5]; u128 J[5][8]; };
static void parse_config(const char* line, Config& c) {
    // format: "hex,hex;hex,hex;;;" (5 groups separated by ';', vectors by ',')
    for (int i = 0; i < 5; i++) c.nj[i] = 0;
    int i = 0; const char* p = line;
    while (*p && i < 5) {
        if (*p == ';') { i++; p++; continue; }
        if (*p == ',' || *p == ' ') { p++; continue; }
        if (*p == '\n') break;
        c.J[i][c.nj[i]++] = parsehex(p); while (*p && *p != ',' && *p != ';' && *p != '\n') p++;
    }
}
static void full_state(const Inst& I, const Config& c, BState* S, int* off, int& n) {
    n = 0; for (int i = 0; i < 5; i++) { build_block(I.B[i], c.J[i], c.nj[i], S[i]); off[i] = n; n += S[i].dim; }
}
static const int DW = 6000; // words per config (dynamic stream)


// ---- scan one slot: block bi, junk = others + v for all v in C_bi (canonical mod span(others)); returns nu per canonical c ----
struct ScanRes { std::vector<uint32_t> c; std::vector<int> nu; };
static void scan_slot(const Inst& I, const Config& cfg, int bi, int tslot, Gpu& G, ScanRes& res, u64 seed, bool verbose) {
    const Block& b = I.B[bi];
    // others
    u128 oth[8]; int no = 0; for (int j = 0; j < cfg.nj[bi]; j++) if (j != tslot) oth[no++] = cfg.J[bi][j];
    std::vector<u128> othr; { Tab T = b.RT; for (int j = 0; j < no; j++) { u128 l = 0; u128 r = reduce_lab(T, oth[j], l); if (r) { othr.push_back(r); insert_lab(T, r, 0); } } }
    // state of the other blocks
    BState S0[5]; int off0[5], n0; full_state(I, cfg, S0, off0, n0);
    std::vector<u64> fixedst(40000); int nfixed = emit_all(S0, 31, 1 << bi, fixedst.data());
    G.set_fixed(fixedst.data(), nfixed);
    // candidates: v in C_bi reduced mod R and mod span(others): canonical = fully reduced by the others' pivots (so each coset once), nonzero
    Tab OT; OT.clear(); for (u128 r : othr) insert_lab(OT, r, 0);
    std::vector<uint32_t> cands; std::vector<u128> cv; u64 ncomb = 1ULL << b.nc;
    for (u64 cc = 1; cc < ncomb; cc++) {
        u128 v = 0; for (int j = 0; j < b.nc; j++) if (cc >> j & 1) v ^= b.C[j];
        u128 l = 0; u128 r = reduce_lab(OT, v, l); if (!r) continue;
        if (r != v) continue;  // keep only the canonical representative of the coset (fully reduced form)
        cands.push_back((uint32_t)cc); cv.push_back(v);
    }
    int NC = cands.size(); res.c = cands; res.nu.assign(NC, 0);
    double t0 = omp_get_wtime();
    for (int base = 0; base < NC; base += G.B) {
        int nb = std::min(G.B, NC - base);
#pragma omp parallel for schedule(dynamic, 16) num_threads(6)
        for (int q = 0; q < nb; q++) {
            BState S[5]; for (int i = 0; i < 5; i++) if (i != bi) S[i] = S0[i];
            u128 J2[8]; int nj = 0; for (int j = 0; j < no; j++) J2[nj++] = oth[j]; J2[nj++] = cv[base + q];
            build_block(b, J2, nj, S[bi]);
            int off[5], n = 0; for (int i = 0; i < 5; i++) { off[i] = n; n += S[i].dim; }
            int nw = emit_all(S, 1 << bi, 0, G.h_dyn + (size_t)q * G.dstride);
            if (nw > (int)G.dstride) { fprintf(stderr, "DW overflow %d\n", nw); exit(4); }
            G.h_dcount[q] = nw; G.h_ns[q] = n; for (int i = 0; i < 5; i++) G.h_offs[5 * q + i] = off[i];
        }
        G.run(nb, nfixed, seed);
        for (int q = 0; q < nb; q++) res.nu[base + q] = G.h_ranks[q] / 2;
    }
    if (verbose) fprintf(stderr, "  scan block %d slot %d: %d candidates, %.1fs\n", bi, tslot, NC, omp_get_wtime() - t0);
}
static std::string cfg_str(const Config& c) { std::string s; for (int i = 0; i < 5; i++) { for (int j = 0; j < c.nj[i]; j++) { if (j) s += ","; s += hex128(c.J[i][j]); } if (i < 4) s += ";"; } return s; }
static int cpu_eval(const Inst& I, const Config& c, int* nout) { BState S[5]; int off[5], n; full_state(I, c, S, off, n); std::vector<u64> st(40000); int nw = emit_all(S, 31, 0, st.data()); int m; int nu = cpu_nu(st.data(), nw, off, n, 3, &m); if (nout) *nout = n; return nu; }

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: census inst mode ...\n"); return 1; }
    Inst I; load_inst(argv[1], I); std::string mode = argv[2];
    if (getenv("CAPD")) CAP = atoi(getenv("CAPD"));
    if (mode == "eval") {
        FILE* f = fopen(argv[3], "r"); char line[8192];
        while (fgets(line, sizeof line, f)) {
            if (line[0] == '#' || line[0] == '\n') continue;
            Config c; parse_config(line, c); BState S[5]; int off[5], n; full_state(I, c, S, off, n);
            std::vector<u64> st(40000); int nw = emit_all(S, 31, 0, st.data()); int m;
            int nu = cpu_nu(st.data(), nw, off, n, 0, &m);
            printf("nu=%d n=%d N=%d m=%d dims=%d,%d,%d,%d,%d\n", nu, n, n - nu, m, S[0].dim, S[1].dim, S[2].dim, S[3].dim, S[4].dim);
            if (getenv("DBG")) { for (int i = 0; i < 5; i++) { printf("  K dims block %d:", i); for (int x = 1; x < 8; x++) printf(" %d", S[i].kd[x]); printf("\n"); } }
        }
        return 0;
    }
    if (mode == "census") {
        int bi = atoi(argv[3]), tt = atoi(argv[4]); const char* outfn = argc > 5 ? argv[5] : "census_out.txt";
        Block& b = I.B[bi]; u128 jo = tt == 0 ? b.J[0] : tt == 1 ? b.J[1] : (b.J[0] ^ b.J[1]);
        // deployed config
        Config dep; for (int i = 0; i < 5; i++) { dep.nj[i] = I.B[i].nj; for (int j = 0; j < dep.nj[i]; j++) dep.J[i][j] = I.B[i].J[j]; }
        BState S0[5]; int off0[5], n0; full_state(I, dep, S0, off0, n0);
        std::vector<u64> fixedst(40000); int nfixed = emit_all(S0, 31, 1 << bi, fixedst.data());
        { int m; int nu = cpu_nu(fixedst.data(), 0, off0, n0, 0, &m); (void)nu; }
        // candidate list: all v in C_i, v != jo, canonical v < v^jo
        std::vector<uint32_t> cands;
        u64 ncomb = 1ULL << b.nc;
        for (u64 cc = 1; cc < ncomb; cc++) {
            u128 v = 0; for (int j = 0; j < b.nc; j++) if (cc >> j & 1) v ^= b.C[j];
            if (v == jo) continue; if ((v ^ jo) < v) continue; cands.push_back((uint32_t)cc);
        }
        int NC = cands.size(); fprintf(stderr, "block %d t %d: %d configs, nfixed words %d\n", bi, tt, NC, nfixed);
        Gpu G; const int B = 2048; G.init(B, 416, DW, nfixed); G.set_fixed(fixedst.data(), nfixed);
        std::vector<int> hist(200, 0); std::vector<std::pair<int, uint32_t>> good;
        FILE* fo = fopen(outfn, "w");
        double t0 = omp_get_wtime();
        for (int base = 0; base < NC; base += B) {
            int nb = std::min(B, NC - base);
#pragma omp parallel for schedule(dynamic, 16) num_threads(6)
            for (int q = 0; q < nb; q++) {
                u128 v = 0; uint32_t cc = cands[base + q]; for (int j = 0; j < b.nc; j++) if (cc >> j & 1) v ^= b.C[j];
                BState S[5]; for (int i = 0; i < 5; i++) if (i != bi) S[i] = S0[i];
                u128 J2[2] = { jo, v }; build_block(b, J2, 2, S[bi]);
                int off[5], n = 0; for (int i = 0; i < 5; i++) { off[i] = n; n += S[i].dim; }
                int nw = emit_all(S, 1 << bi, 0, G.h_dyn + (size_t)q * DW);
                if (nw > DW) { fprintf(stderr, "DW overflow %d\n", nw); exit(4); }
                G.h_dcount[q] = nw; G.h_ns[q] = n; for (int i = 0; i < 5; i++) G.h_offs[5 * q + i] = off[i];
            }
            G.run(nb, nfixed, 12345);
            for (int q = 0; q < nb; q++) { int nu = G.h_ranks[q] / 2; hist[nu]++; if (nu >= 186) { good.push_back({nu, cands[base + q]}); fprintf(fo, "%d %u\n", nu, cands[base + q]); fflush(fo); } }
            if ((base / B) % 10 == 0) { fprintf(stderr, "  %d/%d  %.0fs  best so far: ", base + nb, NC, omp_get_wtime() - t0); for (int z = 199; z >= 0; z--) if (hist[z]) { fprintf(stderr, "nu=%d x%d ", z, hist[z]); if (z < 186) break; } fprintf(stderr, "\n"); }
        }
        fprintf(fo, "# hist:"); for (int z = 0; z < 200; z++) if (hist[z]) fprintf(fo, " %d:%d", z, hist[z]); fprintf(fo, "\n");
        // CPU re-verify all good with GF(2^64)
        for (auto& g : good) {
            u128 v = 0; for (int j = 0; j < b.nc; j++) if (g.second >> j & 1) v ^= b.C[j];
            Config c = dep; c.nj[bi] = 2; c.J[bi][0] = jo; c.J[bi][1] = v; BState S[5]; int off[5], n; full_state(I, c, S, off, n);
            std::vector<u64> st(40000); int nw = emit_all(S, 31, 0, st.data()); int m; int nu = cpu_nu(st.data(), nw, off, n, 7, &m);
            fprintf(fo, "# verify c=%u gpu_nu=%d cpu_nu=%d N=%d v=%s\n", g.second, g.first, nu, n - nu, hex128(v).c_str());
        }
        fclose(fo);
        printf("block %d t %d: %d configs in %.0fs; hist:", bi, tt, NC, omp_get_wtime() - t0); for (int z = 0; z < 200; z++) if (hist[z]) printf(" %d:%d", z, hist[z]); printf("\n");
        return 0;
    }


    if (mode == "scan") {
        // census inst scan <configfile (first line)> <i> <t> <out>: full single-slot scan of slot (i,t) of that config
        FILE* f = fopen(argv[3], "r"); char line[8192]; if (!fgets(line, sizeof line, f)) exit(5); fclose(f); Config c; parse_config(line, c);
        int bi = atoi(argv[4]), tt = atoi(argv[5]); Gpu G; G.init(2048, 416, DW, 40000);
        ScanRes r; scan_slot(I, c, bi, tt, G, r, 4242, true);
        int hist[200] = {0}; for (int q = 0; q < (int)r.nu.size(); q++) hist[r.nu[q]]++;
        FILE* fo = fopen(argv[6], "w"); fprintf(fo, "# config %s\n# slot %d.%d\n", cfg_str(c).c_str(), bi, tt);
        for (int q = 0; q < (int)r.nu.size(); q++) if (r.nu[q] >= 187) { u128 v = 0; for (int j = 0; j < I.B[bi].nc; j++) if (r.c[q] >> j & 1) v ^= I.B[bi].C[j]; fprintf(fo, "%d %u %s\n", r.nu[q], r.c[q], hex128(v).c_str()); }
        fprintf(fo, "# hist:"); for (int z = 0; z < 200; z++) if (hist[z]) fprintf(fo, " %d:%d", z, hist[z]); fprintf(fo, "\n"); fclose(fo);
        printf("scan %d.%d: %zu candidates; hist:", bi, tt, r.nu.size()); for (int z = 0; z < 200; z++) if (hist[z]) printf(" %d:%d", z, hist[z]); printf("\n");
        return 0;
    }
    if (mode == "ls") {
        // census inst ls <start: deployed|random|file> <dist e.g. 2,2,1,1,0> <seed> <sweeps> <outprefix>
        std::string start = argv[3]; int dist[5]; sscanf(argv[4], "%d,%d,%d,%d,%d", &dist[0], &dist[1], &dist[2], &dist[3], &dist[4]);
        u64 seed = atoll(argv[5]); int sweeps = atoi(argv[6]); std::string outp = argv[7];
        u64 rs = splitmix(seed + 99);
        Config c; for (int i = 0; i < 5; i++) c.nj[i] = 0;
        if (start == "deployed") { for (int i = 0; i < 5; i++) { for (int j = 0; j < I.B[i].nj && c.nj[i] < dist[i]; j++) c.J[i][c.nj[i]++] = I.B[i].J[j]; } }
        else if (start.rfind("file:", 0) == 0) { FILE* f = fopen(start.c_str() + 5, "r"); char line[8192]; if (!fgets(line, sizeof line, f)) exit(5); fclose(f); parse_config(line, c); }
        // fill remaining slots at random (independent)
        for (int i = 0; i < 5; i++) {
            while (c.nj[i] < dist[i]) {
                u128 v = 0; rs = splitmix(rs); for (int j = 0; j < I.B[i].nc; j++) if (rs >> j & 1) v ^= I.B[i].C[j];
                Tab T = I.B[i].RT; bool ok = true; for (int j = 0; j < c.nj[i]; j++) insert_lab(T, c.J[i][j], 0); u128 l = 0; if (!reduce_lab(T, v, l)) ok = false;
                if (ok && v) c.J[i][c.nj[i]++] = v;
            }
        }
        Gpu G; G.init(2048, 416, DW, 40000);
        int n; int cur = cpu_eval(I, c, &n); fprintf(stderr, "start nu=%d n=%d N=%d  %s\n", cur, n, n - cur, cfg_str(c).c_str());
        FILE* fo = fopen((outp + ".log").c_str(), "a"); fprintf(fo, "start nu=%d n=%d N=%d %s\n", cur, n, n - cur, cfg_str(c).c_str()); fflush(fo);
        int best = cur; Config bestc = c;
        for (int sw = 0; sw < sweeps; sw++) {
            bool improved = false;
            for (int i = 0; i < 5; i++) for (int t = 0; t < c.nj[i]; t++) {
                ScanRes r; scan_slot(I, c, i, t, G, r, 1000 + sw * 10 + i, false);
                int mx = 0, cnt = 0; for (int q = 0; q < (int)r.nu.size(); q++) { if (r.nu[q] > mx) { mx = r.nu[q]; cnt = 0; } if (r.nu[q] == mx) cnt++; }
                int hist[8] = {0}; for (int q = 0; q < (int)r.nu.size(); q++) { int d = mx - r.nu[q]; if (d < 8) hist[d]++; }
                // pick: a random one among the best (prefer moves that change the vector)
                rs = splitmix(rs); int pick = rs % cnt, seen = 0; uint32_t cc = 0;
                for (int q = 0; q < (int)r.nu.size(); q++) if (r.nu[q] == mx) { if (seen++ == pick) { cc = r.c[q]; break; } }
                u128 v = 0; for (int j = 0; j < I.B[i].nc; j++) if (cc >> j & 1) v ^= I.B[i].C[j];
                fprintf(fo, "sweep %d slot %d.%d: cur %d -> best %d (x%d; -1:%d -2:%d -3:%d) of %zu\n", sw, i, t, cur, mx, cnt, hist[1], hist[2], hist[3], r.nu.size()); fflush(fo);
                if (mx >= cur) { c.J[i][t] = v; if (mx > cur) improved = true; cur = mx; }
                if (cur > best) { best = cur; bestc = c; int n2; int chk = cpu_eval(I, bestc, &n2); fprintf(fo, "BEST nu=%d (cpu %d) n=%d N=%d %s\n", best, chk, n2, n2 - chk, cfg_str(bestc).c_str()); fflush(fo); }
            }
            fprintf(stderr, "sweep %d: cur nu=%d best %d\n", sw, cur, best);
            if (!improved && sw > 0) { fprintf(fo, "no improvement in sweep %d (plateau walk continues)\n", sw); fflush(fo); }
        }
        int n2; int chk = cpu_eval(I, bestc, &n2); fprintf(fo, "FINAL nu=%d (cpu %d) n=%d N=%d %s\n", best, chk, n2, n2 - chk, cfg_str(bestc).c_str()); fclose(fo);
        printf("FINAL nu=%d (cpu %d) n=%d N=%d\n", best, chk, n2, n2 - chk);
        return 0;
    }
    if (mode == "batch") {
        // file of configs; GPU nu for each (fixed stream empty, everything dynamic); prints one nu per line
        FILE* f = fopen(argv[3], "r"); char line[8192]; std::vector<Config> cfgs;
        while (fgets(line, sizeof line, f)) { if (line[0] == '#' || line[0] == '\n') continue; Config c; parse_config(line, c); cfgs.push_back(c); }
        fclose(f);
        Gpu G; const int B = 2048; G.init(B, 416, 12000, 1); int NC = cfgs.size();
        // override dstride for full streams
        for (int base = 0; base < NC; base += B) {
            int nb = std::min(B, NC - base);
#pragma omp parallel for schedule(dynamic, 8) num_threads(6)
            for (int q = 0; q < nb; q++) {
                BState S[5]; int off[5], n; full_state(I, cfgs[base + q], S, off, n);
                int nw = emit_all(S, 31, 0, G.h_dyn + (size_t)q * G.dstride);
                if (nw > (int)G.dstride) { fprintf(stderr, "DW overflow %d\n", nw); exit(4); }
                G.h_dcount[q] = nw; G.h_ns[q] = n; for (int i = 0; i < 5; i++) G.h_offs[5 * q + i] = off[i];
            }
            G.run(nb, 0, 777 + base);
            for (int q = 0; q < nb; q++) printf("%d %d\n", G.h_ranks[q] / 2, G.h_ns[q]);
            fflush(stdout);
        }
        return 0;
    }
#include "ga_mode.inc"
    fprintf(stderr, "unknown mode\n"); return 1;
}
