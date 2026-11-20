// gpf.cuh -- GPU exact plane finder: all a in GF(2)^N with rank(b->a^b mod U) < rank(b->a^b mod S)
// tables Hs/Hu: D x WD u64 (canonical reductions of unit vectors). Thread = chunk of CHK a's (Gray code).
#include <cuda_runtime.h>
#define CHK 256
__constant__ short cPI[32 * 32];
__device__ int d_cnt; __device__ unsigned d_list[1 << 16];
__device__ __forceinline__ int drank(uint64_t (*vs)[WD], int m) {
  uint64_t bs[24][WD]; int pv[24]; int r = 0;
  for (int j = 0; j < m; j++) {
    uint64_t v[WD]; for (int i = 0; i < WD; i++) v[i] = vs[j][i];
    for (int t = 0; t < r; t++) if ((v[pv[t] >> 6] >> (pv[t] & 63)) & 1) for (int i = 0; i < WD; i++) v[i] ^= bs[t][i];
    int lo = -1; for (int i = 0; i < WD; i++) if (v[i]) { lo = i * 64 + __ffsll(v[i]) - 1; break; }
    if (lo >= 0) { pv[r] = lo; for (int i = 0; i < WD; i++) bs[r][i] = v[i]; r++; }
  }
  return r;
}
__global__ void kpf(const uint64_t *gHs, const uint64_t *gHu, int Nn, int Dd, unsigned total) {
  extern __shared__ uint64_t sh[]; uint64_t *Hs = sh, *Hu = sh + Dd * WD;
  for (int i = threadIdx.x; i < Dd * WD; i += blockDim.x) { Hs[i] = gHs[i]; Hu[i] = gHu[i]; }
  __syncthreads();
  unsigned ch = blockIdx.x * blockDim.x + threadIdx.x; unsigned base = ch * CHK; if (base >= total) return;
  uint64_t vs[24][WD], vu[24][WD]; unsigned a = base ^ (base >> 1);
  for (int j = 0; j < Nn; j++) { for (int w = 0; w < WD; w++) { vs[j][w] = 0; vu[j][w] = 0; }
    for (int i = 0; i < Nn; i++) if (i != j && ((a >> i) & 1)) { int p = cPI[i * 32 + j]; for (int w = 0; w < WD; w++) { vs[j][w] ^= Hs[p * WD + w]; vu[j][w] ^= Hu[p * WD + w]; } } }
  unsigned cnt = (total < CHK) ? total : CHK;
  for (unsigned t = 0; t < cnt; t++) {
    if (t) { int bt = __ffs(base + t) - 1; a ^= 1u << bt; for (int j = 0; j < Nn; j++) if (j != bt) { int p = cPI[bt * 32 + j]; for (int w = 0; w < WD; w++) { vs[j][w] ^= Hs[p * WD + w]; vu[j][w] ^= Hu[p * WD + w]; } } }
    if (!a) continue;
    int ru = drank(vu, Nn); if (ru == Nn - 1) continue;
    int rs = drank(vs, Nn);
    if (ru < rs) { int k = atomicAdd(&d_cnt, 1); if (k < (1 << 16)) d_list[k] = a; }
  }
}
static uint64_t *g_Hs, *g_Hu; static int g_init = 0;
// returns number of a's; fills as (up to cap)
static int gpu_planefind(const V *Hs, const V *Hu, uint32_t *as, int cap) {
  if (!g_init) { short pi[32 * 32]; for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) pi[i * 32 + j] = (i < N && j < N) ? PI[i][j] : -1;
    cudaMemcpyToSymbol(cPI, pi, sizeof pi); cudaMalloc(&g_Hs, D * WD * 8); cudaMalloc(&g_Hu, D * WD * 8); g_init = 1; }
  cudaMemcpy(g_Hs, Hs, D * WD * 8, cudaMemcpyHostToDevice); cudaMemcpy(g_Hu, Hu, D * WD * 8, cudaMemcpyHostToDevice);
  int z = 0; cudaMemcpyToSymbol(d_cnt, &z, sizeof z);
  unsigned total = 1u << N; unsigned nth = (total + CHK - 1) / CHK; int bs = 128; int nb = (nth + bs - 1) / bs;
  kpf<<<nb, bs, 2 * D * WD * 8>>>(g_Hs, g_Hu, N, D, total);
  cudaError_t e = cudaDeviceSynchronize(); if (e != cudaSuccess) { fprintf(stderr, "cuda %s\n", cudaGetErrorString(e)); exit(1); }
  int cnt; cudaMemcpyFromSymbol(&cnt, d_cnt, sizeof cnt);
  int m = cnt < cap ? cnt : cap; if (m > (1 << 16)) m = 1 << 16; cudaMemcpyFromSymbol(as, d_list, m * 4);
  return cnt;
}
