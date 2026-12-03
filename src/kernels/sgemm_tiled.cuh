// K2 — sgemm_tiled: tiles 64x64 em shared memory + register blocking 4x4.
// Layout column-major. Bloco de 16x16 = 256 threads; cada thread calcula um
// sub-tile 4x4 de C, então o bloco cobre 64x64 elementos de C.
// Reuso: cada tile de A/B é lido uma vez da global e usado 64 vezes.
#pragma once
#include <cuda_runtime.h>

#define TS 64  // tile de C em M e N
#define TK 16  // profundidade do tile em K
#define TT 4   // elementos por thread em cada dimensão (4x4)

__global__ void sgemm_tiled_kernel(int M, int N, int K, float alpha,
                                   const float *__restrict__ A,
                                   const float *__restrict__ B, float beta,
                                   float *__restrict__ C) {
  __shared__ float As[TK][TS];  // As[k][i] — i contíguo (sem conflito de banco)
  __shared__ float Bs[TK][TS];  // Bs[k][j]

  const int tx = threadIdx.x;            // 0..15  -> i
  const int ty = threadIdx.y;            // 0..15  -> j
  const int tid = ty * blockDim.x + tx;  // 0..255
  const int i0 = blockIdx.x * TS;        // origem do tile em M
  const int j0 = blockIdx.y * TS;        // origem do tile em N

  float acc[TT][TT] = {};

  for (int k0 = 0; k0 < K; k0 += TK) {
    // Carregamento cooperativo: 256 threads x 4 itens = TK*TS = 1024 elementos.
    for (int t = 0; t < (TK * TS) / 256; ++t) {
      int idx = tid + t * 256;
      int li = idx % TS;  // posição dentro do tile (M ou N)
      int lk = idx / TS;  // posição dentro do tile em K
      int ga = i0 + li, gk = k0 + lk;
      As[lk][li] = (ga < M && gk < K) ? A[ga + (size_t)gk * M] : 0.0f;
      int gb = j0 + li;
      Bs[lk][li] = (gb < N && gk < K) ? B[gk + (size_t)gb * K] : 0.0f;
    }
    __syncthreads();

    // Produto externo acumulado nos registradores.
    for (int kk = 0; kk < TK; ++kk) {
      float a[TT], b[TT];
      for (int x = 0; x < TT; ++x) a[x] = As[kk][tx * TT + x];
      for (int y = 0; y < TT; ++y) b[y] = Bs[kk][ty * TT + y];
      for (int x = 0; x < TT; ++x)
        for (int y = 0; y < TT; ++y) acc[x][y] += a[x] * b[y];
    }
    __syncthreads();
  }

  for (int x = 0; x < TT; ++x) {
    int gi = i0 + tx * TT + x;
    if (gi >= M) continue;
    for (int y = 0; y < TT; ++y) {
      int gj = j0 + ty * TT + y;
      if (gj >= N) continue;
      size_t o = gi + (size_t)gj * M;
      C[o] = alpha * acc[x][y] + beta * C[o];
    }
  }
}

inline void launch_sgemm_tiled(int M, int N, int K, float alpha, const float *A,
                               const float *B, float beta, float *C) {
  dim3 block(TS / TT, TS / TT);  // 16 x 16 = 256 threads
  dim3 grid((M + TS - 1) / TS, (N + TS - 1) / TS);
  sgemm_tiled_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}
