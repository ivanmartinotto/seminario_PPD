// K4 — wmma_tiled: WMMA com tiling de bloco em shared memory e double
// buffering via cp.async (Ampere/Ada). Objetivo: mostrar o salto K3 -> K4.
//
// Hierarquia de tiles (layout column-major em tudo):
//   bloco  : 128(M) x 128(N) x 32(K)   -> 256 threads = 8 warps
//   warp   : 64(M) x 32(N)             -> 8 fragments 16x16 (4 em M, 2 em N)
//   fragment: 16x16x16, half in, float acc
//
// Shared memory (2 estágios = 32 KB):
//   As[st][lk*BM + li]  -> elemento (i,k) do tile, ldm = BM  (col_major)
//   Bs[st][lj*BK + lk]  -> elemento (k,j) do tile, ldm = BK  (col_major)
// Ambos os carregamentos são contíguos tanto na global quanto na shared, o
// que permite cp.async de 16 B por thread sem conflito de banco.
#pragma once
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

#define BM 128
#define BN 128
#define BK 32
#define T_WM 64  // tile do warp em M
#define T_WN 32  // tile do warp em N
#define NFM (T_WM / 16)  // 4 fragments em M
#define NFN (T_WN / 16)  // 2 fragments em N
#define K4_THREADS 256

// cp.async de 16 bytes global -> shared (sm_80+).
__device__ __forceinline__ void cp_async_16B(void *smem, const void *gmem) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(gmem));
}

__global__ __launch_bounds__(K4_THREADS) void wmma_tiled_kernel(
    int M, int N, int K, float alpha, const __half *__restrict__ A,
    const __half *__restrict__ B, float beta, float *__restrict__ C) {
  __shared__ __half As[2][BK * BM];
  __shared__ __half Bs[2][BN * BK];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int warpRow = warp / 4;  // 0..1  -> 2 warps cobrem os 128 de M
  const int warpCol = warp % 4;  // 0..3  -> 4 warps cobrem os 128 de N
  const int i0 = blockIdx.x * BM;
  const int j0 = blockIdx.y * BN;

  // Índices dos dois vetores de 16 B que cada thread carrega de A e de B.
  // A: 512 vetores (BK*BM/8); li_vec varia rápido -> contíguo em M.
  // B: 512 vetores (BN*BK/8); lk_vec varia rápido -> contíguo em K.
  const int a_v0 = tid, a_v1 = tid + K4_THREADS;
  const int b_v0 = tid, b_v1 = tid + K4_THREADS;

  auto load_stage = [&](int st, int k0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int v = r ? a_v1 : a_v0;
      int li = (v % (BM / 8)) * 8, lk = v / (BM / 8);
      cp_async_16B(&As[st][lk * BM + li],
                   A + (i0 + li) + (size_t)(k0 + lk) * M);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int v = r ? b_v1 : b_v0;
      int lk = (v % (BK / 8)) * 8, lj = v / (BK / 8);
      cp_async_16B(&Bs[st][lj * BK + lk],
                   B + (k0 + lk) + (size_t)(j0 + lj) * K);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NFM][NFN];
#pragma unroll
  for (int x = 0; x < NFM; ++x)
#pragma unroll
    for (int y = 0; y < NFN; ++y) wmma::fill_fragment(acc[x][y], 0.0f);

  int st = 0;
  load_stage(0, 0);

  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool hasNext = (k0 + BK) < K;
    if (hasNext) load_stage(st ^ 1, k0 + BK);
    // Espera o estágio atual: com prefetch pendente sobram 1 grupo, senão 0.
    if (hasNext)
      asm volatile("cp.async.wait_group 1;\n" ::);
    else
      asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> af[NFM];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[NFN];
#pragma unroll
      for (int x = 0; x < NFM; ++x)
        wmma::load_matrix_sync(af[x], &As[st][kk * BM + warpRow * T_WM + x * 16],
                               BM);
#pragma unroll
      for (int y = 0; y < NFN; ++y)
        wmma::load_matrix_sync(bf[y],
                               &Bs[st][(warpCol * T_WN + y * 16) * BK + kk], BK);
#pragma unroll
      for (int x = 0; x < NFM; ++x)
#pragma unroll
        for (int y = 0; y < NFN; ++y)
          wmma::mma_sync(acc[x][y], af[x], bf[y], acc[x][y]);
    }
    __syncthreads();
    st ^= 1;
  }

  // C = alpha*acc + beta*C, um fragment 16x16 por vez.
#pragma unroll
  for (int x = 0; x < NFM; ++x) {
#pragma unroll
    for (int y = 0; y < NFN; ++y) {
      float *cptr = C + (i0 + warpRow * T_WM + x * 16) +
                    (size_t)(j0 + warpCol * T_WN + y * 16) * M;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
      wmma::load_matrix_sync(cf, cptr, M, wmma::mem_col_major);
#pragma unroll
      for (int e = 0; e < cf.num_elements; ++e)
        cf.x[e] = alpha * acc[x][y].x[e] + beta * cf.x[e];
      wmma::store_matrix_sync(cptr, cf, M, wmma::mem_col_major);
    }
  }
}

// K4 exige tiles cheios (sem máscara de borda) e alinhamento de 16 B.
inline bool wmma_tiled_supported(int M, int N, int K) {
  return (M % BM == 0) && (N % BN == 0) && (K % BK == 0);
}

inline void launch_wmma_tiled(int M, int N, int K, float alpha, const __half *A,
                              const __half *B, float beta, float *C) {
  dim3 grid(M / BM, N / BN);
  wmma_tiled_kernel<<<grid, K4_THREADS>>>(M, N, K, alpha, A, B, beta, C);
}
