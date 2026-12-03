// K3 — wmma_naive: um tile 16x16 de C por warp, no estilo do post da NVIDIA
// "Programming Tensor Cores in CUDA 9". Entrada FP16, acumulador FP32.
// Layout column-major: A(MxK) ld=M, B(KxN) ld=K, C(MxN) ld=M.
#pragma once
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

#define WM 16  // forma do fragment: 16x16x16 (a única com half na Ada/WMMA)
#define WN 16
#define WK 16

// ---- INÍCIO DO TRECHO PARA SLIDE (K3) -------------------------------------
__global__ void wmma_naive_kernel(int M, int N, int K, float alpha,
                                  const __half *A, const __half *B, float beta,
                                  float *C) {
  // Um warp por tile 16x16 de C. 32 threads cooperam em cada mma_sync.
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

  // fragment<papel, M, N, K, tipo, layout>: o mapeamento elemento<->thread
  // é opaco; só a forma e o layout importam para o programador.
  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::col_major> a_frag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.0f);

  // Laço em K de 16 em 16, lendo A e B direto da memória GLOBAL (o "ingênuo":
  // nenhum reuso em shared memory, cada warp relê as mesmas linhas/colunas).
  for (int k = 0; k < K; k += WK) {
    int aRow = warpM * WM, aCol = k;   // tile de A
    int bRow = k, bCol = warpN * WN;   // tile de B
    if (aRow < M && bCol < N) {
      wmma::load_matrix_sync(a_frag, A + aRow + (size_t)aCol * M, M);
      wmma::load_matrix_sync(b_frag, B + bRow + (size_t)bCol * K, K);
      wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);  // D = A*B + C
    }
  }

  // C = alpha*acc + beta*C, lendo/escrevendo o tile de C como fragment.
  int cRow = warpM * WM, cCol = warpN * WN;
  if (cRow < M && cCol < N) {
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
    wmma::load_matrix_sync(c_frag, C + cRow + (size_t)cCol * M, M,
                           wmma::mem_col_major);
    for (int i = 0; i < c_frag.num_elements; ++i)
      c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
    wmma::store_matrix_sync(C + cRow + (size_t)cCol * M, c_frag, M,
                            wmma::mem_col_major);
  }
}
// ---- FIM DO TRECHO PARA SLIDE ---------------------------------------------

inline void launch_wmma_naive(int M, int N, int K, float alpha, const __half *A,
                              const __half *B, float beta, float *C) {
  dim3 block(128, 4);  // 4 warps em x * 4 em y = 16 warps por bloco
  dim3 grid((M + (WM * block.x / 32) - 1) / (WM * block.x / 32),
            (N + WN * block.y - 1) / (WN * block.y));
  wmma_naive_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}

// K3h — idêntico a K3, mas com o fragment acumulador em __half (B2).
// Mostra o preço numérico de acumular em FP16 (e o ganho de throughput).
__global__ void wmma_naive_acc16_kernel(int M, int N, int K, float alpha,
                                        const __half *A, const __half *B,
                                        float beta, __half *C) {
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = (blockIdx.y * blockDim.y + threadIdx.y);
  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::col_major> a_frag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, __half> acc_frag;
  wmma::fill_fragment(acc_frag, __float2half(0.0f));
  for (int k = 0; k < K; k += WK) {
    int aRow = warpM * WM, bCol = warpN * WN;
    if (aRow < M && bCol < N) {
      wmma::load_matrix_sync(a_frag, A + aRow + (size_t)k * M, M);
      wmma::load_matrix_sync(b_frag, B + k + (size_t)bCol * K, K);
      wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
  }
  int cRow = warpM * WM, cCol = warpN * WN;
  if (cRow < M && cCol < N) {
    __half a16 = __float2half(alpha);
    for (int i = 0; i < acc_frag.num_elements; ++i)
      acc_frag.x[i] = __hmul(a16, acc_frag.x[i]);  // beta = 0 neste benchmark
    wmma::store_matrix_sync(C + cRow + (size_t)cCol * M, acc_frag, M,
                            wmma::mem_col_major);
  }
}

inline void launch_wmma_naive_acc16(int M, int N, int K, float alpha,
                                    const __half *A, const __half *B,
                                    float beta, __half *C) {
  dim3 block(128, 4);
  dim3 grid((M + (WM * block.x / 32) - 1) / (WM * block.x / 32),
            (N + WN * block.y - 1) / (WN * block.y));
  wmma_naive_acc16_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}
