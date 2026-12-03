// K1 — sgemm_naive: uma thread por elemento de C, FP32, sem shared memory.
// Layout column-major: A(MxK) ld=M, B(KxN) ld=K, C(MxN) ld=M.
// Cada thread lê K elementos de A e K de B da memória global: intensidade
// aritmética ~1 FLOP/byte, logo limitado por banda/latência.
#pragma once
#include <cuda_runtime.h>

__global__ void sgemm_naive_kernel(int M, int N, int K, float alpha,
                                   const float *__restrict__ A,
                                   const float *__restrict__ B, float beta,
                                   float *__restrict__ C) {
  int row = blockIdx.x * blockDim.x + threadIdx.x; // i (dim M)
  int col = blockIdx.y * blockDim.y + threadIdx.y; // j (dim N)
  if (row >= M || col >= N) return;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k)
    acc += A[row + (size_t)k * M] * B[k + (size_t)col * K];
  C[row + (size_t)col * M] = alpha * acc + beta * C[row + (size_t)col * M];
}

inline void launch_sgemm_naive(int M, int N, int K, float alpha, const float *A,
                               const float *B, float beta, float *C) {
  dim3 block(16, 16);
  dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
  sgemm_naive_kernel<<<grid, block>>>(M, N, K, alpha, A, B, beta, C);
}

// Referência numérica do projeto (B4): o mesmo kernel ingênuo em double.
// Lento de propósito — só precisa estar certo.
__global__ void dgemm_ref_kernel(int M, int N, int K,
                                 const double *__restrict__ A,
                                 const double *__restrict__ B,
                                 double *__restrict__ C) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  double acc = 0.0;
  for (int k = 0; k < K; ++k)
    acc += A[row + (size_t)k * M] * B[k + (size_t)col * K];
  C[row + (size_t)col * M] = acc;
}

inline void launch_dgemm_ref(int M, int N, int K, const double *A,
                             const double *B, double *C) {
  dim3 block(16, 16);
  dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
  dgemm_ref_kernel<<<grid, block>>>(M, N, K, A, B, C);
}
