// common/gemm_data.h — alocação dos operandos em todos os formatos a partir
// dos MESMOS dados FP32 originais, referência FP64 e validação.
// Layout column-major: A(MxK) ld=M, B(KxN) ld=K, C(MxN) ld=M.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "matrix_utils.h"
#include "../src/kernels/sgemm_naive.cuh"

// Quantiza e transpõe de uma vez: AT(KxM, ld=K) = quant(A(MxK, ld=M))^T.
__global__ void k_f32_to_i8_T(const float *src, int8_t *dst, int M, int K,
                              float inv_scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;  // dim M
  int k = blockIdx.y * blockDim.y + threadIdx.y;  // dim K
  if (i >= M || k >= K) return;
  float q = rintf(src[i + (size_t)k * M] * inv_scale);
  q = fminf(fmaxf(q, -127.0f), 127.0f);
  dst[k + (size_t)i * K] = (int8_t)q;
}

struct GemmBuffers {
  int M = 0, N = 0, K = 0;
  // operandos
  float *A32 = nullptr, *B32 = nullptr;
  __half *A16 = nullptr, *B16 = nullptr;
  __nv_bfloat16 *Abf = nullptr, *Bbf = nullptr;
  int8_t *A8T = nullptr, *B8 = nullptr;
  // saídas
  float *C32 = nullptr, *Ctmp = nullptr;
  __half *C16 = nullptr;
  int32_t *C32i = nullptr;
  // referência FP64 (opcional)
  double *Aref = nullptr, *Bref = nullptr, *Cref = nullptr;
  bool hasRef = false;
  // escalas da quantização simétrica por tensor
  float scaleA = 1.f, scaleB = 1.f;
  // originais no host
  std::vector<float> hA, hB;
  std::vector<double> hCref;

  size_t sizeC() const { return (size_t)M * N; }

  void alloc(int m, int n, int k, uint64_t seed, bool with_ref) {
    M = m; N = n; K = k;
    size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
    hA = randomMatrixHost(nA, seed);
    hB = randomMatrixHost(nB, seed + 1);

    CUDA_CHECK(cudaMalloc(&A32, nA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B32, nB * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(A32, hA.data(), nA * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B32, hB.data(), nB * sizeof(float),
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&A16, nA * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&B16, nB * sizeof(__half)));
    convertF32toF16(A32, A16, nA);
    convertF32toF16(B32, B16, nB);

    CUDA_CHECK(cudaMalloc(&Abf, nA * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&Bbf, nB * sizeof(__nv_bfloat16)));
    convertF32toBF16(A32, Abf, nA);
    convertF32toBF16(B32, Bbf, nB);

    // INT8: escala simétrica por tensor, scale = max|x| / 127.
    scaleA = maxAbsHost(hA) / 127.0f;
    scaleB = maxAbsHost(hB) / 127.0f;
    CUDA_CHECK(cudaMalloc(&A8T, nA * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&B8, nB * sizeof(int8_t)));
    {
      dim3 bl(32, 8), gr((M + 31) / 32, (K + 7) / 8);
      k_f32_to_i8_T<<<gr, bl>>>(A32, A8T, M, K, 1.0f / scaleA);
      CUDA_CHECK(cudaGetLastError());
    }
    quantizeF32toI8(B32, B8, nB, scaleB);

    CUDA_CHECK(cudaMalloc(&C32, nC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&Ctmp, nC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&C16, nC * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&C32i, nC * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(C32, 0, nC * sizeof(float)));
    CUDA_CHECK(cudaMemset(C16, 0, nC * sizeof(__half)));
    CUDA_CHECK(cudaMemset(C32i, 0, nC * sizeof(int32_t)));
    CUDA_CHECK(cudaDeviceSynchronize());

    if (with_ref) buildReference();
  }

  // Referência: GEMM em FP64 na GPU a partir dos mesmos dados FP32.
  void buildReference() {
    size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
    CUDA_CHECK(cudaMalloc(&Aref, nA * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&Bref, nB * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&Cref, nC * sizeof(double)));
    convertF32toF64(A32, Aref, nA);
    convertF32toF64(B32, Bref, nB);
    launch_dgemm_ref(M, N, K, Aref, Bref, Cref);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    hCref.resize(nC);
    CUDA_CHECK(cudaMemcpy(hCref.data(), Cref, nC * sizeof(double),
                          cudaMemcpyDeviceToHost));
    hasRef = true;
  }

  std::vector<float> readC32() const {
    std::vector<float> h(sizeC());
    CUDA_CHECK(cudaMemcpy(h.data(), C32, sizeC() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return h;
  }
  std::vector<float> readC16asF32() {
    convertF16toF32(C16, Ctmp, sizeC());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h(sizeC());
    CUDA_CHECK(cudaMemcpy(h.data(), Ctmp, sizeC() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return h;
  }
  // Desquantiza: C_real ~= C_int32 * scaleA * scaleB
  std::vector<float> readC32iDequant() {
    dequantizeI32toF32(C32i, Ctmp, sizeC(), scaleA * scaleB);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h(sizeC());
    CUDA_CHECK(cudaMemcpy(h.data(), Ctmp, sizeC() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return h;
  }

  void freeAll() {
    for (void *p : {(void *)A32, (void *)B32, (void *)A16, (void *)B16,
                    (void *)Abf, (void *)Bbf, (void *)A8T, (void *)B8,
                    (void *)C32, (void *)Ctmp, (void *)C16, (void *)C32i,
                    (void *)Aref, (void *)Bref, (void *)Cref})
      if (p) CUDA_CHECK(cudaFree(p));
    A32 = B32 = C32 = Ctmp = nullptr; A16 = B16 = C16 = nullptr;
    Abf = Bbf = nullptr; A8T = B8 = nullptr; C32i = nullptr;
    Aref = Bref = Cref = nullptr; hasRef = false;
    hA.clear(); hB.clear(); hCref.clear();
  }
};

// Tolerâncias de validação por formato, no erro relativo de Frobenius.
// Derivadas do epsilon do formato vezes uma folga para o acúmulo em K.
inline double toleranceFor(const std::string &dtype_in,
                           const std::string &dtype_acc, int K) {
  double sq = std::sqrt((double)K);
  if (dtype_in == "fp32" && dtype_acc == "fp32") return 1e-5;
  if (dtype_in == "tf32") return 2e-3;
  if (dtype_in == "fp16" && dtype_acc == "fp32") return 5e-3;
  if (dtype_in == "fp16" && dtype_acc == "fp16") return 2e-3 * sq;  // cresce com K
  if (dtype_in == "bf16") return 4e-2;
  if (dtype_in == "int8") return 5e-2;
  if (dtype_in == "fp8") return 1e-1;
  return 1e-2;
}
