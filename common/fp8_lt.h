// common/fp8_lt.h — C7 (stretch goal): GEMM em FP8 E4M3 via cuBLASLt.
// Requisitos do cuBLASLt para FP8 em sm_89 (Ada), CUDA >= 12.1:
//   * layout TN: A guardada como A^T (K x M, ld = K) e op_T; B (K x N) e op_N;
//   * ponteiros de escala em FP32 no device para A e B;
//   * leading dimensions alinhadas a 16 bytes.
// Quantização: simétrica por tensor, scale = max|x| / 448 (max do E4M3).
// A escala é reaplicada pelo próprio cuBLASLt (A_SCALE_POINTER/B_SCALE_POINTER),
// então D sai já em FP32 na faixa original.
// Toda falha é registrada (nao aborta): FP8 pode nao estar disponivel.
#pragma once

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <string>

#include "check.h"

__global__ void k_f32_to_fp8e4m3(const float *src, __nv_fp8_e4m3 *dst, size_t n,
                                 float inv_scale) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __nv_fp8_e4m3(src[i] * inv_scale);
}
// AT(KxM, ld=K) = quant(A(MxK, ld=M))^T
__global__ void k_f32_to_fp8e4m3_T(const float *src, __nv_fp8_e4m3 *dst, int M,
                                   int K, float inv_scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || k >= K) return;
  dst[k + (size_t)i * K] = __nv_fp8_e4m3(src[i + (size_t)k * M] * inv_scale);
}

struct Fp8Gemm {
  static constexpr float kE4M3Max = 448.0f;

  cublasLtHandle_t lt = nullptr;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t ldA = nullptr, ldB = nullptr, ldC = nullptr, ldD = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
  void *workspace = nullptr;
  size_t ws_bytes = 32ull << 20;

  __nv_fp8_e4m3 *A8T = nullptr, *B8 = nullptr;
  float *dScaleA = nullptr, *dScaleB = nullptr;
  float *D = nullptr;
  int M = 0, N = 0, K = 0;
  bool ok = false;
  std::string err;

  // Prepara tudo a partir dos operandos FP32 no device. Retorna false e
  // preenche `err` se o FP8 nao for suportado nesta combinacao.
  bool init(int m, int n, int k, const float *A32, const float *B32,
            float maxAbsA, float maxAbsB) {
    M = m; N = n; K = k;
    float sA = maxAbsA / kE4M3Max, sB = maxAbsB / kE4M3Max;

    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
      err = "cublasLtCreate falhou"; return false;
    }
    CUDA_CHECK(cudaMalloc(&A8T, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&B8, (size_t)K * N));
    CUDA_CHECK(cudaMalloc(&D, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dScaleA, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dScaleB, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dScaleA, &sA, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dScaleB, &sB, sizeof(float), cudaMemcpyHostToDevice));
    {
      dim3 bl(32, 8), gr((M + 31) / 32, (K + 7) / 8);
      k_f32_to_fp8e4m3_T<<<gr, bl>>>(A32, A8T, M, K, 1.0f / sA);
      CUDA_CHECK(cudaGetLastError());
      size_t nB = (size_t)K * N;
      k_f32_to_fp8e4m3<<<(unsigned)((nB + 255) / 256), 256>>>(B32, B8, nB,
                                                              1.0f / sB);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    cublasStatus_t s;
    s = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (s != CUBLAS_STATUS_SUCCESS) { err = "MatmulDescCreate"; return false; }
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                   &dScaleA, sizeof(dScaleA));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                   &dScaleB, sizeof(dScaleB));

    // A^T: K x M (ld=K); B: K x N (ld=K); C=D: M x N (ld=M)
    if (cublasLtMatrixLayoutCreate(&ldA, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&ldB, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&ldC, CUDA_R_32F, M, N, M) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&ldD, CUDA_R_32F, M, N, M) != CUBLAS_STATUS_SUCCESS) {
      err = "MatrixLayoutCreate"; return false;
    }

    CUDA_CHECK(cudaMalloc(&workspace, ws_bytes));
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    int found = 0;
    s = cublasLtMatmulAlgoGetHeuristic(lt, op, ldA, ldB, ldC, ldD, pref, 1,
                                       &heur, &found);
    if (s != CUBLAS_STATUS_SUCCESS || found == 0) {
      err = "AlgoGetHeuristic: nenhum algoritmo FP8 para esta forma (status " +
            std::to_string((int)s) + ", found=" + std::to_string(found) + ")";
      return false;
    }
    ok = true;
    return true;
  }

  cublasStatus_t run() {
    float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(lt, op, &alpha, A8T, ldA, B8, ldB, &beta, D, ldC, D,
                          ldD, &heur.algo, workspace, ws_bytes, 0);
  }

  void destroy() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (ldA) cublasLtMatrixLayoutDestroy(ldA);
    if (ldB) cublasLtMatrixLayoutDestroy(ldB);
    if (ldC) cublasLtMatrixLayoutDestroy(ldC);
    if (ldD) cublasLtMatrixLayoutDestroy(ldD);
    if (op) cublasLtMatmulDescDestroy(op);
    if (lt) cublasLtDestroy(lt);
    for (void *p : {(void *)A8T, (void *)B8, (void *)D, (void *)dScaleA,
                    (void *)dScaleB, workspace})
      if (p) cudaFree(p);
    lt = nullptr; op = nullptr; pref = nullptr;
    ldA = ldB = ldC = ldD = nullptr;
    A8T = nullptr; B8 = nullptr; D = nullptr;
    dScaleA = dScaleB = nullptr; workspace = nullptr; ok = false;
  }
};
