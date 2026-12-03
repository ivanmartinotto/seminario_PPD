// common/cublas_variants.h — variantes C1..C6 do cuBLAS via cublasGemmEx.
// Layout column-major: A(MxK) ld=M, B(KxN) ld=K, C(MxN) ld=M.
// Exceção: INT8 (C6) e FP8 (C7) exigem layout "TN", ou seja A guardada
// transposta (K x M, ld=K) e chamada com transa = CUBLAS_OP_T. O resultado
// matemático é o mesmo C = A*B.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "check.h"

enum CublasVariant { C1_FP32_PEDANTIC, C2_TF32, C3_FP16_ACC32, C4_FP16_ACC16,
                     C5_BF16_ACC32, C6_INT8_ACC32I };

struct CublasBuffers {
  const float *A32 = nullptr, *B32 = nullptr;
  const __half *A16 = nullptr, *B16 = nullptr;
  const __nv_bfloat16 *Abf = nullptr, *Bbf = nullptr;
  const int8_t *A8T = nullptr, *B8 = nullptr;  // A8T: A transposta (K x M)
  float *C32 = nullptr;
  __half *C16 = nullptr;
  int32_t *C32i = nullptr;
};

inline const char *variantName(CublasVariant v) {
  switch (v) {
  case C1_FP32_PEDANTIC: return "C1_cublas_fp32_pedantic";
  case C2_TF32:          return "C2_cublas_tf32";
  case C3_FP16_ACC32:    return "C3_cublas_fp16_acc32";
  case C4_FP16_ACC16:    return "C4_cublas_fp16_acc16";
  case C5_BF16_ACC32:    return "C5_cublas_bf16_acc32";
  case C6_INT8_ACC32I:   return "C6_cublas_int8_acc32i";
  }
  return "?";
}
inline const char *variantDtypeIn(CublasVariant v) {
  switch (v) {
  case C1_FP32_PEDANTIC: return "fp32";
  case C2_TF32:          return "tf32";
  case C3_FP16_ACC32:
  case C4_FP16_ACC16:    return "fp16";
  case C5_BF16_ACC32:    return "bf16";
  case C6_INT8_ACC32I:   return "int8";
  }
  return "?";
}
inline const char *variantDtypeAcc(CublasVariant v) {
  switch (v) {
  case C4_FP16_ACC16:  return "fp16";
  case C6_INT8_ACC32I: return "int32";
  default:             return "fp32";
  }
}

// INT8 no cublasGemmEx exige k e lda múltiplos de 4 (caminho IMMA).
inline bool variantSupportsShape(CublasVariant v, int M, int N, int K) {
  if (v == C6_INT8_ACC32I) return (M % 4 == 0) && (K % 4 == 0) && (N % 4 == 0);
  return true;
}

// Enfileira UMA chamada da variante no stream corrente (sem sincronizar).
inline void runCublasVariant(cublasHandle_t h, CublasVariant v, int M, int N,
                             int K, const CublasBuffers &b) {
  switch (v) {
  case C1_FP32_PEDANTIC: {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A32, CUDA_R_32F, M, b.B32, CUDA_R_32F, K, &beta,
                              b.C32, CUDA_R_32F, M,
                              CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    break;
  }
  case C2_TF32: {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A32, CUDA_R_32F, M, b.B32, CUDA_R_32F, K, &beta,
                              b.C32, CUDA_R_32F, M,
                              CUBLAS_COMPUTE_32F_FAST_TF32,
                              CUBLAS_GEMM_DEFAULT));
    break;
  }
  case C3_FP16_ACC32: {
    float alpha = 1.0f, beta = 0.0f;
    // ---- TRECHO PARA SLIDE (C3): FP16 de entrada, acumulação em FP32 ----
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A16, CUDA_R_16F, M,   // A em FP16, ld = M
                              b.B16, CUDA_R_16F, K,   // B em FP16, ld = K
                              &beta,
                              b.C32, CUDA_R_32F, M,   // C em FP32, ld = M
                              CUBLAS_COMPUTE_32F,     // acumula em FP32
                              CUBLAS_GEMM_DEFAULT));
    // ---------------------------------------------------------------------
    break;
  }
  case C4_FP16_ACC16: {
    __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A16, CUDA_R_16F, M, b.B16, CUDA_R_16F, K, &beta,
                              b.C16, CUDA_R_16F, M, CUBLAS_COMPUTE_16F,
                              CUBLAS_GEMM_DEFAULT));
    break;
  }
  case C5_BF16_ACC32: {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.Abf, CUDA_R_16BF, M, b.Bbf, CUDA_R_16BF, K,
                              &beta, b.C32, CUDA_R_32F, M, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT));
    break;
  }
  case C6_INT8_ACC32I: {
    int32_t alpha = 1, beta = 0;
    // Layout TN: A8T guarda A^T (K x M, ld = K); op_T recupera A (M x K).
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A8T, CUDA_R_8I, K, b.B8, CUDA_R_8I, K, &beta,
                              b.C32i, CUDA_R_32I, M, CUBLAS_COMPUTE_32I,
                              CUBLAS_GEMM_DEFAULT));
    break;
  }
  }
}
