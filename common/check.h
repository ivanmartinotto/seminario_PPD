// common/check.h — macros de checagem de erro para CUDA, cuBLAS e cuBLASLt.
// Convenção global do projeto: TODAS as matrizes são column-major (compatível com cuBLAS).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[CUDA_CHECK] %s:%d: %s -> %s (%d)\n", __FILE__,    \
                   __LINE__, #expr, cudaGetErrorString(_e), (int)_e);          \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// Variante que não aborta: usada quando a falha é um resultado legítimo
// do experimento (ex.: OOM esperado, FP8 indisponível).
#define CUDA_TRY(expr) (expr)

static inline const char *cublasStatusString(cublasStatus_t s) {
  switch (s) {
  case CUBLAS_STATUS_SUCCESS:          return "CUBLAS_STATUS_SUCCESS";
  case CUBLAS_STATUS_NOT_INITIALIZED:  return "CUBLAS_STATUS_NOT_INITIALIZED";
  case CUBLAS_STATUS_ALLOC_FAILED:     return "CUBLAS_STATUS_ALLOC_FAILED";
  case CUBLAS_STATUS_INVALID_VALUE:    return "CUBLAS_STATUS_INVALID_VALUE";
  case CUBLAS_STATUS_ARCH_MISMATCH:    return "CUBLAS_STATUS_ARCH_MISMATCH";
  case CUBLAS_STATUS_MAPPING_ERROR:    return "CUBLAS_STATUS_MAPPING_ERROR";
  case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
  case CUBLAS_STATUS_INTERNAL_ERROR:   return "CUBLAS_STATUS_INTERNAL_ERROR";
  case CUBLAS_STATUS_NOT_SUPPORTED:    return "CUBLAS_STATUS_NOT_SUPPORTED";
  case CUBLAS_STATUS_LICENSE_ERROR:    return "CUBLAS_STATUS_LICENSE_ERROR";
  default:                             return "CUBLAS_STATUS_UNKNOWN";
  }
}

#define CUBLAS_CHECK(expr)                                                     \
  do {                                                                         \
    cublasStatus_t _s = (expr);                                                \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                         \
      std::fprintf(stderr, "[CUBLAS_CHECK] %s:%d: %s -> %s (%d)\n", __FILE__,  \
                   __LINE__, #expr, cublasStatusString(_s), (int)_s);          \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// Para C7 (FP8) queremos registrar a falha, não abortar.
#define CUBLAS_SOFT(expr, okflag)                                              \
  do {                                                                         \
    cublasStatus_t _s = (expr);                                                \
    (okflag) = (_s == CUBLAS_STATUS_SUCCESS);                                  \
    if (!(okflag))                                                             \
      std::fprintf(stderr, "[CUBLAS_SOFT] %s:%d: %s -> %s (%d)\n", __FILE__,   \
                   __LINE__, #expr, cublasStatusString(_s), (int)_s);          \
  } while (0)
