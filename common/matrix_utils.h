// common/matrix_utils.h — geração de dados, conversões de precisão e comparação.
// LAYOUT: column-major em tudo. A(M x K) com ld=M, B(K x N) com ld=K,
// C(M x N) com ld=M. Índice: A[i + j*ldA].
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "check.h"

// ---------------------------------------------------------------- host init
// Valores uniformes em [-1, 1] com semente fixa (reprodutibilidade).
inline std::vector<float> randomMatrixHost(size_t n, uint64_t seed) {
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = dist(gen);
  return v;
}

// ------------------------------------------------- conversões no device
// Todas as conversões partem SEMPRE dos mesmos dados FP32 originais, para que
// a comparação entre formatos seja justa (seção 4 da spec).

__global__ void k_f32_to_f16(const float *src, __half *dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void k_f32_to_bf16(const float *src, __nv_bfloat16 *dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}
__global__ void k_f32_to_f64(const float *src, double *dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (double)src[i];
}
__global__ void k_f16_to_f32(const __half *src, float *dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_f64_to_f32(const double *src, float *dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (float)src[i];
}
// Quantização simétrica por tensor: q = round(x / scale), scale = max|x|/127.
__global__ void k_f32_to_i8(const float *src, int8_t *dst, size_t n,
                            float inv_scale) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    float q = rintf(src[i] * inv_scale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    dst[i] = (int8_t)q;
  }
}
// Desquantiza INT32 -> FP32 aplicando scale_A * scale_B.
__global__ void k_i32_to_f32(const int32_t *src, float *dst, size_t n,
                             float scale) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (float)src[i] * scale;
}

#define CONV_LAUNCH(kernel, ...)                                               \
  do {                                                                         \
    size_t _n = (n);                                                           \
    int _t = 256;                                                              \
    size_t _b = (_n + _t - 1) / _t;                                            \
    kernel<<<(unsigned)_b, _t>>>(__VA_ARGS__);                                 \
    CUDA_CHECK(cudaGetLastError());                                            \
  } while (0)

inline void convertF32toF16(const float *src, __half *dst, size_t n) {
  CONV_LAUNCH(k_f32_to_f16, src, dst, n);
}
inline void convertF32toBF16(const float *src, __nv_bfloat16 *dst, size_t n) {
  CONV_LAUNCH(k_f32_to_bf16, src, dst, n);
}
inline void convertF32toF64(const float *src, double *dst, size_t n) {
  CONV_LAUNCH(k_f32_to_f64, src, dst, n);
}
inline void convertF16toF32(const __half *src, float *dst, size_t n) {
  CONV_LAUNCH(k_f16_to_f32, src, dst, n);
}
inline void convertF64toF32(const double *src, float *dst, size_t n) {
  CONV_LAUNCH(k_f64_to_f32, src, dst, n);
}
inline void quantizeF32toI8(const float *src, int8_t *dst, size_t n,
                            float scale) {
  CONV_LAUNCH(k_f32_to_i8, src, dst, n, 1.0f / scale);
}
inline void dequantizeI32toF32(const int32_t *src, float *dst, size_t n,
                               float scale) {
  CONV_LAUNCH(k_i32_to_f32, src, dst, n, scale);
}
#undef CONV_LAUNCH

// ------------------------------------------------------------- comparação
struct ErrorStats {
  double max_abs_err = 0.0;   // max |c - ref|
  double rel_fro_err = 0.0;   // ||C - Cref||_F / ||Cref||_F
};

// Compara no host, com a referência em FP64 (ver B4).
inline ErrorStats compareToReference(const std::vector<float> &c,
                                     const std::vector<double> &ref) {
  ErrorStats e;
  double num = 0.0, den = 0.0;
  size_t n = c.size() < ref.size() ? c.size() : ref.size();
  for (size_t i = 0; i < n; ++i) {
    double d = (double)c[i] - ref[i];
    double ad = std::fabs(d);
    if (ad > e.max_abs_err) e.max_abs_err = ad;
    num += d * d;
    den += ref[i] * ref[i];
  }
  e.rel_fro_err = (den > 0.0) ? std::sqrt(num) / std::sqrt(den) : 0.0;
  return e;
}

// max|x| de um vetor host (para a escala da quantização INT8).
inline float maxAbsHost(const std::vector<float> &v) {
  float m = 0.f;
  for (float x : v) {
    float a = std::fabs(x);
    if (a > m) m = a;
  }
  return m;
}

// ------------------------------------------------------------------ CSV
// Linha única do CSV, no formato mínimo exigido pela spec (seção 4).
inline void csvHeader(FILE *f) {
  std::fprintf(f, "bench,kernel,dtype_in,dtype_acc,M,N,K,median_ms,min_ms,"
                  "std_ms,tflops,max_abs_err,rel_fro_err,run_id,reps,notes\n");
}

inline void csvRow(FILE *f, const char *bench, const char *kernel,
                   const char *dtype_in, const char *dtype_acc, int M, int N,
                   int K, double median_ms, double min_ms, double std_ms,
                   double tflops_v, double max_abs_err, double rel_fro_err,
                   int run_id, int reps, const char *notes) {
  std::fprintf(f, "%s,%s,%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.4f,%.6e,%.6e,%d,%d,%s\n",
               bench, kernel, dtype_in, dtype_acc, M, N, K, median_ms, min_ms,
               std_ms, tflops_v, max_abs_err, rel_fro_err, run_id, reps,
               notes ? notes : "");
  std::fflush(f);
}
