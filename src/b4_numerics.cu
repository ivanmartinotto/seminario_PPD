// b4_numerics.cu — B4: erro numérico por formato, crescimento do erro com K
// e demonstração de faixa dinâmica.
// Referência: GEMM em FP64 na GPU, a partir dos MESMOS dados FP32 originais.
// INT8: quantização simétrica por tensor (scale = max|x|/127), produto em
// INT8 com acumulação INT32 e desquantização por scale_A * scale_B.
// Layout column-major.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "../common/check.h"
#include "../common/cublas_variants.h"
#include "../common/gemm_data.h"
#include "../common/matrix_utils.h"
#include "../common/timer.h"
#include "kernels/wmma_naive.cuh"

// ------------------------------------------------ demonstração de faixa
static void rangeDemo(const char *path) {
  FILE *f = std::fopen(path, "w");
  if (!f) { std::perror("fopen"); return; }
  std::fprintf(f, "Demonstracao de faixa dinamica: FP16 vs BF16 vs FP32\n");
  std::fprintf(f, "(executado no host com os mesmos tipos do device)\n\n");

  std::fprintf(f, "-- limites dos formatos --\n");
  std::fprintf(f, "FP16  : max normal = 65504,       min normal = 6.104e-05,"
                  " min subnormal = 5.960e-08, eps = 9.766e-04 (10 bits de mantissa)\n");
  std::fprintf(f, "BF16  : max normal = 3.390e+38,   min normal = 1.175e-38,"
                  "                            eps = 7.812e-03 (7 bits de mantissa)\n");
  std::fprintf(f, "FP32  : max normal = 3.403e+38,   min normal = 1.175e-38,"
                  "                            eps = 1.192e-07 (23 bits de mantissa)\n\n");

  std::fprintf(f, "-- OVERFLOW: valores grandes --\n");
  std::fprintf(f, "%14s %18s %18s %18s\n", "x (FP32)", "FP16", "BF16", "FP16 inf?");
  for (double x : {1.0e4, 6.5504e4, 6.6e4, 1.0e5, 1.0e20, 3.0e38}) {
    __half h = __double2half(x);
    __nv_bfloat16 b = __float2bfloat16((float)x);
    float hf = __half2float(h), bf = __bfloat162float(b);
    std::fprintf(f, "%14.4g %18.6g %18.6g %18s\n", x, (double)hf, (double)bf,
                 std::isinf(hf) ? "SIM -> inf" : "nao");
  }

  std::fprintf(f, "\n-- UNDERFLOW: gradientes pequenos (motiva o loss scaling) --\n");
  std::fprintf(f, "%14s %18s %18s %18s\n", "x (FP32)", "FP16", "BF16",
               "FP16 virou 0?");
  for (double x : {1.0e-4, 1.0e-5, 6.0e-5, 1.0e-7, 5.0e-8, 1.0e-8, 1.0e-10}) {
    __half h = __double2half(x);
    __nv_bfloat16 b = __float2bfloat16((float)x);
    float hf = __half2float(h), bf = __bfloat162float(b);
    std::fprintf(f, "%14.4g %18.6g %18.6g %18s\n", x, (double)hf, (double)bf,
                 (hf == 0.0f) ? "SIM -> zero" : "nao");
  }

  std::fprintf(f, "\n-- LOSS SCALING: o mesmo gradiente 1e-8, escalado por 2^15 --\n");
  double gx = 1.0e-8, scale = 32768.0;
  __half g_direct = __double2half(gx);
  __half g_scaled = __double2half(gx * scale);
  std::fprintf(f, "sem escala : FP16(1e-8)            = %g  (perdido)\n",
               (double)__half2float(g_direct));
  std::fprintf(f, "com escala : FP16(1e-8 * 2^15)     = %g\n",
               (double)__half2float(g_scaled));
  std::fprintf(f, "desescalado: FP16(...)/2^15        = %g  (recuperado)\n",
               (double)__half2float(g_scaled) / scale);

  std::fprintf(f, "\n-- EPSILON: 1 + eps/2 nao muda o numero --\n");
  for (double e : {9.77e-4, 4.88e-4, 7.81e-3, 3.9e-3}) {
    __half h = __double2half(1.0 + e);
    __nv_bfloat16 b = __float2bfloat16((float)(1.0 + e));
    std::fprintf(f, "1 + %.3e -> FP16 = %.8f | BF16 = %.8f\n", e,
                 (double)__half2float(h), (double)__bfloat162float(b));
  }
  std::fclose(f);
  std::printf("escrito: %s\n", path);
}

int main(int argc, char **argv) {
  int run_id = (argc > 1) ? std::atoi(argv[1]) : 0;
  const char *out = (argc > 2) ? argv[2] : "results/b4_numerics.csv";

  rangeDemo("results/b4_range_demo.txt");

  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  bool exists = false;
  if (FILE *t = std::fopen(out, "r")) { exists = true; std::fclose(t); }
  FILE *f = std::fopen(out, "a");
  if (!exists) csvHeader(f);

  // ---------- parte 1: erro por formato em tamanho fixo ----------
  for (int Nsz : {1024, 4096}) {
    const int M = Nsz, N = Nsz, K = Nsz;
    std::printf("\n===== B4 parte 1: erro por formato, N = %d =====\n", Nsz);
    GemmBuffers g;
    g.alloc(M, N, K, 1234, true);
    CublasBuffers cb;
    cb.A32 = g.A32; cb.B32 = g.B32; cb.A16 = g.A16; cb.B16 = g.B16;
    cb.Abf = g.Abf; cb.Bbf = g.Bbf; cb.A8T = g.A8T; cb.B8 = g.B8;
    cb.C32 = g.C32; cb.C16 = g.C16; cb.C32i = g.C32i;

    std::printf("%-26s %6s %6s %14s %14s\n", "formato", "in", "acc",
                "max_abs_err", "rel_fro_err");
    auto report = [&](const char *name, const char *din, const char *dacc,
                      const std::vector<float> &c) {
      ErrorStats e = compareToReference(c, g.hCref);
      std::printf("%-26s %6s %6s %14.4e %14.4e\n", name, din, dacc,
                  e.max_abs_err, e.rel_fro_err);
      csvRow(f, "b4_formats", name, din, dacc, M, N, K, 0, 0, 0, 0,
             e.max_abs_err, e.rel_fro_err, run_id, 0, "");
    };

    for (CublasVariant v : {C1_FP32_PEDANTIC, C2_TF32, C3_FP16_ACC32,
                            C4_FP16_ACC16, C5_BF16_ACC32, C6_INT8_ACC32I}) {
      if (!variantSupportsShape(v, M, N, K)) continue;
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
      CUDA_CHECK(cudaMemset(g.C32i, 0, g.sizeC() * sizeof(int32_t)));
      runCublasVariant(h, v, M, N, K, cb);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> c = (v == C4_FP16_ACC16)   ? g.readC16asF32()
                             : (v == C6_INT8_ACC32I) ? g.readC32iDequant()
                                                     : g.readC32();
      report(variantName(v), variantDtypeIn(v), variantDtypeAcc(v), c);
    }
    // kernels próprios de Tensor Core
    CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
    launch_wmma_naive(M, N, K, 1.f, g.A16, g.B16, 0.f, g.C32);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("K3_wmma_naive", "fp16", "fp32", g.readC32());
    CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
    launch_wmma_naive_acc16(M, N, K, 1.f, g.A16, g.B16, 0.f, g.C16);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("K3h_wmma_naive_acc16", "fp16", "fp16", g.readC16asF32());
    g.freeAll();
  }

  // ---------- parte 2: crescimento do erro com K ----------
  std::printf("\n===== B4 parte 2: erro vs K (M=N=1024) =====\n");
  std::printf("%8s %-26s %6s %6s %14s %14s\n", "K", "formato", "in", "acc",
              "max_abs_err", "rel_fro_err");
  for (int K : {256, 1024, 4096, 16384, 65536}) {
    const int M = 1024, N = 1024;
    GemmBuffers g;
    g.alloc(M, N, K, 1234, true);
    CublasBuffers cb;
    cb.A16 = g.A16; cb.B16 = g.B16; cb.Abf = g.Abf; cb.Bbf = g.Bbf;
    cb.A32 = g.A32; cb.B32 = g.B32; cb.A8T = g.A8T; cb.B8 = g.B8;
    cb.C32 = g.C32; cb.C16 = g.C16; cb.C32i = g.C32i;

    struct Case { CublasVariant v; };
    for (CublasVariant v : {C3_FP16_ACC32, C4_FP16_ACC16, C5_BF16_ACC32,
                            C2_TF32, C6_INT8_ACC32I}) {
      if (!variantSupportsShape(v, M, N, K)) continue;
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
      CUDA_CHECK(cudaMemset(g.C32i, 0, g.sizeC() * sizeof(int32_t)));
      runCublasVariant(h, v, M, N, K, cb);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> c = (v == C4_FP16_ACC16)   ? g.readC16asF32()
                             : (v == C6_INT8_ACC32I) ? g.readC32iDequant()
                                                     : g.readC32();
      ErrorStats e = compareToReference(c, g.hCref);
      std::printf("%8d %-26s %6s %6s %14.4e %14.4e\n", K, variantName(v),
                  variantDtypeIn(v), variantDtypeAcc(v), e.max_abs_err,
                  e.rel_fro_err);
      csvRow(f, "b4_error_vs_k", variantName(v), variantDtypeIn(v),
             variantDtypeAcc(v), M, N, K, 0, 0, 0, 0, e.max_abs_err,
             e.rel_fro_err, run_id, 0, "");
    }
    // K3h: acumulador FP16 escrito à mão (o pior caso didático)
    CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
    launch_wmma_naive_acc16(M, N, K, 1.f, g.A16, g.B16, 0.f, g.C16);
    CUDA_CHECK(cudaDeviceSynchronize());
    {
      ErrorStats e = compareToReference(g.readC16asF32(), g.hCref);
      std::printf("%8d %-26s %6s %6s %14.4e %14.4e\n", K,
                  "K3h_wmma_naive_acc16", "fp16", "fp16", e.max_abs_err,
                  e.rel_fro_err);
      csvRow(f, "b4_error_vs_k", "K3h_wmma_naive_acc16", "fp16", "fp16", M, N,
             K, 0, 0, 0, 0, e.max_abs_err, e.rel_fro_err, run_id, 0, "");
    }
    g.freeAll();
  }

  std::fclose(f);
  CUBLAS_CHECK(cublasDestroy(h));
  std::printf("\nB4 concluido -> %s\n", out);
  return 0;
}
