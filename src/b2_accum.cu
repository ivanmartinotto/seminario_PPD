// b2_accum.cu — B2: acumulação FP16 vs FP32 nos Tensor Cores.
// Hipótese a verificar: numa GeForce (Ada), acumular em FP32 tem METADE do
// throughput de acumular em FP16 (512 vs 1024 FLOPs/clock/SM).
// Mede C3 (fp16/acc32), C4 (fp16/acc16), K3 e K3h e grava a razão.
// Layout column-major.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/check.h"
#include "../common/cublas_variants.h"
#include "../common/gemm_data.h"
#include "../common/matrix_utils.h"
#include "../common/timer.h"
#include "kernels/wmma_naive.cuh"

int main(int argc, char **argv) {
  int run_id = (argc > 1) ? std::atoi(argv[1]) : 0;
  const char *out = (argc > 2) ? argv[2] : "results/b2_accum.csv";
  std::vector<int> sizes = {512, 1024, 2048, 4096, 8192};
  if (argc > 3) {
    sizes.clear();
    char *s = strdup(argv[3]);
    for (char *t = strtok(s, ","); t; t = strtok(nullptr, ","))
      sizes.push_back(std::atoi(t));
    free(s);
  }

  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  bool exists = false;
  if (FILE *t = std::fopen(out, "r")) { exists = true; std::fclose(t); }
  FILE *f = std::fopen(out, "a");
  if (!exists)
    std::fprintf(f, "bench,N,tflops_cublas_acc32,tflops_cublas_acc16,"
                    "ratio_acc16_over_acc32,tflops_wmma_acc32,"
                    "tflops_wmma_acc16,ratio_wmma,rel_err_acc32,rel_err_acc16,"
                    "run_id\n");

  std::printf("%6s %12s %12s %8s %12s %12s %8s\n", "N", "C3_acc32", "C4_acc16",
              "razao", "K3_acc32", "K3h_acc16", "razao");
  for (int Nsz : sizes) {
    const int M = Nsz, N = Nsz, K = Nsz;
    GemmBuffers g;
    g.alloc(M, N, K, 1234, Nsz <= 4096);
    CublasBuffers cb;
    cb.A16 = g.A16; cb.B16 = g.B16; cb.C32 = g.C32; cb.C16 = g.C16;

    std::vector<double> ref;
    if (g.hasRef) ref = g.hCref;

    auto f_c3 = [&] { runCublasVariant(h, C3_FP16_ACC32, M, N, K, cb); };
    auto f_c4 = [&] { runCublasVariant(h, C4_FP16_ACC16, M, N, K, cb); };
    auto f_k3 = [&] { launch_wmma_naive(M, N, K, 1.f, g.A16, g.B16, 0.f, g.C32); };
    auto f_k3h = [&] { launch_wmma_naive_acc16(M, N, K, 1.f, g.A16, g.B16, 0.f, g.C16); };

    double e32 = -1, e16 = -1;
    if (g.hasRef) {
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      f_c3(); CUDA_CHECK(cudaDeviceSynchronize());
      e32 = compareToReference(g.readC32(), ref).rel_fro_err;
      CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
      f_c4(); CUDA_CHECK(cudaDeviceSynchronize());
      e16 = compareToReference(g.readC16asF32(), ref).rel_fro_err;
    }

    double flops = gemmFlops(M, N, K);
    TimingStats s3 = timeKernel(f_c3), s4 = timeKernel(f_c4);
    TimingStats sk3 = timeKernel(f_k3), sk3h = timeKernel(f_k3h);
    double t3 = tflops(flops, s3.median_ms), t4 = tflops(flops, s4.median_ms);
    double tk3 = tflops(flops, sk3.median_ms), tk3h = tflops(flops, sk3h.median_ms);

    std::printf("%6d %12.2f %12.2f %8.3f %12.2f %12.2f %8.3f\n", Nsz, t3, t4,
                t4 / t3, tk3, tk3h, tk3h / tk3);
    std::fprintf(f, "b2,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6e,%.6e,%d\n", Nsz,
                 t3, t4, t4 / t3, tk3, tk3h, tk3h / tk3, e32, e16, run_id);
    std::fflush(f);
    g.freeAll();
  }
  std::fclose(f);
  CUBLAS_CHECK(cublasDestroy(h));
  std::printf("\nB2 concluido -> %s\n", out);
  return 0;
}
