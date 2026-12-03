// b3_shapes.cu — B3: sensibilidade do cuBLAS ao formato da matriz
// ("regra dos múltiplos de 8" da era Volta).
// Mede C3 (fp16/acc32) e C1 (fp32 pedantic) nas formas pedidas pela spec.
// O NOME do kernel escolhido pelo cuBLAS é obtido por fora, com nsys/ncu
// (scripts/b3_kernel_names.sh), e combinado no RESULTS.md.
// Uso: b3_shapes <run_id> [csv] [filtro: "MxNxK"]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/check.h"
#include "../common/cublas_variants.h"
#include "../common/gemm_data.h"
#include "../common/matrix_utils.h"
#include "../common/timer.h"

struct Shape { int M, N, K; const char *group; };

int main(int argc, char **argv) {
  int run_id = (argc > 1) ? std::atoi(argv[1]) : 0;
  const char *out = (argc > 2) ? argv[2] : "results/b3_shapes.csv";
  const char *only = (argc > 3) ? argv[3] : nullptr;  // "4096x4096x4097"

  std::vector<Shape> shapes;
  for (int n : {4088, 4095, 4096, 4097, 4100, 4104})
    shapes.push_back({n, n, n, "quadrado"});
  for (int k : {4095, 4096, 4097}) shapes.push_back({4096, 4096, k, "so_K"});

  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  bool exists = false;
  if (FILE *t = std::fopen(out, "r")) { exists = true; std::fclose(t); }
  FILE *f = std::fopen(out, "a");
  if (!exists) csvHeader(f);

  std::printf("%-10s %6s %6s %6s %-22s %10s %9s %9s %12s\n", "grupo", "M", "N",
              "K", "kernel", "mediana_ms", "min_ms", "TFLOPS", "rel_fro_err");
  for (const Shape &s : shapes) {
    if (only) {
      char buf[64];
      std::snprintf(buf, sizeof buf, "%dx%dx%d", s.M, s.N, s.K);
      if (std::strcmp(buf, only) != 0) continue;
    }
    GemmBuffers g;
    // Referência FP64 nestes tamanhos custa ~3 s por forma; vale a validação.
    g.alloc(s.M, s.N, s.K, 1234, true);
    CublasBuffers cb;
    cb.A32 = g.A32; cb.B32 = g.B32; cb.A16 = g.A16; cb.B16 = g.B16;
    cb.C32 = g.C32;

    for (CublasVariant v : {C3_FP16_ACC32, C1_FP32_PEDANTIC}) {
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      auto fn = [&] { runCublasVariant(h, v, s.M, s.N, s.K, cb); };
      fn();
      CUDA_CHECK(cudaDeviceSynchronize());
      ErrorStats err = compareToReference(g.readC32(), g.hCref);
      double tol = toleranceFor(variantDtypeIn(v), variantDtypeAcc(v), s.K);
      if (!(err.rel_fro_err <= tol)) {
        std::fprintf(stderr, "FALHA DE VALIDACAO %s %dx%dx%d: %.3e > %.3e\n",
                     variantName(v), s.M, s.N, s.K, err.rel_fro_err, tol);
        return 3;
      }
      TimingStats st = timeKernel(fn);
      double tf = tflops(gemmFlops(s.M, s.N, s.K), st.median_ms);
      std::printf("%-10s %6d %6d %6d %-22s %10.3f %9.3f %9.2f %12.3e\n",
                  s.group, s.M, s.N, s.K, variantName(v), st.median_ms,
                  st.min_ms, tf, err.rel_fro_err);
      csvRow(f, "b3", variantName(v), variantDtypeIn(v), variantDtypeAcc(v),
             s.M, s.N, s.K, st.median_ms, st.min_ms, st.std_ms, tf,
             err.max_abs_err, err.rel_fro_err, run_id, st.reps, s.group);
    }
    g.freeAll();
  }
  std::fclose(f);
  CUBLAS_CHECK(cublasDestroy(h));
  std::printf("\nB3 concluido -> %s\n", out);
  return 0;
}
