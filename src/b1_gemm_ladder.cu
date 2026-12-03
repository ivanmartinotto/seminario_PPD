// b1_gemm_ladder.cu — B1: escada de GEMM (kernels próprios K1..K4 + cuBLAS C1..C6).
// Layout column-major em tudo. alpha = 1, beta = 0.
// Cada variante é VALIDADA antes de ser cronometrada (referência FP64 na GPU
// quando N <= 4096; para N = 8192 a referência é o resultado de C1 em FP32,
// registrado na coluna `notes`).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../common/check.h"
#include "../common/cublas_variants.h"
#include "../common/gemm_data.h"
#include "../common/fp8_lt.h"
#include "../common/timer.h"
#include "../common/matrix_utils.h"
#include "kernels/sgemm_naive.cuh"
#include "kernels/sgemm_tiled.cuh"
#include "kernels/wmma_naive.cuh"
#include "kernels/wmma_tiled.cuh"

struct Entry {
  const char *name;
  const char *dtype_in;
  const char *dtype_acc;
  std::function<void()> launch;            // enfileira uma execução
  std::function<std::vector<float>()> read; // lê C como FP32
  bool enabled;
};

int main(int argc, char **argv) {
  int run_id = (argc > 1) ? std::atoi(argv[1]) : 0;
  const char *out = (argc > 2) ? argv[2] : "results/b1_gemm.csv";
  const uint64_t seed = 1234;

  std::vector<int> sizes = {256, 512, 1024, 2048, 4096, 8192};
  if (argc > 3) {  // override: lista de N separada por vírgula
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
  if (!f) { std::perror("fopen"); return 1; }
  if (!exists) csvHeader(f);

  for (int Nsz : sizes) {
    const int M = Nsz, N = Nsz, K = Nsz;
    // B1_NO_FP64_REF=1: usa C1 (FP32) como referência em vez do GEMM FP64.
    // Necessário sob o Nsight Compute, que replica cada lançamento de kernel e
    // tornaria o kernel de referência em double proibitivamente lento.
    const bool with_ref = (Nsz <= 4096) && (std::getenv("B1_NO_FP64_REF") == nullptr);
    std::printf("\n########## N = %d (referencia: %s) ##########\n", Nsz,
                with_ref ? "FP64 na GPU" : "C1 FP32 (cuBLAS pedantic)");
    GemmBuffers g;
    g.alloc(M, N, K, seed, with_ref);

    CublasBuffers cb;
    cb.A32 = g.A32; cb.B32 = g.B32; cb.A16 = g.A16; cb.B16 = g.B16;
    cb.Abf = g.Abf; cb.Bbf = g.Bbf; cb.A8T = g.A8T; cb.B8 = g.B8;
    cb.C32 = g.C32; cb.C16 = g.C16; cb.C32i = g.C32i;

    std::vector<Entry> entries;
    auto addCublas = [&](CublasVariant v) {
      bool ok = variantSupportsShape(v, M, N, K);
      std::function<std::vector<float>()> rd;
      if (v == C4_FP16_ACC16)      rd = [&g] { return g.readC16asF32(); };
      else if (v == C6_INT8_ACC32I) rd = [&g] { return g.readC32iDequant(); };
      else                          rd = [&g] { return g.readC32(); };
      entries.push_back({variantName(v), variantDtypeIn(v), variantDtypeAcc(v),
                         [&h, v, M, N, K, &cb] {
                           runCublasVariant(h, v, M, N, K, cb);
                         },
                         rd, ok});
    };

    // Kernels próprios
    entries.push_back({"K1_sgemm_naive", "fp32", "fp32",
                       [&] { launch_sgemm_naive(M, N, K, 1.f, g.A32, g.B32,
                                                0.f, g.C32); },
                       [&g] { return g.readC32(); }, Nsz <= 4096});
    entries.push_back({"K2_sgemm_tiled", "fp32", "fp32",
                       [&] { launch_sgemm_tiled(M, N, K, 1.f, g.A32, g.B32,
                                                0.f, g.C32); },
                       [&g] { return g.readC32(); }, true});
    entries.push_back({"K3_wmma_naive", "fp16", "fp32",
                       [&] { launch_wmma_naive(M, N, K, 1.f, g.A16, g.B16,
                                               0.f, g.C32); },
                       [&g] { return g.readC32(); }, (M % 16 == 0) && (K % 16 == 0)});
    entries.push_back({"K3h_wmma_naive_acc16", "fp16", "fp16",
                       [&] { launch_wmma_naive_acc16(M, N, K, 1.f, g.A16, g.B16,
                                                     0.f, g.C16); },
                       [&g] { return g.readC16asF32(); },
                       (M % 16 == 0) && (K % 16 == 0)});
    entries.push_back({"K4_wmma_tiled", "fp16", "fp32",
                       [&] { launch_wmma_tiled(M, N, K, 1.f, g.A16, g.B16,
                                               0.f, g.C32); },
                       [&g] { return g.readC32(); },
                       wmma_tiled_supported(M, N, K)});
    // cuBLAS
    for (CublasVariant v : {C1_FP32_PEDANTIC, C2_TF32, C3_FP16_ACC32,
                            C4_FP16_ACC16, C5_BF16_ACC32, C6_INT8_ACC32I})
      addCublas(v);

    // Referência em double: FP64 da GPU, ou C1 quando N for grande demais.
    std::vector<double> ref;
    if (with_ref) {
      ref = g.hCref;
    } else {
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      runCublasVariant(h, C1_FP32_PEDANTIC, M, N, K, cb);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> c1 = g.readC32();
      ref.assign(c1.begin(), c1.end());
    }

    std::printf("%-24s %6s %6s %10s %9s %9s %9s %12s %12s\n", "kernel", "in",
                "acc", "mediana_ms", "min_ms", "std_ms", "TFLOPS",
                "max_abs_err", "rel_fro_err");
    for (auto &e : entries) {
      if (!e.enabled) {
        std::printf("%-24s %6s %6s  -- nao aplicavel nesta forma --\n", e.name,
                    e.dtype_in, e.dtype_acc);
        csvRow(f, "b1", e.name, e.dtype_in, e.dtype_acc, M, N, K, 0, 0, 0, 0,
               -1, -1, run_id, 0, "skipped_shape");
        continue;
      }
      // ---- validação ----
      CUDA_CHECK(cudaMemset(g.C32, 0, g.sizeC() * sizeof(float)));
      CUDA_CHECK(cudaMemset(g.C16, 0, g.sizeC() * sizeof(__half)));
      CUDA_CHECK(cudaMemset(g.C32i, 0, g.sizeC() * sizeof(int32_t)));
      e.launch();
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> c = e.read();
      ErrorStats err = compareToReference(c, ref);
      double tol = toleranceFor(e.dtype_in, e.dtype_acc, K);
      if (!(err.rel_fro_err <= tol)) {
        std::fprintf(stderr,
                     "\nFALHA DE VALIDACAO: %s N=%d rel_fro_err=%.3e > tol=%.3e\n",
                     e.name, Nsz, err.rel_fro_err, tol);
        std::fclose(f);
        return 3;
      }
      // ---- medição ----
      TimingStats st = timeKernel(e.launch, 5, 20, 1000.0);
      double tf = tflops(gemmFlops(M, N, K), st.median_ms);
      std::printf("%-24s %6s %6s %10.3f %9.3f %9.3f %9.2f %12.3e %12.3e\n",
                  e.name, e.dtype_in, e.dtype_acc, st.median_ms, st.min_ms,
                  st.std_ms, tf, err.max_abs_err, err.rel_fro_err);
      csvRow(f, "b1", e.name, e.dtype_in, e.dtype_acc, M, N, K, st.median_ms,
             st.min_ms, st.std_ms, tf, err.max_abs_err, err.rel_fro_err, run_id,
             st.reps, with_ref ? "ref=fp64" : "ref=c1_fp32");
    }

    // ---- C7: FP8 E4M3 via cuBLASLt (stretch goal; falha e registrada) ----
    {
      Fp8Gemm fp8;
      bool init_ok = fp8.init(M, N, K, g.A32, g.B32, maxAbsHost(g.hA),
                              maxAbsHost(g.hB));
      if (!init_ok) {
        std::printf("%-24s %6s %6s  -- indisponivel: %s --\n",
                    "C7_cublasLt_fp8_e4m3", "fp8", "fp32", fp8.err.c_str());
        csvRow(f, "b1", "C7_cublasLt_fp8_e4m3", "fp8", "fp32", M, N, K, 0, 0, 0,
               0, -1, -1, run_id, 0, ("fp8_indisponivel:" + fp8.err).c_str());
      } else {
        cublasStatus_t s7 = fp8.run();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (s7 != CUBLAS_STATUS_SUCCESS) {
          std::printf("%-24s %6s %6s  -- cublasLtMatmul falhou: %s --\n",
                      "C7_cublasLt_fp8_e4m3", "fp8", "fp32",
                      cublasStatusString(s7));
          csvRow(f, "b1", "C7_cublasLt_fp8_e4m3", "fp8", "fp32", M, N, K, 0, 0,
                 0, 0, -1, -1, run_id, 0,
                 (std::string("fp8_matmul_falhou:") + cublasStatusString(s7)).c_str());
        } else {
          std::vector<float> c(g.sizeC());
          CUDA_CHECK(cudaMemcpy(c.data(), fp8.D, c.size() * sizeof(float),
                                cudaMemcpyDeviceToHost));
          ErrorStats err = compareToReference(c, ref);
          double tol = toleranceFor("fp8", "fp32", K);
          const char *note = (err.rel_fro_err <= tol) ? "fp8_ok" : "fp8_fora_da_tolerancia";
          auto fn7 = [&fp8] { fp8.run(); };
          TimingStats st = timeKernel(fn7, 5, 20, 1000.0);
          double tf = tflops(gemmFlops(M, N, K), st.median_ms);
          std::printf("%-24s %6s %6s %10.3f %9.3f %9.3f %9.2f %12.3e %12.3e\n",
                      "C7_cublasLt_fp8_e4m3", "fp8", "fp32", st.median_ms,
                      st.min_ms, st.std_ms, tf, err.max_abs_err,
                      err.rel_fro_err);
          csvRow(f, "b1", "C7_cublasLt_fp8_e4m3", "fp8", "fp32", M, N, K,
                 st.median_ms, st.min_ms, st.std_ms, tf, err.max_abs_err,
                 err.rel_fro_err, run_id, st.reps, note);
        }
      }
      fp8.destroy();
    }

    g.freeAll();
  }

  std::fclose(f);
  CUBLAS_CHECK(cublasDestroy(h));
  std::printf("\nB1 concluido -> %s\n", out);
  return 0;
}
