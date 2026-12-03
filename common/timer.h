// common/timer.h — cronometragem de kernels com cudaEvent + política de repetição.
// Metodologia (seção 4 da spec): 5 execuções de warm-up descartadas; >= 20
// repetições medidas, ou até acumular >= 1 s; reporta mediana, mínimo e desvio.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include <cstdlib>

#include "check.h"

// Overrides por variável de ambiente, para investigar a estabilidade das
// medições (ver secao "Limitacoes" do RESULTS.md):
//   BENCH_WARMUP, BENCH_MIN_REPS, BENCH_MIN_MS, BENCH_MAX_REPS
inline int envInt(const char *name, int dflt) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : dflt;
}
inline double envDouble(const char *name, double dflt) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::atof(v) : dflt;
}

struct TimingStats {
  double median_ms = 0.0;
  double min_ms = 0.0;
  double std_ms = 0.0;
  int reps = 0;
};

// Mede `fn` (que deve apenas enfileirar trabalho no stream default).
// warmup: execuções descartadas. min_reps: repetições mínimas medidas.
// min_total_ms: continua repetindo até somar esse tempo (teto em max_reps).
inline TimingStats timeKernel(const std::function<void()> &fn, int warmup = 5,
                              int min_reps = 20, double min_total_ms = 1000.0,
                              int max_reps = 2000) {
  warmup = envInt("BENCH_WARMUP", warmup);
  min_reps = envInt("BENCH_MIN_REPS", min_reps);
  min_total_ms = envDouble("BENCH_MIN_MS", min_total_ms);
  max_reps = envInt("BENCH_MAX_REPS", max_reps);

  cudaEvent_t beg, end;
  CUDA_CHECK(cudaEventCreate(&beg));
  CUDA_CHECK(cudaEventCreate(&end));

  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());

  std::vector<double> samples;
  double total = 0.0;
  while ((int)samples.size() < min_reps ||
         (total < min_total_ms && (int)samples.size() < max_reps)) {
    CUDA_CHECK(cudaEventRecord(beg));
    fn();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
    samples.push_back((double)ms);
    total += (double)ms;
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(beg));
  CUDA_CHECK(cudaEventDestroy(end));

  TimingStats st;
  st.reps = (int)samples.size();
  std::vector<double> s = samples;
  std::sort(s.begin(), s.end());
  size_t n = s.size();
  st.median_ms = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
  st.min_ms = s.front();
  double mean = 0.0;
  for (double v : s) mean += v;
  mean /= (double)n;
  double acc = 0.0;
  for (double v : s) acc += (v - mean) * (v - mean);
  st.std_ms = (n > 1) ? std::sqrt(acc / (double)(n - 1)) : 0.0;
  return st;
}

// FLOPs de um GEMM M x N x K (multiplicação + soma).
inline double gemmFlops(long long M, long long N, long long K) {
  return 2.0 * (double)M * (double)N * (double)K;
}

inline double tflops(double flops, double ms) {
  return (ms > 0.0) ? flops / (ms * 1e-3) / 1e12 : 0.0;
}
