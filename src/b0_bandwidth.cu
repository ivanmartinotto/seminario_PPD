// b0_bandwidth.cu — banda de memória efetiva (base do roofline).
// 1) kernel de cópia vetorizado com float4 sobre buffer de 1 GiB
// 2) cudaMemcpy device-to-device
// GB/s contabiliza leitura + escrita (2 * bytes / tempo).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../common/check.h"
#include "../common/timer.h"

__global__ void copy_f4_kernel(const float4 *__restrict__ src,
                               float4 *__restrict__ dst, size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) dst[i] = src[i];
}

__global__ void read_f4_kernel(const float4 *__restrict__ src, float *out,
                               size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float4 acc = make_float4(0, 0, 0, 0);
  for (; i < n4; i += stride) {
    float4 v = src[i];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  if (acc.x == 1e30f) out[0] = acc.x + acc.y + acc.z + acc.w;  // anti-DCE
}

int main(int argc, char **argv) {
  int run_id = (argc > 1) ? std::atoi(argv[1]) : 0;
  const char *out = (argc > 2) ? argv[2] : "results/b0_bandwidth.csv";

  const size_t bytes = 1024ull * 1024ull * 1024ull;  // 1 GiB por buffer
  const size_t n4 = bytes / sizeof(float4);

  float4 *d_src = nullptr, *d_dst = nullptr;
  float *d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, bytes));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
  CUDA_CHECK(cudaMemset(d_src, 1, bytes));
  CUDA_CHECK(cudaMemset(d_dst, 0, bytes));

  int dev = 0; cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  int threads = 256;
  int blocks = p.multiProcessorCount * 32;  // grid-stride, ocupa toda a GPU
  double bw_theo = (p.memoryClockRate / 1e6) * 1e9 * 2.0 *
                   (p.memoryBusWidth / 8.0) / 1e9;

  bool exists = false;
  if (FILE *t = std::fopen(out, "r")) { exists = true; std::fclose(t); }
  FILE *f = std::fopen(out, "a");
  if (!f) { std::perror("fopen"); return 1; }
  if (!exists)
    std::fprintf(f, "bench,test,bytes_per_buffer,median_ms,min_ms,std_ms,"
                    "gbs_effective,gbs_theoretical,pct_of_theoretical,reps,"
                    "run_id\n");

  struct Case { const char *name; double traffic; std::function<void()> fn; };
  Case cases[] = {
      {"copy_float4", 2.0 * (double)bytes,
       [&] { copy_f4_kernel<<<blocks, threads>>>(d_src, d_dst, n4); }},
      {"read_only_float4", 1.0 * (double)bytes,
       [&] { read_f4_kernel<<<blocks, threads>>>(d_src, d_sink, n4); }},
      {"cudaMemcpyDtoD", 2.0 * (double)bytes,
       [&] { CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes,
                                        cudaMemcpyDeviceToDevice)); }},
  };

  // Valida a cópia antes de medir (um kernel rápido e errado nao vale nada).
  copy_f4_kernel<<<blocks, threads>>>(d_src, d_dst, n4);
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    std::vector<unsigned char> hs(4096), hd(4096);
    CUDA_CHECK(cudaMemcpy(hs.data(), d_src, hs.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hd.data(), d_dst, hd.size(), cudaMemcpyDeviceToHost));
    if (hs != hd) { std::fprintf(stderr, "B0: copia INVALIDA\n"); return 2; }
  }

  std::printf("%-18s %10s %10s %10s %12s %12s %7s\n", "teste", "mediana_ms",
              "min_ms", "std_ms", "GB/s_efet", "GB/s_teor", "%pico");
  for (auto &c : cases) {
    TimingStats st = timeKernel(c.fn, 5, 20, 1000.0);
    double gbs = c.traffic / (st.median_ms * 1e-3) / 1e9;
    std::printf("%-18s %10.3f %10.3f %10.3f %12.1f %12.1f %6.1f%%\n", c.name,
                st.median_ms, st.min_ms, st.std_ms, gbs, bw_theo,
                100.0 * gbs / bw_theo);
    std::fprintf(f, "b0,%s,%zu,%.6f,%.6f,%.6f,%.2f,%.2f,%.2f,%d,%d\n", c.name,
                 bytes, st.median_ms, st.min_ms, st.std_ms, gbs, bw_theo,
                 100.0 * gbs / bw_theo, st.reps, run_id);
  }
  std::fclose(f);
  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFree(d_sink));
  return 0;
}
