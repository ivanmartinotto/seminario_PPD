// device_info.cu — propriedades da GPU e picos teóricos derivados do clock.
// Fatores FLOPs/clock/SM da Ada Lovelace (GeForce, Tensor Core denso):
// ver tabela da seção 4 da spec / whitepaper NVIDIA Ada Lovelace GPU Architecture.
#include <cstdio>
#include "../common/check.h"

struct PeakFactor { const char *name; double flops_per_clk_per_sm; };

static const PeakFactor kPeaks[] = {
    {"FP32 CUDA cores (FMA)",        256.0},
    {"TF32 Tensor Core",             256.0},
    {"FP16/BF16 Tensor, acc FP32",   512.0},
    {"FP16 Tensor, acc FP16",       1024.0},
    {"FP8 Tensor, acc FP32",        1024.0},
    {"INT8 Tensor, acc INT32 (OPS)", 2048.0},
};

int main() {
  int n = 0;
  CUDA_CHECK(cudaGetDeviceCount(&n));
  std::printf("cudaGetDeviceCount = %d\n", n);
  int rt = 0, drv = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  std::printf("CUDA runtime = %d.%d   driver = %d.%d\n", rt / 1000,
              (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);

  for (int d = 0; d < n; ++d) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, d));
    double clk_ghz = p.clockRate / 1e6;        // clockRate em kHz
    double mclk_ghz = p.memoryClockRate / 1e6; // idem
    double bw = mclk_ghz * 1e9 * 2.0 * (p.memoryBusWidth / 8.0) / 1e9;

    std::printf("\n=== GPU %d: %s ===\n", d, p.name);
    std::printf("compute capability      : %d.%d\n", p.major, p.minor);
    std::printf("multiProcessorCount     : %d\n", p.multiProcessorCount);
    std::printf("clockRate (SM boost)    : %d kHz (%.3f GHz)\n", p.clockRate,
                clk_ghz);
    std::printf("memoryClockRate         : %d kHz (%.3f GHz)\n",
                p.memoryClockRate, mclk_ghz);
    std::printf("memoryBusWidth          : %d bit\n", p.memoryBusWidth);
    std::printf("banda teorica           : %.1f GB/s\n", bw);
    std::printf("l2CacheSize             : %d B (%.1f MiB)\n", p.l2CacheSize,
                p.l2CacheSize / 1048576.0);
    std::printf("sharedMemPerBlock       : %zu B\n", p.sharedMemPerBlock);
    std::printf("sharedMemPerBlockOptin  : %zu B\n", p.sharedMemPerBlockOptin);
    std::printf("sharedMemPerMultiproc   : %zu B\n", p.sharedMemPerMultiprocessor);
    std::printf("regsPerBlock            : %d\n", p.regsPerBlock);
    std::printf("warpSize                : %d\n", p.warpSize);
    std::printf("maxThreadsPerBlock      : %d\n", p.maxThreadsPerBlock);
    std::printf("maxThreadsPerMultiProc  : %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("totalGlobalMem          : %.2f GiB\n",
                p.totalGlobalMem / 1073741824.0);
    std::printf("ECCEnabled              : %d\n", p.ECCEnabled);
    std::printf("asyncEngineCount        : %d\n", p.asyncEngineCount);

    std::printf("\n-- picos teoricos com clock de BOOST (%.3f GHz) e %d SMs --\n",
                clk_ghz, p.multiProcessorCount);
    for (const auto &f : kPeaks) {
      double tf = f.flops_per_clk_per_sm * p.multiProcessorCount * clk_ghz *
                  1e9 / 1e12;
      std::printf("  %-32s %8.2f %s\n", f.name, tf,
                  f.name[0] == 'I' ? "TOPS" : "TFLOPS");
    }
    std::printf("\nNOTA: o pico final do RESULTS.md usa o clock MEDIDO na\n"
                "telemetria durante cada benchmark, nao este clock de boost.\n");

    // CSV com o que o plot_all.py precisa.
    std::printf("\nCSVLINE,gpu_name,cc,sms,sm_clock_ghz,mem_clock_ghz,bus_bits,"
                "bw_gbs,l2_bytes\n");
    std::printf("CSVDATA,%s,%d.%d,%d,%.4f,%.4f,%d,%.2f,%d\n", p.name, p.major,
                p.minor, p.multiProcessorCount, clk_ghz, mclk_ghz,
                p.memoryBusWidth, bw, p.l2CacheSize);
  }
  return 0;
}
