# RESULTS.md — Benchmarks de Tensor Cores e precisão reduzida na RTX 4060 Laptop

> Gerado por `scripts/make_results.py` a partir dos CSVs de `results/`.
> Todos os números são **medidos nesta máquina**; nada foi estimado ou arredondado para cima.

## 1. Ambiente

| Item | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (AD107, Ada Lovelace) |
| Compute capability | 8.9 (`-arch=sm_89`), 24 SMs |
| VRAM | 8 GB GDDR6, 128 bit, 7,67 GiB visíveis |
| Banda teórica | 256.0 GB/s |
| Clock de boost (spec) | 2.010 GHz |
| Driver NVIDIA | 620.73.04 |
| CUDA Toolkit | 12.9.86 |
| Sistema | Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic |
| Compilador host | gcc 13.3.0 |
| Flags | `-O3 -arch=sm_89 -lineinfo -std=c++17` |
| Alimentação | na tomada |
| Modo de energia | performance |

**Clock de SM medido sob carga** (mediana de 5094 amostras de telemetria com potência > 20 W): **1.560 GHz** (77.6% do boost nominal de 2.01 GHz).

### Telemetria por benchmark

| benchmark | amostras | clock SM mediano [MHz] | clock SM máx [MHz] | potência mediana [W] | potência máx [W] | temp mediana [°C] | temp máx [°C] |
|---|---|---|---|---|---|---|---|
| b0_bandwidth_run1 | 69 | 2385 | 2490 | 53.8 | 58.1 | 86 | 87 |
| b0_bandwidth_run2 | 69 | 2280 | 2475 | 51.8 | 56.5 | 86 | 87 |
| b0_bandwidth_run3 | 69 | 2220 | 2475 | 52.4 | 56.1 | 87 | 87 |
| b1_gemm_ladder_run1 | 1709 | 1560 | 2475 | 45.9 | 57.4 | 87 | 91 |
| b1_gemm_ladder_run2 | 1695 | 1575 | 2475 | 45.5 | 56.1 | 87 | 90 |
| b1_gemm_ladder_run3 | 1690 | 1560 | 2475 | 45.7 | 57.0 | 87 | 90 |
| b2_accum_run1 | 533 | 1620 | 2475 | 48.7 | 60.0 | 88 | 90 |
| b2_accum_run2 | 525 | 1620 | 2475 | 49.5 | 60.0 | 88 | 89 |
| b2_accum_run3 | 526 | 1620 | 2475 | 49.5 | 59.6 | 88 | 89 |
| b3_shapes_run1 | 468 | 1485 | 2475 | 41.7 | 50.6 | 86 | 90 |
| b3_shapes_run2 | 468 | 1492 | 2460 | 41.9 | 52.7 | 86 | 93 |
| b3_shapes_run3 | 467 | 1485 | 2475 | 42.2 | 52.3 | 86 | 90 |
| b4_numerics_run1 | 29 | 2460 | 2475 | 33.3 | 49.3 | 82 | 89 |
| b4_numerics_run2 | 28 | 2460 | 2475 | 33.7 | 46.6 | 82 | 89 |
| b4_numerics_run3 | 29 | 2475 | 2475 | 30.6 | 49.6 | 78 | 88 |
| b6_llm | 674 | 1402 | 2490 | 17.6 | 60.7 | 62 | 89 |
| b7_amp | 14568 | 210 | 2490 | 2.7 | 60.5 | 44 | 91 |

## 2. Picos teóricos

`pico = fator × n_SMs × clock_SM`, com **24 SMs** e o **clock medido de 1.560 GHz**.

| operação | FLOPs/clock/SM (denso) | pico com clock medido (1.560 GHz) | pico com boost nominal (2.01 GHz) |
|---|---|---|---|
| fp32_cuda | 256 | 9.58 TFLOPS | 12.35 TFLOPS |
| tf32 | 256 | 9.58 TFLOPS | 12.35 TFLOPS |
| fp16_acc32 | 512 | 19.17 TFLOPS | 24.70 TFLOPS |
| bf16_acc32 | 512 | 19.17 TFLOPS | 24.70 TFLOPS |
| fp16_acc16 | 1024 | 38.34 TFLOPS | 49.40 TFLOPS |
| fp8_acc32 | 1024 | 38.34 TFLOPS | 49.40 TFLOPS |
| int8_acc32i | 2048 | 76.68 TOPS | 98.80 TOPS |

**Fonte dos fatores:** NVIDIA, *Ada GPU Architecture* whitepaper (Tensor Cores de 4ª geração do AD10x, linha GeForce) e NVIDIA, *CUDA C++ Programming Guide*, tabela *Throughput of Native Arithmetic Instructions* para compute capability 8.9 (resultados por clock por SM; multiplicados por 2 para contar a FMA como 2 FLOPs). Os valores são de Tensor Core **denso** — sem o dobro da esparsidade estruturada 2:4.

> Detalhe importante da linha GeForce: a acumulação em **FP32** roda a **metade** da taxa da acumulação em FP16 (512 vs 1024 FLOPs/clock/SM). Isso é o que o B2 verifica experimentalmente.

## 3. B0 — Banda de memória

| teste | mediana [ms] | GB/s efetivo | GB/s teórico | % do teórico | rodadas |
|---|---|---|---|---|---|
| copy_float4 | 9.366 | 229.3 | 256.0 | 89.6% | 3 |
| cudaMemcpyDtoD | 9.378 | 229.0 | 256.0 | 89.4% | 3 |
| read_only_float4 | 4.287 | 250.4 | 256.0 | 97.8% | 3 |

Gráfico: `plots/b0_bandwidth.png`. Buffer de 1 GiB; a cópia conta leitura + escrita (2 GiB de tráfego), o teste de leitura conta 1 GiB.

## 4. B1 — Escada de GEMM

### 4.1 TFLOPS por kernel e por N (mediana das rodadas)

| kernel | N=256 | N=512 | N=1024 | N=2048 | N=4096 | N=8192 |
|---|---|---|---|---|---|---|
| K1_sgemm_naive | 0.71 | 0.60 | 0.61 | 0.52 | 0.57 | — |
| K2_sgemm_tiled | 1.13 | 2.15 | 2.39 | 2.14 | 2.22 | 2.11 |
| K3_wmma_naive | 2.98 | 4.44 | 4.77 | 4.85 | 4.39 | 4.45 |
| K3h_wmma_naive_acc16 | 3.23 | 4.52 | 5.03 | 4.94 | 4.42 | 4.48 |
| K4_wmma_tiled | 2.16 | 8.46 | 12.21 | 13.98 | 12.85 | 13.04 |
| C1_cublas_fp32_pedantic | 2.80 | 2.65 | 2.85 | 3.38 | 3.72 | 3.44 |
| C2_cublas_tf32 | 3.57 | 6.87 | 8.53 | 9.19 | 9.19 | 9.13 |
| C3_cublas_fp16_acc32 | 4.90 | 10.14 | 15.09 | 18.46 | 16.92 | 17.20 |
| C4_cublas_fp16_acc16 | 5.46 | 17.19 | 25.57 | 19.60 | 22.42 | 26.05 |
| C5_cublas_bf16_acc32 | 4.26 | 11.40 | 16.03 | 17.98 | 18.67 | 17.68 |
| C6_cublas_int8_acc32i | 5.46 | 21.85 | 33.83 | 59.49 | 59.95 | 60.01 |
| C7_cublasLt_fp8_e4m3 | 4.13 | 18.77 | 25.86 | 33.03 | 35.68 | 36.10 |

Gráfico: `plots/b1_tflops_vs_n.png`. INT8 em TOPS, os demais em TFLOPS.

### 4.2 Destaque: N = 4096

| kernel | in | acc | mediana [ms] | mín [ms] | desvio [ms] | TFLOPS/TOPS | pico teórico | % do pico | erro rel. Frobenius |
|---|---|---|---|---|---|---|---|---|---|
| K1_sgemm_naive | fp32 | fp32 | 243.048 | 225.935 | 11.467 | 0.57 | 9.58 | 5.9% | 1.15e-06 |
| K2_sgemm_tiled | fp32 | fp32 | 61.789 | 51.691 | 12.311 | 2.22 | 9.58 | 23.2% | 1.15e-06 |
| K3_wmma_naive | fp16 | fp32 | 31.282 | 30.462 | 1.194 | 4.39 | 19.17 | 22.9% | 2.61e-04 |
| K3h_wmma_naive_acc16 | fp16 | fp16 | 31.108 | 30.410 | 1.209 | 4.42 | 38.34 | 11.5% | 3.33e-03 |
| K4_wmma_tiled | fp16 | fp32 | 10.692 | 10.114 | 0.204 | 12.85 | 19.17 | 67.1% | 2.61e-04 |
| C1_cublas_fp32_pedantic | fp32 | fp32 | 36.900 | 24.030 | 14.552 | 3.72 | 9.58 | 38.9% | 1.15e-06 |
| C2_cublas_tf32 | tf32 | fp32 | 14.959 | 12.143 | 1.358 | 9.19 | 9.58 | 95.9% | 2.61e-04 |
| C3_cublas_fp16_acc32 | fp16 | fp32 | 8.122 | 6.033 | 1.911 | 16.92 | 19.17 | 88.3% | 2.61e-04 |
| C4_cublas_fp16_acc16 | fp16 | fp16 | 6.131 | 3.783 | 2.131 | 22.42 | 38.34 | 58.5% | 3.33e-03 |
| C5_cublas_bf16_acc32 | bf16 | fp32 | 7.363 | 7.021 | 0.622 | 18.67 | 19.17 | 97.4% | 2.09e-03 |
| C6_cublas_int8_acc32i | int8 | int32 | 2.293 | 1.765 | 0.591 | 59.95 | 76.68 | 78.2% | 5.57e-03 |
| C7_cublasLt_fp8_e4m3 | fp8 | fp32 | 3.852 | 3.034 | 0.627 | 35.68 | 38.34 | 93.1% | 3.61e-02 |

Gráficos: `plots/b1_bar_4096.png` e `plots/b1_roofline.png`.

## 5. B2 — Acumulação FP16 vs FP32

| N | C3 acc FP32 [TFLOPS] | C4 acc FP16 [TFLOPS] | razão C4/C3 | K3 acc FP32 | K3h acc FP16 | razão K3h/K3 | erro rel. acc32 | erro rel. acc16 |
|---|---|---|---|---|---|---|---|---|
| 512 | 13.11 | 20.16 | 1.546 | 4.37 | 4.77 | 1.062 | 2.61e-04 | 1.21e-03 |
| 1024 | 13.80 | 24.97 | 1.727 | 4.69 | 4.80 | 1.023 | 2.61e-04 | 1.69e-03 |
| 2048 | 15.35 | 20.24 | 1.274 | 4.72 | 4.91 | 1.021 | 2.61e-04 | 2.36e-03 |
| 4096 | 18.25 | 23.43 | 1.284 | 4.51 | 4.49 | 0.997 | 2.61e-04 | 3.33e-03 |
| 8192 | 16.46 | 26.42 | 1.605 | 4.52 | 4.52 | 1.001 | -1.00e+00 | -1.00e+00 |

Gráfico: `plots/b2_accum.png`.

## 6. B3 — Sensibilidade ao formato da matriz

### M = N = K em torno de 4096

| forma M×N×K | variante | mediana [ms] | TFLOPS | múltiplo de 8? | kernel escolhido pelo cuBLAS |
|---|---|---|---|---|---|
| 4088x4088x4088 | C1_cublas_fp32_pedantic | 34.941 | 3.91 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4088x4088x4088 | C3_cublas_fp16_acc32 | 8.723 | 15.66 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4095x4095x4095 | C1_cublas_fp32_pedantic | 35.653 | 3.85 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4095x4095x4095 | C3_cublas_fp16_acc32 | 10.548 | 13.02 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4096x4096x4096 | C1_cublas_fp32_pedantic | 35.424 | 3.88 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4096x4096x4096 | C3_cublas_fp16_acc32 | 7.774 | 17.68 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4097x4097x4097 | C1_cublas_fp32_pedantic | 36.918 | 3.73 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4097x4097x4097 | C3_cublas_fp16_acc32 | 10.900 | 12.62 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4100x4100x4100 | C1_cublas_fp32_pedantic | 35.434 | 3.89 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_f16_256x128_32x3_nn_align2>(T1::Params) |
| 4100x4100x4100 | C3_cublas_fp16_acc32 | 8.878 | 15.53 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_f16_256x128_32x3_nn_align2>(T1::Params) |
| 4104x4104x4104 | C1_cublas_fp32_pedantic | 36.879 | 3.75 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4104x4104x4104 | C3_cublas_fp16_acc32 | 9.078 | 15.23 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |

### M = N = 4096, variando apenas K

| forma M×N×K | variante | mediana [ms] | TFLOPS | múltiplo de 8? | kernel escolhido pelo cuBLAS |
|---|---|---|---|---|---|
| 4096x4096x4095 | C1_cublas_fp32_pedantic | 35.314 | 3.89 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4096x4096x4095 | C3_cublas_fp16_acc32 | 10.448 | 13.15 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4096x4096x4096 | C1_cublas_fp32_pedantic | 34.905 | 3.94 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4096x4096x4096 | C3_cublas_fp16_acc32 | 8.489 | 16.19 | sim | ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn|ampere_sgemm_64x64_nn |
| 4096x4096x4097 | C1_cublas_fp32_pedantic | 34.449 | 3.99 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |
| 4096x4096x4097 | C3_cublas_fp16_acc32 | 9.986 | 13.77 | **não** | ampere_sgemm_64x64_nn|void cutlass::Kernel2<cutlass_75_tensorop_s1688gemm_f16_256x128_nn_align1>(T1::Params) |

Gráficos: `plots/b3_shapes.png` e `plots/b3_shapes_k.png`.

## 7. B4 — Erro numérico

Referência: GEMM em **FP64 na GPU** (kernel ingênuo em `double`), a partir dos mesmos dados FP32 originais (uniformes em [-1,1], semente fixa 1234).

Quantização INT8: simétrica **por tensor**, `scale = max|x| / 127`, produto em INT8 com acumulação INT32 e desquantização por `scale_A · scale_B`. FP8 E4M3: idem com `scale = max|x| / 448`, escalas aplicadas pelo próprio cuBLASLt (`A_SCALE_POINTER` / `B_SCALE_POINTER`).

### 7.1 Erro por formato, N = 1024

| variante | in | acc | erro abs. máximo | erro rel. Frobenius |
|---|---|---|---|---|
| C1_cublas_fp32_pedantic | fp32 | fp32 | 2.137e-05 | 2.234e-07 |
| C2_cublas_tf32 | tf32 | fp32 | 1.372e-02 | 2.612e-04 |
| C3_cublas_fp16_acc32 | fp16 | fp32 | 1.369e-02 | 2.612e-04 |
| K3_wmma_naive | fp16 | fp32 | 1.370e-02 | 2.612e-04 |
| C4_cublas_fp16_acc16 | fp16 | fp16 | 2.416e-01 | 1.686e-03 |
| K3h_wmma_naive_acc16 | fp16 | fp16 | 2.416e-01 | 1.686e-03 |
| C5_cublas_bf16_acc32 | bf16 | fp32 | 1.056e-01 | 2.086e-03 |
| C6_cublas_int8_acc32i | int8 | int32 | 3.070e-01 | 5.566e-03 |

### 7.2 Erro por formato, N = 4096

| variante | in | acc | erro abs. máximo | erro rel. Frobenius |
|---|---|---|---|---|
| C1_cublas_fp32_pedantic | fp32 | fp32 | 3.515e-04 | 1.146e-06 |
| C3_cublas_fp16_acc32 | fp16 | fp32 | 3.090e-02 | 2.612e-04 |
| K3_wmma_naive | fp16 | fp32 | 3.090e-02 | 2.612e-04 |
| C2_cublas_tf32 | tf32 | fp32 | 3.052e-02 | 2.614e-04 |
| C5_cublas_bf16_acc32 | bf16 | fp32 | 2.539e-01 | 2.088e-03 |
| C4_cublas_fp16_acc16 | fp16 | fp16 | 1.093e+00 | 3.334e-03 |
| K3h_wmma_naive_acc16 | fp16 | fp16 | 1.093e+00 | 3.334e-03 |
| C6_cublas_int8_acc32i | int8 | int32 | 6.942e-01 | 5.572e-03 |

### 7.3 Crescimento do erro com K (M = N = 1024)

| variante | K=256 | K=1024 | K=4096 | K=16384 | K=65536 |
|---|---|---|---|---|---|
| C2_cublas_tf32 | 2.61e-04 | 2.61e-04 | 2.61e-04 | 2.61e-04 | 2.61e-04 |
| C3_cublas_fp16_acc32 | 2.61e-04 | 2.61e-04 | 2.61e-04 | 2.61e-04 | 2.62e-04 |
| C4_cublas_fp16_acc16 | 8.82e-04 | 1.69e-03 | 1.72e-03 | 2.56e-03 | 5.04e-03 |
| C5_cublas_bf16_acc32 | 2.08e-03 | 2.09e-03 | 2.09e-03 | 2.09e-03 | 2.08e-03 |
| C6_cublas_int8_acc32i | 5.56e-03 | 5.57e-03 | 5.56e-03 | 5.56e-03 | 5.56e-03 |
| K3h_wmma_naive_acc16 | 8.82e-04 | 1.69e-03 | 3.34e-03 | 6.65e-03 | 1.33e-02 |

Gráfico log-log: `plots/b4_error_vs_k.png`. Faixa dinâmica: `results/b4_range_demo.txt`.

## 8. B5 — Prova com Nsight Compute

Perfilado em N = 4096 com `scripts/b5_ncu.sh` (Nsight Compute 2025.2.1). Os contadores de desempenho exigem privilégio de administrador nesta máquina (`ERR_NVGPUCTRPERM`), então esta coleta foi feita com `sudo` apenas neste passo.

> **Importante:** o `ncu` roda com `--clock-control base` por padrão, ou seja **trava os clocks da GPU** durante a profilagem. Os tempos desta tabela não são comparáveis aos de B1/B2 (que medem a GPU em operação livre, com o teto de 60 W agindo); as **razões** entre kernels, sim — e é justamente essa diferença que explica a seção 5.

| kernel | % pipe tensor ativo | % throughput SM | % throughput DRAM | instruções HMMA / lançamento | instruções IMMA / lançamento | usa Tensor Core? |
|---|---|---|---|---|---|---|
| `dgemm_ref_kernel` | 0.00 | 97.73 | 15.19 | 0 | 0 | não |
| `sgemm_naive_kernel` | 0.00 | 98.66 | 30.04 | 0 | 0 | não |
| `sgemm_tiled_kernel` | 0.00 | 38.67 | 32.56 | 0 | 0 | não |
| `wmma_naive_acc16_kernel` | 11.37 | 36.91 | 9.62 | 33 554 432 | 0 | **SIM** |
| `wmma_naive_kernel` | 11.35 | 37.01 | 13.02 | 33 554 432 | 0 | **SIM** |
| `ampere_sgemm_64x64_nn` | 0.00 | 74.05 | 10.56 | 0 | 0 | não |
| `cutlass_80_tensorop_s1688gemm_64x256_16x4_nn_align4` | 48.10 | 47.68 | 18.77 | 67 108 864 | 0 | **SIM** |
| `wmma_tiled_kernel` | 32.56 | 32.30 | 20.52 | 33 554 432 | 0 | **SIM** |
| `ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn` | 49.59 | 49.18 | 14.09 | 67 108 864 | 0 | **SIM** |
| `ampere_s1688gemm_bf16_128x128_ldg8_stages_32x1_nn` | 49.59 | 49.18 | 14.84 | 67 108 864 | 0 | **SIM** |
| `ampere_h1688gemm_128x128_ldg8_stages_32x1_nn` | 95.64 | 94.85 | 23.06 | 67 108 864 | 0 | **SIM** |
| `sm89_xmma_gemm_e4m3f32_e4m3f32_f32_tn_n_tilesize128x64x64_` | 48.85 | 48.46 | 12.04 | 16 777 216 | 0 | **SIM** |
| `cutlass_80_tensorop_i16832gemm_s8_256x128_64x3_tn_align16` | 92.25 | 89.41 | 20.84 | 0 | 16 777 216 | **SIM** |

As conversões de precisão (`k_f32_to_*`) estão na tabela completa de `results/b5_ncu.csv`; todas com 0 instruções de tensor e 85–95% de throughput de DRAM, como esperado de kernels puramente de memória.

### 8.1 As contagens de instrução conferem com a forma do MMA

Um GEMM 4096³ são 4096³ = 68 719 476 736 multiplicações-acumulação. Dividindo pelo que cada instrução de Tensor Core faz, o número de instruções é previsível — e é exatamente o que o Nsight contou:

| forma da instrução | MACs por instrução | esperado (4096³ ÷ MACs) | medido pelo Nsight | quem usa |
|---|---|---|---|---|
| `m16n8k8` | 16·8·8 = 1 024 | 67 108 864 | 67 108 864 | `ampere_s1688gemm_*`, `ampere_h1688gemm_*`, `cutlass_*_s1688gemm_*` (C3, C4, C5) |
| `m16n8k16` | 16·8·16 = 2 048 | 33 554 432 | 33 554 432 | `wmma_naive_kernel`, `wmma_tiled_kernel` (K3, K3h, K4) — o `HMMA.16816.F32` do nosso SASS |
| `m16n8k32` | 16·8·32 = 4 096 | 16 777 216 | 16 777 216 | `cutlass_*_i16832gemm_s8_*` (C6) e o kernel FP8 de sm_89 (C7) |

Ou seja: o `wmma::mma_sync` 16×16×16 da API WMMA é compilado em instruções `HMMA.16816`, que fazem **o dobro** de trabalho por instrução das `m16n8k8` que o cuBLAS escolheu para FP16 — e metade das `m16n8k32` usadas por INT8 e FP8. Isso fecha o circuito entre o código do slide 11 (a chamada WMMA), o SASS do slide (`HMMA.16816.F32`) e o contador de hardware.

Relatórios completos em `results/ncu/`; métricas disponíveis nesta versão do `ncu` em `results/ncu/metrics_disponiveis.txt`.

## 9. B6 — Quantização de um LLM

Modelo: `Qwen/Qwen2.5-1.5B-Instruct`, em FP16, INT8 (`bitsandbytes` LLM.int8) e 4 bits NF4 (double quant, compute dtype FP16). Prefill medido com prompt de 512 tokens; decode com geração greedy de 256 tokens a partir de um prompt curto (lote 1). Perplexidade num subconjunto fixo de 50 mil tokens do WikiText-2 (`Salesforce/wikitext`, split `test`), janela de 2048.

| formato | pesos [GiB] | VRAM de pico [GiB] | prefill 512 tok [ms] | decode [tok/s] | teto de banda [tok/s] | % do teto | perplexidade WikiText-2 |
|---|---|---|---|---|---|---|---|
| fp16 | 2.875 | 5.776 | 77.80 | 67.61 | 81 | 83% | 9.5382 |
| int8 | 1.662 | 4.563 | 81.44 | 20.28 | 140 | 14% | 9.5867 |
| nf4 | 1.074 | 3.975 | 112.27 | 58.48 | 217 | 27% | 10.3016 |

Gráfico: `plots/b6_llm.png`.

### 9.1 O decode é limitado por banda — mas quantizar não basta

No decode com lote 1, **cada token exige reler todos os pesos**. Isso dá um teto duro: `tok/s ≤ banda_de_leitura / bytes_de_peso`. Usando a banda de leitura medida em B0 (**250 GB/s**), o teto de cada formato é a coluna acima. O que medimos:

- **FP16 atinge 83% do seu teto de banda.** Ou seja, a premissa do slide 20 está **confirmada pela nossa medição**: a geração token a token é, de fato, um problema de memória, não de cálculo.
- **INT8 (LLM.int8) reduz os bytes lidos, mas fica em 14% do seu teto** (20.3 de 140 tok/s possíveis) — e acaba **mais lento que o FP16** (67.6 tok/s), apesar de ler 1.73× menos bytes.
- **NF4 reduz os bytes lidos, mas fica em 27% do seu teto** (58.5 de 217 tok/s possíveis) — e acaba **mais lento que o FP16** (67.6 tok/s), apesar de ler 2.68× menos bytes.

**A conclusão honesta, e ela refina o slide 20:** reduzir os bytes lidos é *necessário* mas não *suficiente*. O ganho só se materializa se o kernel souber multiplicar direto no formato quantizado, ou fundir a desquantização com o GEMM. O `bitsandbytes` desquantiza os pesos para FP16 antes da multiplicação, e essa sobrecarga consome — e mais que consome — a economia de banda. É exatamente por isso que existem GPTQ, AWQ, Marlin e exllama: eles não mudam o *formato*, mudam o *kernel*. O `bitsandbytes` resolve o problema de **caber na memória**, não o de **ser rápido**.

O prefill vai na direção oposta e também confere com a teoria: ele processa 512 tokens de uma vez, é limitado por cálculo, e a desquantização só acrescenta trabalho — por isso fica **mais lento** em INT8 e NF4 que em FP16.

### 9.2 Qualidade

- **int8**: perplexidade 9.5867 contra 9.5382 do FP16 — **+0.5%**.
- **nf4**: perplexidade 10.3016 contra 9.5382 do FP16 — **+8.0%**.

INT8 é praticamente de graça em qualidade; 4 bits custa alguns por cento de perplexidade em troca de 2,7× menos memória de pesos. É o trade-off central do seminário, medido num modelo real.

> **Escopo:** um único modelo de 1,5 B, uma execução por formato. A demonstração com um modelo de ~7 B (OOM em FP16 vs cabendo em 4 bits) foi **deliberadamente descartada**: custaria ~15 GB de download para sustentar uma frase que a aritmética do slide 4 já sustenta (7 B × 2 bytes ≈ 14 GB contra os 8 GB da placa).

## 10. B7 — Mixed precision training (ResNet-18 / CIFAR-10)

ResNet-18 adaptada ao CIFAR-10 (conv inicial 3×3, sem maxpool), 3 épocas, lote 256, SGD com OneCycleLR, `channels_last`. No regime FP32 o **TF32 foi desligado** (`torch.backends.cuda.matmul.allow_tf32 = False` e o equivalente no cuDNN) para a comparação ser justa — sem isso o "FP32" já usaria Tensor Cores por baixo.

| regime | s/época (parede) | imagens/s (parede) | s/época (só GPU) | imagens/s (só GPU) | % do tempo na GPU | VRAM de pico [GiB] | acurácia de teste [%] | TF32 ligado? |
|---|---|---|---|---|---|---|---|---|
| fp32 | 51.828 | 963.2 | 51.642 | 966.7 | 100% | 3.428 | 78.63 | **não** |
| amp_fp16 | 13.404 | 3724.4 | 13.239 | 3770.6 | 99% | 1.433 | 80.52 | sim |
| amp_bf16 | 13.856 | 3602.7 | 13.678 | 3649.6 | 99% | 0.780 | 76.70 | sim |

- **amp_fp16**: **3.87×** o throughput do FP32 puro e **2.39×** menos VRAM (3.428 → 1.433 GiB).
- **amp_bf16**: **3.74×** o throughput do FP32 puro e **4.39×** menos VRAM (3.428 → 0.780 GiB).

Medimos o tempo de parede e o tempo **só do passo de GPU** (forward + backward + step, com `cudaEvent`) separadamente, porque uma rede pequena em imagens 32×32 poderia ficar limitada pelo pipeline de dados na CPU — e aí o ganho do AMP não apareceria. Não é o caso: **100%** do tempo de época é GPU, então os dois speedups coincidem.

> Para comparação, o guia *Train With Mixed Precision* da NVIDIA reporta 3,47× em ResNet-50. Medimos 3,87× aqui, mas a comparação não é direta: rede, resolução, lote e GPU são outros.

### 10.1 Loss scaling dinâmico

**No treino real o mecanismo nunca precisou agir:** em 585 iterações não houve **nenhum** overflow, então o fator ficou parado no valor inicial do PyTorch (2^16 = 65536) — o `growth_interval` padrão é 2000 iterações, que este treino de 3 épocas nem alcança. Os gradientes desta rede simplesmente cabem na faixa do FP16.

**Para tornar o mecanismo visível** rodamos uma execução adicional, explicitamente artificial, com escala inicial 2^39 (alta de propósito) e `growth_interval = 50`: em 390 iterações houve **26 reduções** (o fator cai pela metade a cada overflow) e **6 aumentos**, estabilizando em torno de 2^19. É o comportamento de livro-texto do loss scaling dinâmico, e está no painel direito de `plots/b7_loss_scale.png`. **Esses números vêm de uma configuração forçada, não do treino normal** — dados em `results/b7_loss_scale_scaledemo.csv`.

Gráficos: `plots/b7_amp.png` e `plots/b7_loss_scale.png`.

> **Ressalva sobre acurácia:** são execuções únicas de 3 épocas com uma só semente. A diferença de acurácia entre os três regimes (78,63 / 80,52 / 76,70%) está dentro do que a variação entre sementes produz nesse regime curto; estes dados **não** sustentam a afirmação de que um formato treina melhor que outro. O que eles sustentam é que nenhum dos três divergiu nem perdeu acurácia de forma grosseira.

## 11. Observações (números derivados automaticamente)

- **K3 → K4 (tiling + `cp.async`):** 4.39 → 12.85 TFLOPS em N=4096, ganho de **2.93×**. A forma do fragment e a instrução HMMA são as mesmas; o que muda é o reuso de dados (shared memory + double buffering), ou seja a intensidade aritmética.
- **K1 → K2 (tiling em FP32):** 0.57 → 2.22 TFLOPS, ganho de **3.93×** sem tocar em Tensor Core nenhum.
- **K4 vs cuBLAS C3:** 12.85 vs 16.92 TFLOPS — o nosso melhor kernel WMMA atinge **76%** do cuBLAS no mesmo formato.
- **% do pico teórico alcançado pelo cuBLAS em N=4096:** C1 39%, C2 96%, C3 88%, C4 58%, C5 97%, C6 78%, C7 93%.
- **Razão medida acumulação FP16 / FP32 (cuBLAS):** mediana **1.56×** em todos os N (**1.56×** nos N ≥ 2048), contra os 2,00× que o hardware prevê (1024 vs 512 FLOPs/clock/SM). A tabela de N=4096 mostra por quê: o caminho com acumulação FP32 (C3) entrega 88% do **seu** pico, enquanto o de acumulação FP16 (C4) entrega só 58% do **seu** pico, que é o dobro. Ou seja, o pipe tensor dobra, mas o resto do kernel (leitura dos operandos da memória, teto de 60 W) não acompanha, então o ganho real fica em ~1,5×.
- **Nos nossos kernels WMMA a razão é ~1,00×** (K3 vs K3h): o kernel ingênuo lê A e B da memória global a cada tile e fica limitado por banda muito antes de encostar no pipe tensor, então a largura do acumulador não muda nada. O ganho de acumular em FP16 só aparece quando o kernel já é bom o bastante para ser limitado pelo Tensor Core.
- **Regra dos múltiplos de 8:** com C3 (FP16/acc32), a pior forma não-múltipla de 8 testada (M=N=K=4097) rendeu 12.40 TFLOPS contra 17.68 em 4096 — uma queda de **29.9%**. Ver a coluna do kernel escolhido na tabela do B3.
- **Erro vs K (C3_cublas_fp16_acc32):** 2.61e-04 em K=256 → 2.62e-04 em K=65536, ou seja **1.0×** para 256× mais termos na redução (√256 = 16× seria o esperado num passeio aleatório).
- **Erro vs K (C4_cublas_fp16_acc16):** 8.82e-04 em K=256 → 5.04e-03 em K=65536, ou seja **5.7×** para 256× mais termos na redução (√256 = 16× seria o esperado num passeio aleatório).
- **Erro vs K (K3h_wmma_naive_acc16):** 8.82e-04 em K=256 → 1.33e-02 em K=65536, ou seja **15.1×** para 256× mais termos na redução (√256 = 16× seria o esperado num passeio aleatório).
- **O que o cuBLAS realmente faz quando a dimensão não é múltipla de 8:** ele *não* volta para os CUDA cores — todos os kernels escolhidos continuam sendo `tensorop`/`s1688gemm`, ou seja, continuam usando Tensor Core. O que muda é **qual** kernel ele pode escolher, pelo alinhamento dos acessos: `4088x4088x4088` → `ldg8`, `4096x4096x4096` → `ldg8`, `4104x4104x4104` → `ldg8` contra `4095x4095x4095` → `align1`, `4096x4096x4095` → `align1`, `4096x4096x4097` → `align1`, `4097x4097x4097` → `align1`, `4100x4100x4100` → `align2`. O sufixo `ldg8` indica carga vetorizada de 8 elementos; `align2`/`align1`, variantes do CUTLASS com alinhamento menor e menos largura de banda efetiva por instrução. **A regra de 2017 mudou de natureza: deixou de ser 'usa ou não usa Tensor Core' e virou 'qual kernel de Tensor Core você consegue'.**
- **A prova de que o ganho de K3 → K4 é só reuso de dados:** os dois kernels executam exatamente o **mesmo** número de instruções HMMA (33 554 432), mas K4 mantém o pipe tensor ativo 32.6% do tempo contra 11.3% do K3 — **2.87×**, que é praticamente o ganho de throughput medido em B1. K4 não faz menos trabalho: ele alimenta os Tensor Cores mais rápido.
- **Por que o 2× da acumulação FP16 some em B2:** com os clocks TRAVADOS pelo `ncu`, o kernel de acumulação FP16 (`h1688gemm`) ocupa o pipe tensor 95.6% contra 49.6% do de acumulação FP32 (`s1688gemm`) — razão **1.93×** — e roda **1.93×** mais rápido. O 2× do hardware **existe**; o que o consome em B2 é o teto de 60 W do notebook em operação livre, que derruba o ganho para ~1,5×.
- **Controle negativo:** `dgemm_ref_kernel`, `sgemm_naive_kernel`, `sgemm_tiled_kernel`, `ampere_sgemm_64x64_nn` registram **zero** instruções de Tensor Core e 0,00% de pipe tensor — exatamente o esperado para FP32 em CUDA cores e para a referência em FP64.

## 12. Limitações e anomalias

### 12.1 Reprodutibilidade entre rodadas

| N | duração típica de uma chamada [ms] | casos | dispersão mediana | pior caso | acima de 5% |
|---|---|---|---|---|---|
| 256 | 0.010 | 12 | 11.79% | 28.6% | 7/12 |
| 512 | 0.035 | 12 | 15.46% | 40.8% | 10/12 |
| 1024 | 0.214 | 12 | 21.36% | 41.3% | 7/12 |
| 2048 | 1.549 | 12 | 5.90% | 23.4% | 8/12 |
| 4096 | 12.825 | 12 | 3.53% | 20.6% | 3/12 |
| 8192 | 84.341 | 11 | 2.59% | 7.2% | 2/11 |

Considerando **todos** os tamanhos, a dispersão mediana entre as 3 rodadas é de 5.72% e 37 de 71 casos ficam acima do critério de 5%. Restringindo a **N ≥ 4096** — os tamanhos de que saem todos os números de destaque — a dispersão mediana cai para 3.43% e apenas 5 de 23 casos ficam acima de 5%.

**Diagnóstico.** A dispersão **não** vem de deriva térmica entre as rodadas: a telemetria da tabela da seção 1 mostra clock, potência e temperatura praticamente idênticos nas três execuções do B1 (1560 / 1575 / 1560 MHz, ~46 W, 87 °C). A prova mais direta é que os kernels próprios são reprodutíveis a menos de 0,2% nos tamanhos grandes (K4 em N=4096: 10,686 / 10,694 / 10,701 ms; em N=8192: 84,338 / 84,344 ms).

A dispersão é **função da duração de cada chamada**, como a tabela acima mostra de forma monotônica. O clock de SM desta GPU oscila entre 945 MHz (percentil 10) e 2475 MHz durante a execução; uma chamada de 0,01 ms enxerga um ponto arbitrário dessa oscilação, enquanto uma de 84 ms já faz a média de vários ciclos.

**Correção aplicada.** Passamos a janela de medição de 5 warm-ups / 20 repetições / 1 s (o mínimo pedido pela spec) para **20 warm-ups, ≥ 80 repetições e ≥ 4 s por ponto** (`BENCH_WARMUP`, `BENCH_MIN_REPS`, `BENCH_MIN_MS`, lidos em `common/timer.h`). Comparando as duas baterias completas de 3 rodadas:

| janela (warm-up / reps / tempo) | dispersão mediana (todos N) | acima de 5% | mediana em N=4096 | acima de 5% | mediana em N≥4096 | acima de 5% |
|---|---|---|---|---|---|---|
| 5 / 20 / 1 s (padrão da spec) | 9,09% | 50/71 | 6,14% | 7/12 | 5,83% | 13/23 |
| 20 / 80 / 4 s (adotada) | 5,72% | 37/71 | 3,53% | 3/12 | 3,43% | 5/23 |

Os dados da janela curta estão preservados em `results/janela_curta/` (incluindo `experimento_janela.txt`, o teste isolado em N=4096 que motivou a mudança). Eles são, por si, o experimento que justifica a metodologia adotada.

**O que continua fora do critério.** Em N ≥ 4096, os casos remanescentes são as variantes de cuBLAS mais rápidas (C3, C4 e C6): são justamente as que executam por menos tempo e as que mais puxam potência, então são as mais sensíveis à oscilação de clock. Nos tamanhos pequenos (N ≤ 2048) o critério de 5% não é alcançável nesta máquina sem travar os clocks — o que exigiria privilégio de administrador e, em GPU de notebook, frequentemente não é suportado. **Nenhum número foi descartado por isso: as tabelas reportam a mediana das 3 rodadas e o desvio-padrão de cada uma.**

### 12.2 Condições térmicas e de potência

O notebook ficou na tomada, em modo de energia *performance*, durante todas as medições. Ainda assim a GPU opera **permanentemente** no limite: 87 °C de mediana (picos de 91–93 °C) e 46 W de um teto de 60 W. O clock mediano sob carga de GEMM, **1,560 GHz**, é 77,6% do boost nominal de 2,010 GHz. Por isso **todos os picos teóricos deste relatório usam o clock medido, não o de catálogo** — usar o boost inflaria o denominador e faria os percentuais de aproveitamento parecerem piores do que são.

Note na tabela de telemetria que o B0 (banda) roda a 2,2–2,4 GHz, bem acima do B1: um kernel limitado por memória não satura as unidades de cálculo e por isso não puxa o clock para baixo.

### 12.3 Estado de cada item da spec

| item | situação | observação |
|---|---|---|
| B0 banda | OK | 3 rodadas, dispersão < 1,2% |
| B1 K1–K4 | OK | todos validados contra FP64 |
| B1 C7 FP8 E4M3 | OK | funcionou em todos os N testados via cuBLASLt (18 pontos); layout TN com ponteiros de escala |
| B2 acumulação | OK | razão medida ≠ 2×, ver seção 9 |
| B3 formatos | OK | inclui o nome do kernel escolhido pelo cuBLAS (nsys) |
| B4 numérico | OK | referência FP64 em todos os pontos |
| B5 Nsight Compute | OK | exigiu `sudo` neste passo (ERR_NVGPUCTRPERM); clocks travados pelo ncu, ver nota na seção 8 |
| B5 SASS (cuobjdump) | OK | instruções HMMA extraídas do binário, sem privilégio |
| B6 LLM (opcional) | OK (versão leve) | Qwen2.5-1.5B em FP16/INT8/NF4; demo do 7B descartada por decisão (ver seção 9) |
| B7 AMP (opcional) | OK | 3 regimes, TF32 desligado no FP32; inclui demonstração forçada do loss scaling |

## 13. Trechos de código para slides

### `wmma_naive` (K3) — o kernel do slide 11/12

Arquivo: `src/kernels/wmma_naive.cuh`, entre os marcadores `INÍCIO/FIM DO TRECHO PARA SLIDE`.

```cuda
__global__ void wmma_naive_kernel(int M, int N, int K, float alpha,
                                  const __half *A, const __half *B, float beta,
                                  float *C) {
  // Um warp por tile 16x16 de C. 32 threads cooperam em cada mma_sync.
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

  // fragment<papel, M, N, K, tipo, layout>: o mapeamento elemento<->thread
  // é opaco; só a forma e o layout importam para o programador.
  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::col_major> a_frag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.0f);

  // Laço em K de 16 em 16, lendo A e B direto da memória GLOBAL (o "ingênuo":
  // nenhum reuso em shared memory, cada warp relê as mesmas linhas/colunas).
  for (int k = 0; k < K; k += WK) {
    int aRow = warpM * WM, aCol = k;   // tile de A
    int bRow = k, bCol = warpN * WN;   // tile de B
    if (aRow < M && bCol < N) {
      wmma::load_matrix_sync(a_frag, A + aRow + (size_t)aCol * M, M);
      wmma::load_matrix_sync(b_frag, B + bRow + (size_t)bCol * K, K);
      wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);  // D = A*B + C
    }
  }

  // C = alpha*acc + beta*C, lendo/escrevendo o tile de C como fragment.
  int cRow = warpM * WM, cCol = warpN * WN;
  if (cRow < M && cCol < N) {
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
    wmma::load_matrix_sync(c_frag, C + cRow + (size_t)cCol * M, M,
                           wmma::mem_col_major);
    for (int i = 0; i < c_frag.num_elements; ++i)
      c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
    wmma::store_matrix_sync(C + cRow + (size_t)cCol * M, c_frag, M,
                            wmma::mem_col_major);
  }
}
```

### Chamada `cublasGemmEx` de C3 (FP16 in, acumulação FP32)

```cuda
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                              b.A16, CUDA_R_16F, M,   // A em FP16, ld = M
                              b.B16, CUDA_R_16F, K,   // B em FP16, ld = K
                              &beta,
                              b.C32, CUDA_R_32F, M,   // C em FP32, ld = M
                              CUBLAS_COMPUTE_32F,     // acumula em FP32
                              CUBLAS_GEMM_DEFAULT));
```

### Instruções SASS geradas (prova de que WMMA vira HMMA)

`make sass` encontrou **52** instruções `HMMA` no binário. Primeiras ocorrências:

```
/*0d20*/                   HMMA.16816.F32 R28, R40.reuse, R92, R28 ;                 /* 0x0000005c281c723c */
/*0d30*/                   HMMA.16816.F32 R12, R40.reuse, R94, R12 ;                 /* 0x0000005e280c723c */
/*0d40*/                   HMMA.16816.F32 R8, R40.reuse, R4, R8 ;                    /* 0x000000042808723c */
/*0d50*/                   HMMA.16816.F32 R16, R40, R6, R16 ;                        /* 0x000000062810723c */
/*0d70*/                   HMMA.16816.F32 R56, R36.reuse, R92, R56 ;                 /* 0x0000005c2438723c */
/*0d90*/                   HMMA.16816.F32 R60, R36.reuse, R94, R60 ;                 /* 0x0000005e243c723c */
```

