# tc-bench — Tensor Cores e precisão reduzida na RTX 4060 Laptop

Benchmarks reproduzíveis para a seção experimental do seminário de
**Programação Paralela e Distribuída** sobre *quantização em IA e uso de
Tensor Cores com CUDA C*. Especificação: [`spec_claude_code.md`](spec_claude_code.md).
Roteiro da apresentação: [`guia_apresentacao.md`](guia_apresentacao.md).

Resultados: [`RESULTS.md`](RESULTS.md) · dados brutos em `results/` · gráficos em `plots/`.

## Ambiente

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop (AD107, Ada Lovelace, sm_89, 24 SMs, 8 GB) |
| CUDA | Toolkit 12.9 em `/usr/local/cuda-12.9` (driver 620.73.04 / CUDA 13.5) |
| SO | Ubuntu 24.04.5 LTS |
| Python | venv em `.venv` (matplotlib, pandas; `torch`/`transformers` só para B6/B7) |

```bash
export PATH=/usr/local/cuda-12.9/bin:$PATH
```

## Convenções

- **Column-major em tudo** (compatível com cuBLAS): `A(M×K)` ld=M, `B(K×N)` ld=K, `C(M×N)` ld=M.
  Exceção: INT8 (C6) e FP8 (C7) usam layout TN — `A` é guardada transposta e passada com `op_T`.
- Toda chamada CUDA/cuBLAS passa por `CUDA_CHECK` / `CUBLAS_CHECK`.
- **Nenhum kernel é cronometrado antes de ser validado** contra a referência FP64
  (GEMM em `double` na GPU, a partir dos mesmos dados FP32).
- Tempo: `cudaEvent` em torno só do kernel; 5 warm-ups descartados; ≥ 20 repetições
  ou ≥ 1 s acumulado; reporta mediana, mínimo e desvio-padrão.
- `FLOPs = 2·M·N·K`. INT8 é reportado em **TOPS**, os demais em **TFLOPS**.
- Entradas uniformes em [-1, 1], semente fixa 1234.

## Como reproduzir

```bash
make                                 # compila tudo em bin/
bash scripts/env_capture.sh          # results/env.txt
bash scripts/run_all.sh 3            # B0..B4, 3 rodadas, com telemetria
bash scripts/b3_kernel_names.sh      # nomes dos kernels do cuBLAS (nsys)
sudo env "PATH=$PATH" bash scripts/b5_ncu.sh   # B5: contadores exigem root
make sass                            # instruções HMMA no binário
.venv/bin/python python/plot_all.py  # plots/*.png
.venv/bin/python scripts/make_results.py
```

### Opcionais (downloads grandes — confirme antes)

```bash
.venv/bin/pip install torch transformers accelerate bitsandbytes datasets torchvision
.venv/bin/python python/b6_llm_quant.py --model Qwen/Qwen2.5-1.5B-Instruct
.venv/bin/python python/b6_llm_quant.py --model Qwen/Qwen2.5-7B-Instruct --big-demo --no-ppl
.venv/bin/python python/b7_amp_training.py --epochs 3
# demonstração forçada do loss scaling dinâmico (escala inicial alta de propósito)
.venv/bin/python python/b7_amp_training.py --regimes amp_fp16 --epochs 2 \
    --init-scale 1099511627776 --growth-interval 50 --tag _scaledemo
.venv/bin/python python/plot_b6.py && .venv/bin/python python/plot_b7.py
```

## Os benchmarks

| ID | O que mede | Saída |
|---|---|---|
| B0 | Banda de memória efetiva (cópia `float4` de 1 GiB, leitura pura, `cudaMemcpy` D2D) | `results/b0_bandwidth.csv` |
| B1 | Escada de GEMM: K1 ingênuo → K2 tiled → K3 WMMA → K4 WMMA tiled → cuBLAS C1–C7 | `results/b1_gemm.csv` |
| B2 | Acumulação FP16 vs FP32 nos Tensor Cores (hipótese: razão 2×) | `results/b2_accum.csv` |
| B3 | Sensibilidade ao formato da matriz (regra dos múltiplos de 8) | `results/b3_shapes.csv` |
| B4 | Erro numérico por formato e crescimento do erro com K; faixa dinâmica | `results/b4_numerics.csv`, `results/b4_range_demo.txt` |
| B5 | Prova com Nsight Compute: instruções HMMA/IMMA por kernel | `results/b5_ncu.csv`, `results/ncu/` |
| B6 | (opcional) LLM em FP16 / INT8 / NF4: VRAM, latência, tokens/s, perplexidade | `results/b6_llm.csv` |
| B7 | ResNet-18 / CIFAR-10 em FP32 / AMP FP16 / AMP BF16 | `results/b7_amp.csv` |

### Kernels próprios

| ID | Arquivo | Ideia |
|---|---|---|
| K1 | `src/kernels/sgemm_naive.cuh` | uma thread por elemento de C, FP32, sem shared memory |
| K2 | `src/kernels/sgemm_tiled.cuh` | tile 64×64 em shared memory + register blocking 4×4 |
| K3 | `src/kernels/wmma_naive.cuh` | um tile 16×16 de C por warp, WMMA direto da memória global |
| K3h | `src/kernels/wmma_naive.cuh` | igual a K3, mas com fragment acumulador em `half` |
| K4 | `src/kernels/wmma_tiled.cuh` | bloco 128×128×32, 8 warps × 8 fragments, `cp.async` com double buffering |

## Estrutura

```
common/      macros de erro, timer, conversões de precisão, dados do GEMM, cuBLAS/cuBLASLt
src/         um .cu por benchmark + src/kernels/ com os kernels em headers
scripts/     ambiente, telemetria, 3 rodadas, consistência, Nsight, gerador do RESULTS.md
python/      picos teóricos, gráficos, B6 e B7
results/     CSVs, env.txt, telemetria, relatórios do ncu/nsys
plots/       PNGs para os slides
```
