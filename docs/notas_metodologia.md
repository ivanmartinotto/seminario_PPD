# Notas de metodologia e decisões de implementação

Complementa o `RESULTS.md` com o "por quê" de cada escolha — material para as
perguntas do professor (seção 6 do `guia_apresentacao.md`).

## Por que mediana e não média

A GPU é de notebook, com teto de potência de 60 W e sem travamento de clock.
O clock de SM oscila sob carga (ver telemetria em `results/telemetry_*.csv`),
e eventos de throttling produzem alguns tempos muito altos. A média é
sensível a essas caudas; a mediana estima o comportamento típico. Reportamos
também o **mínimo** (melhor caso, perto do clock de boost) e o
**desvio-padrão** (quanto a máquina variou) — os três juntos descrevem a
distribuição melhor que qualquer um sozinho.

## Por que validar antes de medir

Um kernel errado pode ser arbitrariamente rápido: basta pular trabalho. Todo
kernel e toda variante de cuBLAS é comparada com uma referência **FP64 na GPU**
(kernel ingênuo em `double`, construído a partir dos mesmos dados FP32) antes
de entrar no laço de cronometragem; se o erro relativo de Frobenius passar da
tolerância do formato, o programa **aborta** com código 3.

Tolerâncias (`toleranceFor` em `common/gemm_data.h`): derivadas do épsilon de
cada formato com folga para o acúmulo em K. A tolerância do FP16 com
acumulador FP16 cresce com `sqrt(K)`, porque o erro de acumulação também cresce
— é exatamente o que o B4 mede.

## Por que o tempo exclui as cópias H2D/D2H

O objetivo é medir o **kernel**, não o barramento PCIe. Em um treino ou
inferência real os dados já estão na VRAM entre camadas. As cópias aparecem
só na preparação dos operandos, fora da região cronometrada.

## Como o pico teórico é calculado

`pico = fator × n_SMs × clock_SM`, com os fatores por SM por clock da tabela da
seção 2 do `RESULTS.md`. Duas armadilhas:

1. **Qual clock usar.** `cudaGetDeviceProperties` reporta 2,010 GHz, mas a
   telemetria registra picos de 2,475 GHz e uma mediana bem mais baixa sob
   carga sustentada. Usamos o **clock mediano medido com a GPU sob carga**
   (potência > 20 W), que é o único honesto para comparar com o throughput
   sustentado que medimos.
2. **Denso vs esparso.** Os números de marketing da NVIDIA frequentemente
   citam o pico com esparsidade estruturada 2:4, que é o dobro. Nossos
   kernels são densos, então usamos os fatores densos.

## O Nsight Compute trava os clocks — e isso muda a leitura dos números

`ncu` roda com `--clock-control base` por padrão: ele **trava os clocks da GPU**
na frequência base durante a profilagem. Consequências práticas:

- Os **tempos absolutos** do B5 não são comparáveis aos de B1/B2, que medem a
  GPU em operação livre (com o teto de 60 W e a oscilação de clock agindo).
- As **razões entre kernels** do B5, por outro lado, são mais limpas do que as
  de B1/B2, justamente por não terem a oscilação de clock embutida.

É isso que resolve a aparente contradição do B2: com clocks travados, a razão
entre acumulação FP16 e FP32 medida pelo Nsight é **1,93×** (e a ocupação do
pipe tensor, 95,6% contra 49,6%), praticamente o 2× que o hardware promete. Em
operação livre, a mesma razão cai para ~1,5×. O 2× existe no silício; o que o
consome é o orçamento de potência do notebook.

## Por que acumular em FP32 custa metade na GeForce

Nos Tensor Cores da linha GeForce (Ada), o caminho FP16×FP16→FP32 tem metade
do throughput do caminho FP16×FP16→FP16: 512 contra 1024 FLOPs por clock por
SM. Nas GPUs de datacenter (A100/H100) essa diferença não existe para o
acumulador FP32. O B2 mede a razão real em operação livre: ~1,5×. O B5, com clocks travados
pelo Nsight, mede 1,93× e mostra o pipe tensor em 95,6% (acc FP16) contra
49,6% (acc FP32). Ou seja: o 2× do hardware se confirma; o que o reduz em B2
é o teto de potência de 60 W, que não melhora quando o acumulador encolhe.

## Por que o erro cresce com K

`C[i][j]` é a soma de K produtos. Cada soma em ponto flutuante arredonda. Com
arredondamentos aproximadamente independentes, o erro acumulado cresce como
`sqrt(K)` (passeio aleatório); no pior caso, como `K`. O que decide a
constante é o **épsilon do acumulador**, não o da entrada:

- acumulador FP32 (eps ≈ 1,2e-7): o erro vem basicamente do arredondamento da
  *entrada* para FP16/BF16, e fica quase constante em K;
- acumulador FP16 (eps ≈ 9,8e-4): o erro de acumulação domina e cresce com K —
  é o que o gráfico `plots/b4_error_vs_k.png` mostra.

Esse é o argumento técnico para a regra de ouro do mixed precision: **entrada
em precisão reduzida, acumulação em FP32**.

## Quantas instruções de Tensor Core um GEMM executa

Um GEMM 4096³ faz 4096³ = 68 719 476 736 multiplicações-acumulação. Cada
instrução de Tensor Core cobre um bloquinho `m×n×k`, então o número de
instruções é simplesmente `4096³ / (m·n·k)`. Os contadores do Nsight batem
exatamente com essa conta:

| instrução | MACs | instruções em 4096³ | quem usa |
|---|---|---|---|
| `m16n8k8`  | 1 024 | 67 108 864 | cuBLAS FP16/BF16 (`s1688gemm`, `h1688gemm`) |
| `m16n8k16` | 2 048 | 33 554 432 | o nosso WMMA (`HMMA.16816` no SASS) |
| `m16n8k32` | 4 096 | 16 777 216 | INT8 (`i16832gemm`) e FP8 (sm_89) |

Isso também responde à pergunta "qual a relação entre `wmma::mma_sync` e a
instrução SASS `HMMA`": um `mma_sync` de forma 16×16×16 vira duas instruções
`HMMA.16816` (cada uma cobre n=8 dos 16), e o contador confirma o total.

## Por que o resultado com Tensor Core não é bit a bit igual ao FP32

Soma em ponto flutuante não é associativa. O cuBLAS divide a redução em K em
blocos, soma em ordem diferente da de um laço sequencial e usa FMA onde pode.
Mesmo em FP32 puro (C1 com `CUBLAS_COMPUTE_32F_PEDANTIC`) o resultado difere do
nosso kernel ingênuo nos últimos bits. Com entrada em FP16 há, além disso, o
arredondamento dos operandos.

## Por que o INT8 precisa de layout TN

O caminho IMMA do `cublasGemmEx` com `CUDA_R_8I`/`CUDA_R_32I` exige
`transa = CUBLAS_OP_T`, `transb = CUBLAS_OP_N` e dimensões/leading dimensions
múltiplas de 4. Guardamos `A` já transposta (`A8T`, K×M com ld=K) e chamamos
com `op_T`, o que recupera `A` e mantém `C = A·B` matematicamente idêntico.
O FP8 do cuBLASLt tem a mesma restrição de layout, mais os ponteiros de escala.

## Esquema de quantização usado

**Simétrica, por tensor, sem zero-point:**

```
scale_X = max|X| / Qmax        (Qmax = 127 para INT8, 448 para FP8 E4M3)
X_q     = round(X / scale_X)   (saturado em [-Qmax, Qmax])
C       ≈ (A_q · B_q) × scale_A × scale_B
```

Por tensor é o esquema mais simples e o que mais perde; por canal ou por grupo
perderia menos, ao custo de guardar mais escalas. Como as entradas aqui são
uniformes em [-1,1] e sem outliers, a diferença seria pequena — num LLM real,
com outliers de ativação, não seria (daí SmoothQuant, AWQ etc.).

## Limitações conhecidas

- **K4 exige tiles cheios**: `M % 128 == 0`, `N % 128 == 0`, `K % 32 == 0`.
  Fora disso o launcher o marca como não aplicável em vez de produzir
  resultado errado. Por isso K4 não aparece no B3 (formas 4095, 4097...).
- **K1 só vai até N = 4096**: em N = 8192 levaria minutos por repetição sem
  acrescentar informação.
- **Referência FP64 até N = 4096**: em N = 8192 o kernel ingênuo em `double`
  e a memória extra não se pagam; ali a referência é o C1 em FP32, o que está
  registrado na coluna `notes` do CSV.
