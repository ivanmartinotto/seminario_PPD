# Especificação da apresentação

**Tema:** AI quantization e uso de Tensor Cores com CUDA C
**Disciplina:** Programação Paralela e Distribuída
**Duração:** 28 min de apresentação + perguntas (alvo: 26–28 min; teto: 30 min)
**Equipe:** 4 membros, 7 min cada
**Total de slides:** ~26 (cerca de 1 slide por minuto)

---

## 1. Visão geral

| Bloco | Membro | Tempo | Slides | Tema |
|---|---|---|---|---|
| 1 | Membro 1 | 0:00–7:00 | 7 | Motivação e formatos numéricos |
| 2 | Membro 2 | 7:00–14:00 | 7 | Tensor Cores: hardware e programação em CUDA C |
| 3 | Membro 3 | 14:00–21:00 | 6 | Mixed precision training e quantização |
| 4 | Membro 4 | 21:00–28:00 | 6 | Benchmarks na RTX 4060 e conclusão |

**Fio condutor:** "menos bits por número" → que formatos existem (M1) → que hardware os executa e como programá-lo (M2) → como treinar e servir modelos sem perder qualidade (M3) → quanto isso rende de fato numa GPU real (M4).

**Mensagem central (que todos devem saber repetir):** reduzir precisão troca exatidão numérica por throughput e memória; os Tensor Cores são o hardware que torna essa troca vantajosa, e as técnicas de mixed precision e quantização são o que mantém a exatidão aceitável.

---

## 2. Regras para todos

- **Cada slide tem uma ideia.** Título em forma de afirmação ("Acumular em FP16 dobra o throughput"), não de tema ("Acumulação").
- **Pouco texto, muita figura.** Diagramas de bits, diagramas de warp, gráficos dos benchmarks. Nada de parágrafos.
- **Números sempre com unidade e fonte.** Dado de artigo cita o artigo no rodapé; dado nosso diz "medido na RTX 4060".
- **Terminologia consistente:** usar sempre os mesmos termos (FP16, BF16, TF32, FP8 E4M3/E5M2, INT8, "acumulação em FP32", "Tensor Core", "warp", "fragment").
- **O material do professor é de 2017 (Volta).** Cada membro deve citar o que mudou desde então na sua parte (BF16, TF32, FP8, `mma.sync`, `wgmma`, relaxamento da regra dos múltiplos de 8 etc.). Isso mostra que fomos além dos links.
- **Transições:** cada membro fecha o seu bloco com uma frase que introduz o próximo (sugestões abaixo).
- **Ensaios:** pelo menos 2 ensaios completos cronometrados. Quem passar de 7:30 corta conteúdo, não fala mais rápido.

---

## 3. Membro 1: Motivação e formatos numéricos (0:00–7:00)

**Objetivo:** convencer a turma de que precisão é um recurso a ser gasto com cuidado e dar o vocabulário de formatos que o resto da apresentação usa.

| # | Título sugerido | Conteúdo | Visual |
|---|---|---|---|
| 1 | Capa | Tema, nomes, disciplina, data | — |
| 2 | Roteiro | As 4 partes e quem apresenta cada uma | Faixa de tempo com as 4 cores |
| 3 | Deep learning é, quase todo, multiplicação de matrizes | Camadas densas, convoluções e atenção viram GEMM; GEMM domina o tempo de treino e inferência | Diagrama camada → GEMM |
| 4 | Um LLM de 7B não cabe na nossa GPU, a não ser que usemos menos bits | 7B × 2 bytes ≈ 14 GB em FP16; ≈ 4 GB em INT4; a RTX 4060 tem 8 GB. Três ganhos: memória, banda e FLOPs por ciclo | Barras de memória vs. linha de 8 GB |
| 5 | Mixed precision ≠ quantização | Mixed precision: treino, ponto flutuante, pesos mestres em FP32. Quantização: inferência, inteiros ou FP8, escalas | Tabela de 2 colunas |
| 6 | Expoente compra faixa, mantissa compra precisão | FP32 (8/23), TF32 (8/10), BF16 (8/7), FP16 (5/10), FP8 E4M3 (4/3) e E5M2 (5/2), INT8. Faixa e épsilon de cada um | Diagrama de bits alinhado, colorido por campo |
| 7 | O FP16 estoura em 65.504 e perde gradientes pequenos | Overflow, underflow, subnormais; por que o BF16 existe (mesma faixa do FP32). Gancho para o loss scaling do Membro 3 | Reta numérica com as faixas de cada formato |

**Transição para o Membro 2:** "Sabemos o que são esses formatos. Agora: que hardware consegue fazer contas com eles de forma tão mais rápida?"

**Fontes:** guia de mixed precision da NVIDIA (formato FP16, seção 2.1); especificações IEEE 754; documentação do formato BF16 e do FP8 (artigo "FP8 Formats for Deep Learning", Micikevicius et al., 2022).

**Perguntas que o Membro 1 deve dominar:**
- Por que o BF16 dispensa loss scaling na maioria dos casos?
- Qual a diferença entre E4M3 e E5M2 e quando cada um é usado (forward vs. gradientes)?
- O que é um número subnormal e por que isso importa no FP16?

---

## 4. Membro 2: Tensor Cores, hardware e programação em CUDA C (7:00–14:00)

**Objetivo:** explicar o que um Tensor Core faz, como ele se encaixa no modelo de execução da GPU (warp) e como programá-lo em CUDA C. **É o bloco mais técnico e o mais ligado à disciplina.**

| # | Título sugerido | Conteúdo | Visual |
|---|---|---|---|
| 8 | Um CUDA core faz uma FMA; um Tensor Core faz uma multiplicação de matrizes | D = A×B + C; na Volta, matrizes 4×4×4, A e B em FP16, C e D em FP16 ou FP32; 64 FMAs por clock por Tensor Core | Diagrama da operação 4×4×4 |
| 9 | O Tensor Core é programado por warp, não por thread | Os 32 threads de um warp cooperam numa operação 16×16×16; cada thread guarda um pedaço dos fragments; o mapeamento elemento↔thread é opaco | Diagrama do warp com fragments distribuídos |
| 10 | Cada geração adicionou formatos | Volta (FP16) → Turing (INT8/INT4) → Ampere (TF32, BF16, esparsidade 2:4) → Ada (FP8) → Hopper (FP8, `wgmma`, TMA) → Blackwell (FP4/MX). RTX 4060 = Ada, sm_89, 4ª geração | Linha do tempo com formatos por geração |
| 11 | A API WMMA em 4 chamadas | `fragment<>`, `fill_fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync`; parâmetros de template (papel, forma, tipo, layout) | Código anotado (o kernel do benchmark K3, ≤ 20 linhas visíveis) |
| 12 | O kernel ingênuo deixa a maior parte do desempenho na mesa | Cada warp lê A e B direto da memória global; falta reuso via shared memory, `ldmatrix`, `cp.async` e double buffering. Mostrar o ganho de K3 → K4 (número do Membro 4) | Diagrama da hierarquia de memória com o caminho dos dados |
| 13 | Na prática, quase ninguém escreve WMMA na mão | Pilha: WMMA → PTX `mma.sync` → CUTLASS → cuBLAS/cuDNN; Hopper/Blackwell usam `wgmma`/`tcgen05` (warpgroup) | Pirâmide de abstração |
| 14 | Regras para o cuBLAS usar Tensor Cores | Dimensões e leading dimensions múltiplas de 8 (regra da era Volta), tipos suportados, opt-in de math mode; senão, fallback silencioso para CUDA cores. Resultados podem diferir do FP32 porque soma em ponto flutuante não é associativa | Checklist |

**Transição para o Membro 3:** "Temos hardware que multiplica em FP16 muito mais rápido. Mas se simplesmente trocarmos FP32 por FP16 no treino, o modelo diverge. Como resolver isso?"

**Fontes:** post "Programming Tensor Cores in CUDA 9" (NVIDIA Developer Blog); CUDA C++ Programming Guide (seção Warp Matrix Functions); PTX ISA (`mma.sync`); whitepapers das arquiteturas Volta, Ampere, Ada e Hopper; documentação do CUTLASS.

**Perguntas que o Membro 2 deve dominar:**
- Por que a operação é feita por warp e não por thread?
- Qual a relação entre `wmma::mma_sync` e a instrução SASS `HMMA`? (Mostrar o trecho do `cuobjdump` se o Membro 4 tiver gerado.)
- O que é intensidade aritmética e por que tiling em shared memory a aumenta?
- Por que o resultado com Tensor Cores não é bit a bit igual ao FP32?
- O que muda no `wgmma` do Hopper em relação ao `mma.sync`?

---

## 5. Membro 3: Mixed precision training e quantização (14:00–21:00)

**Objetivo:** mostrar as duas técnicas de software que tornam a precisão reduzida utilizável: mixed precision no treino e quantização na inferência.

| # | Título sugerido | Conteúdo | Visual |
|---|---|---|---|
| 15 | Mixed precision = 3 truques | Pesos mestres em FP32; loss scaling; operações sensíveis mantidas em FP32 (softmax, reduções grandes, estatísticas de batch norm, loss) | Fluxo do passo de treino com as cores de cada precisão |
| 16 | Loss scaling: multiplicar a loss para salvar os gradientes | Gradientes pequenos viram zero em FP16; escalar a loss antes do backward e desescalar antes do update. Estático vs. dinâmico (reduz o fator em overflow, aumenta após N passos sem overflow) | Histograma de gradientes vs. faixa do FP16, antes/depois do escalonamento. Se o B7 foi feito, gráfico real do fator de escala |
| 17 | Mixed precision rende até ~3×, sem perder acurácia | Números do guia da NVIDIA (ResNet-50: 3,47×; acurácia 76,67 vs. 76,49). Lei de Amdahl: metade do tempo acelerado 5× dá só 1,67× no total. AMP faz tudo isso automaticamente | Tabela curta + conta de Amdahl |
| 18 | Quantização mapeia reais para inteiros com uma escala | `q = round(x/s) + z`; simétrica vs. assimétrica; granularidade por tensor, por canal, por grupo; GEMM em INT8 acumula em INT32 e reaplica a escala | Diagrama da reta real → grade INT8 |
| 19 | PTQ ou QAT | PTQ: calibra em dados de amostra, rápido, perde mais. QAT: simula a quantização no treino (fake quant + straight-through estimator), mais caro, perde menos | Comparação em 2 colunas |
| 20 | LLMs: o gargalo é a banda — mas quantizar os pesos **não basta** | O decode é limitado por memória; W4A16 (GPTQ, AWQ) reduz bytes lidos por token. Outliers de ativação (SmoothQuant). FP8 como meio-termo. Tendência: microscaling (MXFP8/MXFP4). **Ver aviso do B6 abaixo** | `b6_llm.png` (prefill compute-bound, decode memory-bound, com teto de banda) |

> ### ⚠ O B6 refinou o slide 20 — leia antes de montá-lo
>
> O título original era *"o gargalo é a banda, então quantizar os pesos já basta"*. **Nossa medição confirma a premissa e refuta a conclusão:**
>
> - **Premissa confirmada:** em FP16 o decode atinge **83% do teto de banda** (67,6 de 81 tok/s possíveis lendo 3,09 GB de pesos a 250 GB/s). A geração token a token é mesmo um problema de memória.
> - **Conclusão refutada:** com `bitsandbytes`, INT8 e NF4 leem 1,73× e 2,68× menos bytes — e ficam **mais lentos** que o FP16 (20,3 e 58,5 contra 67,6 tok/s), em 14% e 27% dos seus próprios tetos.
> - **Por quê:** o `bitsandbytes` desquantiza os pesos para FP16 *antes* do GEMM, e essa sobrecarga consome a economia de banda. Reduzir bytes é **necessário, não suficiente** — é preciso um kernel que multiplique no formato quantizado ou funda a desquantização com o GEMM. **É exatamente para isso que existem GPTQ, AWQ, Marlin e exllama: eles não mudam o formato, mudam o kernel.**
>
> Isso é um ganho para a apresentação, não um problema: o Membro 3 passa a ter um dado próprio que explica *por que* a indústria investiu em kernels especializados, em vez de repetir a afirmação do artigo. Ver seção 9 do `RESULTS.md`.
>
> Se o professor perguntar "então quantizar não acelera?": acelera, com o kernel certo; o `bitsandbytes` resolve **caber na memória**, não **ser rápido**.

**Transição para o Membro 4:** "Até aqui, números de artigos. Agora, o que conseguimos medir numa GPU de notebook."

**Fontes:** guia "Mixed Precision Training" da NVIDIA (seções 2.3, 3 e 4); Micikevicius et al., "Mixed Precision Training" (ICLR 2018); Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (2018); Frantar et al., GPTQ (2022); Lin et al., AWQ (2023); Xiao et al., SmoothQuant (2022); especificação OCP Microscaling (MX).

**Perguntas que o Membro 3 deve dominar:**
- Por que manter uma cópia FP32 dos pesos? (Updates pequenos somados a pesos grandes se perdem em FP16.)
- Por que softmax e reduções grandes ficam em FP32?
- Por que quantizar só os pesos acelera o decode, mas pouco o prefill? (E por que, no nosso B6 com `bitsandbytes`, ele nem acelerou — ver aviso acima.)
- Quantização por canal vs. por tensor: qual o custo e qual o ganho?
- O que é o straight-through estimator?

---

## 6. Membro 4: Benchmarks na RTX 4060 e conclusão (21:00–28:00)

**Objetivo:** dar evidência experimental própria para o que os outros três disseram. **É o diferencial da apresentação.** O Membro 4 também coordena a execução dos benchmarks (ver `benchmarks_claude_code.md`) e repassa os números de que M2 e M3 precisam até o primeiro ensaio.

| # | Título sugerido | Conteúdo | Visual |
|---|---|---|---|
| 21 | Metodologia | GPU, driver, CUDA, clocks e potência medidos; warm-up, mediana de N execuções, 3 rodadas; FLOPs = 2MNK; validação contra referência FP64 | Tabela compacta de ambiente |
| 22 | Do kernel ingênuo ao cuBLAS: escada de GEMM | TFLOPS de K1 → K2 → K3 → K4 → cuBLAS FP32/TF32/FP16/INT8 em N=4096, com % do pico teórico | `b1_bar_4096.png` (+ `b1_roofline.png` se couber) |
| 23 | Acumular em FP32 custa metade do throughput na GeForce | Razão medida FP16-acc / FP32-acc; e o preço numérico disso | `b2_accum.png` + `b4_error_vs_k.png` lado a lado |
| 24 | O erro cresce com K, e o formato do acumulador decide quanto | Erro relativo vs. K para FP16/acc16, FP16/acc32, BF16; tabela de erro por formato | `b4_error_vs_k.png` ou tabela de B4 |
| 25 | A regra dos múltiplos de 8 ainda importa? + prova do Nsight | Resultado de B3 (com o nome do kernel escolhido) e tabela do Nsight mostrando instruções HMMA só nos kernels com Tensor Core | `b3_shapes.png` + tabela de B5 |
| 26 | Conclusão | Precisão × throughput × memória; os 3 números mais fortes que medimos; tendência (menos bits, escalas mais finas). Abrir para perguntas | 3 bullets grandes |

> **Decidido:** o B6 foi executado apenas na versão leve (Qwen2.5-1.5B em FP16 / INT8 / NF4). A demonstração do 7B foi **descartada** — ela custaria ~15 GB de download para render uma única frase, e o gancho do 7B já se sustenta pela aritmética do slide 4 (7B × 2 bytes ≈ 14 GB contra os 8 GB da placa). Por isso a conclusão (slide 26) **não** cita tokens/s de um 7B.
>
> Os números do B6 servem ao **slide 20 do Membro 3** (prefill vs decode, VRAM e perplexidade por formato), transformando em medição própria o que seria citação de artigo. O B7 foi feito, então o gráfico do fator de escala (`plots/b7_loss_scale.png`) vai para o **slide 16** do Membro 3. O slide 24 do Membro 4 **permanece** com o erro vs K (`plots/b4_error_vs_k.png`), que é mais didático.

**Fontes:** os nossos dados (`RESULTS.md`); whitepaper da Ada Lovelace para os picos teóricos.

**Perguntas que o Membro 4 deve dominar:**
- Por que vocês reportam mediana e não média?
- Por que o cuBLAS não chega a 100% do pico?
- Como garantir que o notebook não estava em throttling? (Mostrar a telemetria.)
- Como vocês calcularam o pico teórico?
- A diferença K3 → K4 vem de quê, exatamente?
- Por que a queda por violar múltiplos de 8 foi pequena/grande?

---

## 7. Divisão das perguntas (Q&A)

Quando o professor perguntar, **quem responde é o dono do assunto**, mesmo que a pergunta seja dirigida a outro membro. Combinar um sinal discreto para passar a palavra.

| Assunto | Responde |
|---|---|
| Formatos, IEEE 754, faixa dinâmica | Membro 1 |
| Arquitetura, warps, WMMA, PTX, cuBLAS | Membro 2 |
| Treino, loss scaling, quantização, LLMs | Membro 3 |
| Metodologia, números medidos, Nsight | Membro 4 |

---

## 8. Cronograma de preparação

| Prazo | Entrega | Responsável |
|---|---|---|
| D-10 | Benchmarks B0–B5 rodando; primeiros números | Membro 4 |
| D-8 | Rascunho dos slides de cada bloco | Todos |
| D-7 | Números finais repassados a M2 (K3 → K4) e M3 (se B7) | Membro 4 |
| D-5 | Slides unificados (mesmo template, mesmas cores por formato) | Membro 1 |
| D-4 | 1º ensaio cronometrado + rodada de perguntas difíceis entre nós | Todos |
| D-2 | 2º ensaio, cortes finais | Todos |

**Paleta fixa por formato** (igual à dos gráficos): FP32 cinza, TF32 azul-claro, FP16 azul, BF16 verde, INT8 laranja, FP8 roxo.

---

## 9. Referências

1. NVIDIA. *Train With Mixed Precision* (guia). https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html
2. NVIDIA Developer Blog. *Programming Tensor Cores in CUDA 9*. https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/
3. NADDOD. *Introduction to Tensor Cores in NVIDIA GPUs*. https://naddod.medium.com/introduction-to-tensor-cores-in-nvidia-gpus-ae2a79642733
4. NVIDIA. *CUDA C++ Programming Guide*, seção Warp Matrix Functions.
5. NVIDIA. *Parallel Thread Execution ISA* (`mma.sync`, `wgmma`).
6. NVIDIA. Whitepapers das arquiteturas Volta, Ampere, Ada Lovelace e Hopper.
7. Micikevicius et al. *Mixed Precision Training*. ICLR 2018.
8. Micikevicius et al. *FP8 Formats for Deep Learning*. 2022.
9. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018.
10. Frantar et al. *GPTQ*. 2022. · Lin et al. *AWQ*. 2023. · Xiao et al. *SmoothQuant*. 2022.
11. Open Compute Project. *OCP Microscaling Formats (MX) Specification*.