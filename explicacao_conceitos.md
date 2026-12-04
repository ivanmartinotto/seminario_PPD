# Guia do seminário: Quantização e Tensor Cores explicados do zero

Dec 3, 2026 · @Satoshi

## A ideia em uma frase

**Fazer contas com números "menores" (menos bits) deixa a IA muito mais rápida e mais leve, desde que exista um hardware feito para isso (os Tensor Cores) e técnicas que evitem que a precisão perdida estrague o resultado.** Todo o seminário é uma explicação dessa frase, em quatro partes.

Este guia segue a ordem da apresentação. Cada parte corresponde a um membro e explica o porquê de cada slide, não só o quê. Os números citados são os que medimos na RTX 4060 (do `RESULTS.md`), salvo quando a fonte é dita. Termos técnicos estão no glossário, no fim.

Uma analogia que serve para o seminário inteiro: imagine uma fábrica que precisa fazer bilhões de multiplicações. Você pode (1) usar números mais curtos, que ocupam menos espaço nas prateleiras e na esteira; (2) comprar máquinas especializadas que multiplicam um bloco inteiro de números de uma vez; e (3) criar regras de controle de qualidade para que os números curtos não gerem peças defeituosas. As partes 1, 2 e 3 são esses três itens. A parte 4 é a medição da fábrica funcionando.

O que você precisa saber de CUDA para acompanhar: que uma GPU roda milhares de threads em paralelo, que threads são agrupadas em blocos, que a memória global é grande e lenta e a shared memory é pequena e rápida, e que um kernel é a função que roda na GPU. Uma coisa nova que aparece bastante: o **warp**, que é um grupo de 32 threads que a GPU sempre executa juntas, na mesma instrução.

## Parte 1 — Por que usar menos bits (Membro 1, slides 1–7)

**Mensagem da parte:** quase todo o trabalho de uma rede neural é multiplicar matrizes, e cada número dessas matrizes custa memória, banda e tempo. Usar números menores barateia tudo isso, mas cada formato perde algo diferente.

### Quase tudo em IA é multiplicação de matrizes (slide 3)

Uma camada de rede neural recebe uma lista de números, multiplica por uma tabela de pesos e soma. Fazendo isso para muitos exemplos de uma vez, vira uma multiplicação de matriz por matriz, chamada **GEMM** (General Matrix Multiply): C = A × B. Convoluções e o mecanismo de atenção dos LLMs também são reescritos como GEMM. Por isso, quem acelera GEMM acelera a IA inteira.

O custo de uma GEMM é fácil de contar. Multiplicar uma matriz M×K por uma K×N exige M·N·K multiplicações e M·N·K somas, ou seja, **2·M·N·K operações (FLOPs)**. Para matrizes 4096×4096, isso dá cerca de 137 bilhões de operações. Essa fórmula aparece em todos os benchmarks.

### O gancho: um LLM de 7B não cabe na nossa GPU (slide 4)

Um modelo de 7 bilhões de parâmetros guarda 7 bilhões de números. Em FP16, cada número ocupa 2 bytes: 7 × 2 = **14 GB**. A RTX 4060 tem **8 GB**. Não cabe. Em INT4, cada número ocupa meio byte: cerca de **4 GB**. Cabe com folga.

Menos bits trazem três ganhos ao mesmo tempo:

1. **Memória:** o modelo ocupa menos espaço.
2. **Banda:** a GPU gasta menos tempo trazendo números da memória até as unidades de cálculo.
3. **Cálculo:** o hardware consegue fazer mais operações por ciclo com números pequenos (isso é a Parte 2).

### Mixed precision não é a mesma coisa que quantização (slide 5)

As duas técnicas usam menos bits, mas em momentos diferentes e de jeitos diferentes. Deixar isso claro logo cedo mostra domínio do assunto.

|  | Mixed precision | Quantização |
| --- | --- | --- |
| Quando | No **treino** do modelo | Na **inferência** (uso do modelo pronto) |
| Tipo de número | Ponto flutuante (FP16, BF16) | Inteiros (INT8, INT4) ou FP8 |
| Como funciona | Faz as contas pesadas em 16 bits, mas guarda uma cópia dos pesos em 32 bits | Converte os pesos (e às vezes as entradas) para poucos bits, usando um fator de escala |
| Objetivo | Treinar mais rápido, sem piorar o modelo | Rodar mais rápido e caber em menos memória |

### Como um número de ponto flutuante é guardado (slide 6)

Um número de ponto flutuante funciona como notação científica em binário: **sinal × mantissa × 2^expoente**. Pense em 6,02 × 10²³: o "6,02" é a mantissa (os dígitos significativos) e o "23" é o expoente (o tamanho).

- Mais bits de **expoente** = maior **faixa**: dá para representar números muito grandes e muito pequenos.
- Mais bits de **mantissa** = mais **precisão**: mais dígitos corretos.

Com um total fixo de bits, cada formato escolhe como dividir. Esse é o trade-off do slide.

| Formato | Bits totais | Expoente | Mantissa | Em uma frase |
| --- | --- | --- | --- | --- |
| FP32 | 32 | 8 | 23 | O padrão: muita faixa e muita precisão |
| TF32 | 19 (guardado em 32) | 8 | 10 | Truque dos Tensor Cores: faixa do FP32, precisão do FP16 |
| FP16 | 16 | 5 | 10 | Boa precisão, pouca faixa |
| BF16 | 16 | 8 | 7 | Mesma faixa do FP32, pouca precisão |
| FP8 E4M3 | 8 | 4 | 3 | Mais precisão, menos faixa (usado para pesos e ativações) |
| FP8 E5M2 | 8 | 5 | 2 | Mais faixa, menos precisão (usado para gradientes) |
| INT8 | 8 | — | — | Inteiro de −128 a 127; precisa de um fator de escala |

### O problema do FP16: estoura em 65.504 (slide 7)

Como o FP16 tem só 5 bits de expoente, o maior número que ele representa é **65.504**. Qualquer coisa acima vira "infinito" (**overflow**). No outro extremo, números muito pequenos, como 0,00000001, viram **zero** (**underflow**). Entre o menor número normal e o zero existem os **subnormais**, números que o formato ainda consegue guardar, mas perdendo dígitos.

Isso importa porque, no treino, os gradientes (as correções que o modelo aplica nos pesos) costumam ser números minúsculos. Em FP16, muitos viram zero e o modelo para de aprender. É esse problema que o Membro 3 resolve com o *loss scaling*.

O **BF16** foi criado justamente para fugir disso: ele tem os mesmos 8 bits de expoente do FP32, então a faixa é a mesma. Ele perde precisão (só 7 bits de mantissa), mas raramente estoura. Por isso quem treina em BF16 geralmente nem precisa de loss scaling. Nosso programa de demonstração (`b4_range_demo.txt`) mostra exatamente isso: um valor acima de 65.504 vira infinito em FP16 e continua finito em BF16.

**Transição:** "Sabemos o que são esses formatos. Agora: que hardware consegue fazer contas com eles tão mais rápido?"

## Parte 2 — Tensor Cores e como programá-los em CUDA C (Membro 2, slides 8–14)

**Mensagem da parte:** um Tensor Core é uma unidade de hardware que multiplica um pequeno bloco de matrizes inteiro numa só instrução. Ele é comandado pelo warp inteiro (32 threads juntas), e o desempenho real depende menos dele e mais de quão rápido o seu código consegue entregar dados a ele.

### CUDA core vs Tensor Core (slide 8)

Um **CUDA core** é a unidade de cálculo "comum" da GPU. Por ciclo, ele faz uma **FMA** (fused multiply-add): a × b + c, para um único número. É como um operário que faz uma conta por vez.

Um **Tensor Core** faz D = A × B + C onde A, B, C e D são **pequenas matrizes**. Na Volta (2017, a GPU do artigo do professor), as matrizes eram 4×4, com A e B em FP16 e C e D em FP16 ou FP32. Isso são 64 FMAs de uma vez, por ciclo, por Tensor Core. É como uma máquina que carimba uma folha inteira de contas de uma vez.

Por que isso é possível? Multiplicadores para números de 16 ou 8 bits são muito menores (em transistores) que para 32 bits. No mesmo pedaço de chip cabem muitos mais. É aqui que "menos bits" vira "mais velocidade".

### O Tensor Core é comandado pelo warp, não pela thread (slide 9)

Em CUDA "normal", você pensa em cada thread fazendo sua parte. Com Tensor Cores, isso muda: **as 32 threads de um warp cooperam numa única operação de matriz 16×16×16** (multiplicar um bloco 16×16 de A por um 16×16 de B e somar num 16×16 de C).

Cada thread guarda nos seus registradores um **pedaço** das matrizes. Essas matrizes distribuídas pelo warp se chamam **fragments**. Um detalhe importante: a CUDA **não diz** qual thread guarda qual elemento (o mapeamento é "opaco"). Você só pode carregar, multiplicar e salvar o fragment inteiro. Isso dá liberdade à NVIDIA para mudar o layout interno entre gerações sem quebrar seu código.

Por que por warp? Porque o warp já é a unidade que a GPU executa em conjunto. Uma operação de matriz precisa de muitos números de entrada ao mesmo tempo, e espalhá-los pelos registradores de 32 threads é a forma natural de juntar dados suficientes.

### Cada geração trouxe novos formatos (slide 10)

| Geração | Ano | Novidade principal |
| --- | --- | --- |
| Volta | 2017 | Primeiros Tensor Cores, FP16 |
| Turing | 2018 | INT8 e INT4 (inferência) |
| Ampere | 2020 | TF32, BF16, esparsidade 2:4 |
| Ada Lovelace | 2022 | FP8 — **é a nossa RTX 4060** (sm\_89, Tensor Cores de 4ª geração) |
| Hopper | 2022 | FP8, instrução `wgmma` (por grupo de 4 warps), TMA |
| Blackwell | 2024 | FP4 e formatos com microscaling (MX) |

A esparsidade 2:4 significa: se, em cada grupo de 4 pesos, 2 forem zero, o hardware pula esses zeros e roda até 2× mais rápido.

### O código: a API WMMA (slide 11)

WMMA (Warp Matrix Multiply-Accumulate) é a forma mais simples de usar Tensor Cores em CUDA C. São poucas chamadas, todas executadas pelo warp inteiro (por isso terminam em `_sync`: todas as 32 threads precisam chamar juntas).

1. `wmma::fragment<papel, 16, 16, 16, tipo, layout>` — declara um fragment. O papel diz se é a matriz A, a B ou o acumulador.
2. `wmma::fill_fragment(acc, 0.0f)` — zera o acumulador.
3. `wmma::load_matrix_sync(frag, ponteiro, ld)` — carrega um bloco 16×16 da memória para o fragment. `ld` (leading dimension) diz quantos elementos pular para ir de uma coluna à próxima.
4. `wmma::mma_sync(acc, a, b, acc)` — a conta em si: acc = a × b + acc, no Tensor Core.
5. `wmma::store_matrix_sync(ponteiro, acc, ld, layout)` — grava o resultado na memória.

Nosso kernel K3 (está no fim do `RESULTS.md`) faz assim: **cada warp calcula um bloco 16×16 da matriz C**. Ele percorre a dimensão K de 16 em 16; em cada passo, carrega um pedaço de A e um de B e chama `mma_sync`, acumulando. No fim, aplica C = α·acc + β·C e grava. É uma tradução quase direta do exemplo do post da NVIDIA.

Como provamos que isso vira Tensor Core de verdade: o compilador transformou `mma_sync` em instruções de máquina chamadas `HMMA.16816.F32` (encontramos 52 delas no binário). "HMMA" é a instrução de Tensor Core; "16816" quer dizer uma operação m16n8k16; "F32" quer dizer acumulação em FP32. Um `mma_sync` 16×16×16 vira duas dessas instruções.

### Por que o kernel ingênuo é lento (slide 12)

No K3, cada warp lê A e B **direto da memória global**, que é lenta. E vários warps leem os mesmos dados repetidamente: o warp que calcula o bloco (0,0) de C e o que calcula o bloco (0,1) leem a mesma faixa de A, cada um por conta própria. O Tensor Core passa a maior parte do tempo esperando dados chegarem.

O K4 resolve isso com técnicas clássicas de CUDA:

- **Tiling em shared memory:** o bloco de threads carrega um pedaço grande de A e de B (ex.: 128×128) para a shared memory uma vez, e todos os warps do bloco reutilizam esses dados.
- **`cp.async` + double buffering:** enquanto os Tensor Cores calculam com o pedaço atual, a próxima cópia já está acontecendo em segundo plano. Cálculo e transferência se sobrepõem.
- Outras técnicas que o cuBLAS também usa: `ldmatrix` (instrução que carrega fragments da shared memory de forma eficiente).

O resultado medido é o argumento mais forte desta parte: **K3 = 4,39 TFLOPS, K4 = 12,85 TFLOPS (2,93× mais rápido)**. E o Nsight mostrou o porquê: os dois kernels executam **exatamente o mesmo número de instruções HMMA** (33.554.432), mas o K4 mantém os Tensor Cores ocupados 32,6% do tempo, contra 11,3% do K3. O K4 não faz menos trabalho; ele **alimenta** os Tensor Cores mais rápido.

O conceito por trás disso é a **intensidade aritmética**: quantas operações você faz para cada byte trazido da memória. Reutilizar dados na shared memory aumenta essa razão.

### Na prática, quase ninguém escreve WMMA na mão (slide 13)

Existe uma pilha de ferramentas, da mais manual à mais pronta:

1. **WMMA** — a API que usamos; simples, mas limitada.
2. **PTX `mma.sync`** — a instrução de nível mais baixo, com controle total do layout dos registradores.
3. **CUTLASS** — biblioteca de templates C++ da NVIDIA para escrever GEMMs rápidas sem começar do zero.
4. **cuBLAS / cuDNN** — bibliotecas prontas; você só chama `cublasGemmEx`.

O nosso melhor kernel (K4) chegou a **76% do cuBLAS** no mesmo formato, o que é bom para um kernel escrito à mão. Nas GPUs mais novas (Hopper, Blackwell) a instrução mudou para `wgmma`/`tcgen05`, que trabalham com 4 warps juntos (um "warpgroup") e leem direto da shared memory.

### A regra dos múltiplos de 8 (slide 14)

O post de 2017 dizia: para o cuBLAS usar Tensor Cores, as dimensões da matriz precisam ser múltiplas de 8; senão, ele volta silenciosamente para os CUDA cores. **Nossa medição mostrou que isso mudou.**

Com dimensões que não são múltiplas de 8 (ex.: 4097), o cuBLAS **continuou usando Tensor Cores**. O que mudou foi **qual** kernel ele conseguiu escolher. Com 4096, ele usa um kernel que lê 8 elementos por vez (`ldg8`, leitura vetorizada). Com 4097, os dados ficam desalinhados na memória, e ele precisa de um kernel que lê 1 elemento por vez (`align1`). Resultado: **17,68 → 12,40 TFLOPS, queda de cerca de 30%.**

A frase para o slide: **a regra deixou de ser "usa ou não usa Tensor Core" e virou "qual kernel de Tensor Core você consegue".**

Outro ponto do slide: o resultado com Tensor Cores não é idêntico, bit a bit, ao resultado em FP32. Em ponto flutuante, (a + b) + c pode dar diferente de a + (b + c), por causa do arredondamento. Kernels diferentes somam em ordens diferentes.

**Transição:** "Temos hardware que multiplica em FP16 muito mais rápido. Mas se trocarmos FP32 por FP16 no treino, o modelo diverge. Como resolver isso?"

## Parte 3 — Treinar e usar modelos com menos bits (Membro 3, slides 15–20)

**Mensagem da parte:** trocar FP32 por FP16 "na marra" quebra o modelo. Mixed precision (no treino) e quantização (no uso) são os conjuntos de truques que mantêm a qualidade. E nossa medição mostrou que, em LLMs, reduzir bytes sozinho não basta: o kernel também precisa ser feito para o formato.

### Mixed precision = 3 truques (slide 15)

1. **Pesos mestres em FP32.** O modelo guarda uma cópia dos pesos em FP32. As contas pesadas (forward e backward) usam uma cópia em FP16, mas a atualização é aplicada na cópia FP32. Motivo: a atualização de um peso costuma ser minúscula perto do próprio peso. Em FP16, somar 1,0 + 0,0001 pode dar exatamente 1,0, porque não há dígitos suficientes para guardar a diferença. A atualização some.
2. **Loss scaling** (próximo slide), para os gradientes pequenos não virarem zero.
3. **Operações sensíveis ficam em FP32.** Somas de milhares de números, softmax, estatísticas de batch normalization e o cálculo da loss. Somar muitos números em FP16 acumula erro de arredondamento e pode estourar o limite de 65.504.

No PyTorch, tudo isso se chama **AMP** (Automatic Mixed Precision): `torch.autocast` escolhe a precisão de cada operação e `GradScaler` cuida do loss scaling. São poucas linhas de código.

### Loss scaling: multiplicar para salvar os gradientes (slide 16)

O problema: muitos gradientes são tão pequenos que, em FP16, viram zero (underflow, Parte 1). A solução é uma ideia simples:

1. Antes do backward, **multiplica a loss** por um número grande, como 65.536. Pela regra da cadeia, todos os gradientes saem multiplicados pelo mesmo fator e sobem para uma faixa onde o FP16 consegue representá-los.
2. Antes de atualizar os pesos, **divide os gradientes** pelo mesmo fator, voltando ao valor correto (já em FP32, onde não há mais risco).

Como escolher o fator? Na versão **dinâmica** (a do PyTorch), começa-se com um fator alto. Se algum gradiente estourar (virar infinito), aquele passo é descartado e o fator cai pela metade. Se passar um certo número de passos sem estouro, o fator dobra. Ele se ajusta sozinho.

O que medimos (B7): **no treino real, o mecanismo nunca precisou agir.** Em 585 iterações, nenhum estouro, e o fator ficou parado em 65.536. Os gradientes da nossa rede cabiam no FP16. Para mostrar o mecanismo, rodamos uma execução **propositalmente forçada**, com fator inicial absurdo (2^39): houve 26 reduções e 6 aumentos até estabilizar perto de 2^19. O gráfico `b7_loss_scale.png` mostra isso. Importante dizer na apresentação que o painel da direita é uma demonstração forçada, não o treino normal.

### Quanto rende (slide 17)

O guia da NVIDIA reporta **ResNet-50 3,47× mais rápida**, com acurácia praticamente igual (76,67% em FP32 contra 76,49% em mixed precision).

Nós medimos com uma ResNet-18 no CIFAR-10 (B7), com o TF32 desligado no FP32 para a comparação ser justa:

| Regime | Imagens/s | Ganho | VRAM de pico |
| --- | --- | --- | --- |
| FP32 puro | 963 | 1,00× | 3,43 GiB |
| AMP FP16 | 3.724 | **3,87×** | 1,43 GiB |
| AMP BF16 | 3.603 | **3,74×** | 0,78 GiB |

Cuidado com a acurácia: os três ficaram entre 76,7% e 80,5%, mas foi uma só execução de 3 épocas. Essa diferença está dentro da variação normal entre execuções. O que os dados sustentam é "nenhum divergiu nem perdeu qualidade de forma grosseira", e não "um formato treina melhor".

A **Lei de Amdahl** explica por que o ganho total nunca é o ganho do Tensor Core: só a parte do tempo que usa GEMM fica mais rápida. Se metade do tempo for acelerada 5×, o total melhora só 1,67× (1 ÷ (0,5 + 0,5/5)). Por isso as operações fora dos Tensor Cores também importam.

### Quantização: números reais viram inteiros com uma escala (slide 18)

Quantizar é mapear uma faixa de números reais para uma grade de inteiros. Com INT8, há só 256 valores possíveis (−128 a 127). A fórmula:

```latex
q = \mathrm{round}(x / s) + z
```

- **s (escala):** o "tamanho do degrau". Se os pesos vão de −2,54 a 2,54, s = 2,54 / 127 = 0,02. Cada inteiro representa um passo de 0,02.
- **z (zero-point):** um deslocamento, usado quando a faixa não é simétrica em torno de zero (quantização **assimétrica**). Na **simétrica**, z = 0.

Para voltar ao valor real: x ≈ s · (q − z). O erro é, no máximo, meio degrau.

**Granularidade:** a escala pode ser uma só para o tensor inteiro (**por tensor**), uma por canal ou linha (**por canal**) ou uma a cada bloco de, digamos, 64 pesos (**por grupo**). Escalas mais finas erram menos, porque um único valor muito grande não estraga a escala de todos os outros, mas custam mais memória e mais contas. No nosso B4 usamos INT8 simétrico por tensor.

**Como a GEMM em INT8 funciona:** multiplica inteiros de 8 bits, soma em inteiros de 32 bits (para não estourar) e, no fim, multiplica o resultado por s\_A × s\_B para voltar à escala real.

### PTQ ou QAT (slide 19)

|  | PTQ (Post-Training Quantization) | QAT (Quantization-Aware Training) |
| --- | --- | --- |
| Ideia | Quantiza o modelo depois de treinado | Simula a quantização durante o treino |
| Como | Roda alguns dados de amostra (**calibração**) para medir as faixas e escolher as escalas | Insere "fake quant" (arredonda e desarredonda) no forward; o modelo aprende a conviver com o erro |
| Custo | Minutos | Um novo treino (ou ajuste fino) |
| Qualidade | Perde mais, especialmente com poucos bits | Perde menos |

O **straight-through estimator (STE)** é o truque que viabiliza o QAT: o arredondamento tem derivada zero em quase todo lugar, o que mataria o treino. O STE simplesmente finge, no backward, que o arredondamento é a função identidade (derivada 1).

### LLMs: o gargalo é a banda, mas quantizar não basta (slide 20)

Em um LLM, gerar texto tem duas fases:

- **Prefill:** o modelo lê o prompt inteiro (ex.: 512 tokens) de uma vez. São GEMMs grandes, limitadas por **cálculo**.
- **Decode:** o modelo gera um token por vez. Para cada token, precisa **reler todos os pesos** da memória para fazer pouquíssima conta. É limitado por **banda de memória**.

Daí sai um teto fácil de calcular: **tokens/s ≤ banda ÷ tamanho dos pesos.** Com 250 GB/s (medido no B0) e 3,09 GB de pesos em FP16, o teto é cerca de 81 tokens/s.

A ideia original do slide era: "se o decode depende da banda, ler menos bytes (pesos em 4 bits) já acelera". Nós testamos isso (B6, Qwen2.5-1.5B com a biblioteca `bitsandbytes`):

| Formato | Pesos | Decode | Teto teórico | % do teto | Perplexidade |
| --- | --- | --- | --- | --- | --- |
| FP16 | 2,88 GiB | **67,6 tok/s** | 81 tok/s | **83%** | 9,54 |
| INT8 | 1,66 GiB | 20,3 tok/s | 140 tok/s | 14% | 9,59 (+0,5%) |
| NF4 (4 bits) | 1,07 GiB | 58,5 tok/s | 217 tok/s | 27% | 10,30 (+8,0%) |

Como ler: o FP16 chega a 83% do teto, ou seja, a **premissa está confirmada**, o decode é mesmo limitado por banda. Mas INT8 e NF4, mesmo lendo 1,7× e 2,7× menos bytes, ficaram **mais lentos** que o FP16. A **conclusão estava errada**.

Por quê? O `bitsandbytes` **converte os pesos de volta para FP16 antes de multiplicar**. Essa conversão custa mais tempo do que a economia de banda. Para o ganho aparecer, é preciso um kernel que multiplique direto no formato quantizado, ou que faça a conversão dentro do próprio kernel de GEMM, sem passar pela memória. É para isso que existem GPTQ, AWQ, Marlin e exllama: eles não mudam o formato, mudam o kernel.

A frase para o slide: **reduzir bytes é necessário, mas não suficiente.** O `bitsandbytes` resolve o problema de **caber na memória**, não o de **ser rápido**. E a perplexidade (quanto o modelo "se surpreende" com texto real; menor é melhor) mostra o custo de qualidade: INT8 é praticamente de graça, 4 bits custa cerca de 8%.

Outros termos do slide: **outliers de ativação** são valores raros e enormes nas entradas das camadas, que estragam a escala de quantização; o **SmoothQuant** os "transfere" das ativações para os pesos. O **microscaling (MX)** é a tendência atual: blocos pequenos de 32 números, cada um com sua própria escala.

**Transição:** "Até aqui, a maior parte foram números de artigos. Agora, o que medimos numa GPU de notebook."

## Parte 4 — O que medimos e como ler cada número (Membro 4, slides 21–26)

**Mensagem da parte:** os números medidos confirmam a teoria das partes anteriores, e os pontos onde a confirmam só pela metade são os mais interessantes de apresentar.

### Metodologia: por que confiar nos números (slide 21)

- **O que é medido:** só o tempo do kernel na GPU, com `cudaEvent`, sem as cópias entre CPU e GPU.
- **Aquecimento e repetição:** 20 execuções descartadas, depois pelo menos 80 medidas ou 4 segundos por ponto, e tudo repetido em 3 rodadas separadas. A janela começou menor (5/20/1 s) e foi ampliada porque a variação estava alta; os dados da janela curta foram guardados.
- **Mediana, não média:** se uma execução pegou a GPU num momento de clock baixo, a média é puxada por esse ponto. A mediana ignora esses extremos.
- **Validação:** todo kernel teve o resultado comparado com uma referência em FP64 antes de ser cronometrado. Um kernel rápido e errado não vale nada.
- **O notebook trabalha no limite:** 87 °C e 46 W de um teto de 60 W. O clock real sob carga foi **1,56 GHz**, só 78% dos 2,01 GHz de catálogo.

Esse último ponto define o **pico teórico**: pico = (operações por ciclo por SM) × 24 SMs × clock. Usamos o clock **medido**, porque usar o de catálogo inflaria o denominador e faria nossos percentuais parecerem piores do que são. Os fatores por SM vêm do whitepaper da arquitetura Ada.

### A escada de GEMM (slide 22)

Todos os resultados para matrizes 4096×4096. "% do pico" compara cada kernel com o máximo teórico **do seu próprio formato**.

| Kernel | O que é | TFLOPS | % do pico | Como ler |
| --- | --- | --- | --- | --- |
| K1 | FP32 ingênuo, 1 thread por elemento | 0,57 | 6% | Ponto de partida |
| K2 | FP32 com tiling em shared memory | 2,22 | 23% | 3,9× sobre o K1 só com reuso de dados |
| C1 | cuBLAS FP32 puro | 3,72 | 39% | O teto realista dos CUDA cores aqui |
| K3 | WMMA ingênuo (FP16) | 4,39 | 23% | Tensor Core já ganha do melhor FP32, mesmo mal alimentado |
| C2 | cuBLAS TF32 | 9,19 | 96% | Tensor Core com entrada FP32: 2,5× o C1 |
| K4 | WMMA com tiling e `cp.async` | 12,85 | 67% | 2,9× sobre o K3; 76% do cuBLAS |
| C3 | cuBLAS FP16, acumula em FP32 | 16,92 | 88% |  |
| C5 | cuBLAS BF16, acumula em FP32 | 18,67 | 97% |  |
| C4 | cuBLAS FP16, acumula em FP16 | 22,42 | 58% | Veja o slide 23 |
| C7 | cuBLASLt FP8 E4M3 | 35,68 | 93% |  |
| C6 | cuBLAS INT8 (TOPS) | 59,95 | 78% | 105× o K1 |

A história da tabela em uma frase: **do kernel mais simples ao INT8 no cuBLAS há um fator de 100×, e ele vem de duas fontes: menos bits (formato) e código que alimenta bem o hardware (reuso de dados).** K1→K2 e K3→K4 mostram a segunda fonte; C1→C2→C3→C7→C6 mostram a primeira.

O gráfico `b1_roofline.png` é a versão visual disso. O **roofline** é um gráfico com dois tetos: um inclinado (limite da memória) e um horizontal (limite de cálculo). Kernels com pouca reutilização de dados ficam presos no teto inclinado; os bons chegam ao horizontal.

### Acumular em FP32 custa caro na GeForce (slide 23)

Nas GPUs GeForce, a NVIDIA limita os Tensor Cores: acumular em FP32 roda na **metade** da velocidade de acumular em FP16 (512 contra 1024 operações por ciclo por SM). Nas placas de data center, isso não acontece.

O que medimos: com o cuBLAS, acumular em FP16 foi **1,56× mais rápido**, não 2×. Para descobrir por quê, olhamos o Nsight, que trava os clocks durante a análise. Com clock travado, a razão foi **1,93×**, quase os 2× do hardware. Ou seja, **o 2× existe; quem o come é o limite de 60 W do notebook**: o kernel mais rápido puxa mais potência, a GPU baixa o clock, e o ganho cai para 1,5×.

Nos nossos kernels WMMA ingênuos (K3 e K3h), a razão foi **1,00×**: eles estão tão presos esperando memória que o Tensor Core não é o gargalo. Mudar o acumulador não muda nada. **O ganho de acumular em FP16 só aparece quando o kernel já é bom o bastante para ser limitado pelo Tensor Core.**

E o preço: acumular em FP16 aumenta o erro de 0,026% para 0,33% (em N=4096). É o próximo slide.

### O erro cresce com K, e o acumulador decide quanto (slide 24)

O erro foi medido como **erro relativo** (a diferença total para a resposta exata em FP64, dividida pelo tamanho da resposta). K é o número de produtos somados para formar cada elemento de C.

Erro relativo por formato, com N=1024:

| Formato | Erro relativo | Por que |
| --- | --- | --- |
| FP32 puro | 0,00002% | Referência de "quase exato" |
| TF32 e FP16 (acumula FP32) | 0,026% | Os dois têm 10 bits de mantissa na entrada; o erro vem só de arredondar a entrada |
| FP16 (acumula FP16) | 0,17% | Agora a soma também perde dígitos |
| BF16 (acumula FP32) | 0,21% | Só 7 bits de mantissa: cerca de 8× o erro do FP16 |
| INT8 | 0,56% | 256 níveis por tensor inteiro |

O experimento mais didático é o de variar K (de 256 a 65.536):

- **Acumulando em FP32**, o erro fica **parado** em 0,026% mesmo com 256× mais termos na soma. O acumulador tem dígitos de sobra.
- **Acumulando em FP16 no nosso kernel K3h**, o erro cresce **15×**. A teoria de soma de erros aleatórios (passeio aleatório) prevê √256 = 16×. Bateu.
- **Acumulando em FP16 no cuBLAS**, o erro cresce só **5,7×**. Uma explicação provável, que vale confirmar antes de afirmar: o cuBLAS divide a soma em blocos e soma os blocos depois, o que reduz o erro acumulado.

### A regra dos múltiplos de 8 e a prova do Nsight (slide 25)

O resultado do B3 já foi explicado na Parte 2: sem múltiplo de 8, o cuBLAS **continua** usando Tensor Core, mas cai para um kernel com leitura desalinhada, e perde cerca de 30%.

O Nsight Compute é a ferramenta de profiling da NVIDIA, que lê contadores de hardware da GPU. Ele conta **quantas instruções de Tensor Core** cada kernel executou:

- K1, K2, cuBLAS FP32 e a referência FP64: **zero**. É o controle negativo: eles usam só CUDA cores, como esperado.
- Todos os kernels de Tensor Core: contagens altas, e **previsíveis**. Uma GEMM 4096³ tem 68,7 bilhões de multiplica-soma. Dividindo pelo tamanho de cada instrução, sai exatamente o número que o Nsight contou:

| Instrução | Multiplica-somas por instrução | Esperado | Medido | Quem usa |
| --- | --- | --- | --- | --- |
| m16n8k8 | 1.024 | 67.108.864 | 67.108.864 | cuBLAS FP16 e BF16 |
| m16n8k16 | 2.048 | 33.554.432 | 33.554.432 | Nossos kernels WMMA (K3, K4) |
| m16n8k32 | 4.096 | 16.777.216 | 16.777.216 | cuBLAS INT8 e FP8 |

Isso fecha o ciclo: o código WMMA (slide 11) vira a instrução `HMMA.16816` (SASS), e o contador de hardware confirma a contagem exata.

### Conclusão (slide 26)

Três números para fechar:

1. **105×:** de um kernel FP32 ingênuo (0,57 TFLOPS) ao cuBLAS INT8 (60 TOPS) na mesma GPU de notebook.
2. **3,87×:** treino de uma ResNet-18 com AMP FP16 contra FP32, com 2,4× menos memória.
3. **Mais lento:** o LLM com pesos em 4 bits ficou mais lento que em FP16, porque reduzir bytes sem o kernel certo não basta.

A mensagem final: precisão, velocidade e memória são um trade-off, e a tendência da indústria é seguir para menos bits com escalas cada vez mais finas (FP8, FP4, MX).

### Cuidados ao apresentar os números

- Nos tamanhos pequenos (N ≤ 2048), a variação entre rodadas passa de 5%, porque o clock da GPU oscila e chamadas muito curtas pegam momentos diferentes. Destaque sempre N ≥ 4096, onde a variação é de cerca de 3,4%.
- Na tabela do B2, a linha N=8192 tem erro "−1,00": significa que o erro não foi calculado nesse tamanho. Não mostre esse valor no slide.
- Os tempos do Nsight não são comparáveis aos do B1, porque o Nsight trava o clock. Compare só as razões entre kernels.

## Perguntas difíceis, com respostas simples

As perguntas abaixo são as que o guia prevê. Entre parênteses, quem responde.

**Por que o BF16 dispensa loss scaling? (M1)** Porque ele tem os mesmos 8 bits de expoente do FP32, então representa os mesmos números minúsculos. Os gradientes pequenos não viram zero.

**Qual a diferença entre E4M3 e E5M2? (M1)** E4M3 tem mais precisão e menos faixa; é usado para pesos e ativações. E5M2 tem mais faixa e menos precisão; é usado para gradientes, que variam muito de tamanho.

**O que é um subnormal? (M1)** Um número menor que o menor número "normal" do formato, que ainda pode ser guardado, mas com menos dígitos corretos. No FP16, onde a faixa é curta, muitos gradientes caem nessa zona.

**Por que o Tensor Core trabalha por warp e não por thread? (M2)** Porque uma operação de matriz precisa de muitos dados ao mesmo tempo, e o warp (32 threads executando juntas) é a unidade natural para juntar esses dados nos registradores.

**Qual a relação entre `mma_sync` e `HMMA`? (M2)** `mma_sync` é a chamada em CUDA C. O compilador a transforma em instruções de máquina `HMMA`. No nosso binário, cada `mma_sync` 16×16×16 virou duas `HMMA.16816.F32`, e o Nsight contou exatamente o número esperado.

**O que é intensidade aritmética? (M2)** Quantas operações se fazem para cada byte lido da memória. Tiling em shared memory aumenta essa razão porque cada byte trazido é usado por vários warps.

**Por que o resultado com Tensor Core não é igual ao FP32? (M2)** Porque as entradas são arredondadas para 16 bits e porque soma em ponto flutuante não é associativa: somar em outra ordem dá um resultado ligeiramente diferente.

**O que o `wgmma` muda? (M2)** No Hopper, a instrução passa a ser executada por 4 warps juntos (um warpgroup), lendo os operandos direto da shared memory e rodando de forma assíncrona. Isso permite tiles maiores e mais sobreposição de cálculo com cópia.

**Por que manter pesos mestres em FP32? (M3)** Porque a atualização de um peso costuma ser muito menor que o peso. Em FP16, a soma arredonda e a atualização desaparece.

**Por que quantizar só os pesos acelera o decode e pouco o prefill? (M3)** O decode é limitado por banda: ler menos bytes ajuda. O prefill é limitado por cálculo, e converter os pesos só adiciona trabalho. No nosso teste com `bitsandbytes`, nem o decode acelerou, porque a conversão para FP16 antes do GEMM custou mais que a economia de banda.

**Então quantizar não acelera? (M3)** Acelera, com o kernel certo (GPTQ, AWQ, Marlin, exllama), que multiplica no formato quantizado ou converte dentro do GEMM. O `bitsandbytes` resolve caber na memória, não ser rápido.

**Por tensor ou por canal? (M3)** Por canal usa uma escala para cada canal. Custa um pouco mais de memória e de contas, mas um canal com valores grandes não estraga a precisão de todos os outros.

**Por que mediana e não média? (M4)** Porque a GPU de notebook oscila de clock; algumas execuções pegam um momento ruim. A mediana não é puxada por esses extremos.

**Por que o cuBLAS não chega a 100% do pico? (M4)** Porque sempre há custo fora do Tensor Core: carregar dados, sincronizar, gravar o resultado, e o clock caindo por limite de potência. 88% a 97% é um resultado excelente.

**Como garantir que não houve throttling? (M4)** Não garantimos que não houve; medimos. A telemetria registrou clock, potência e temperatura a cada 200 ms, e os picos teóricos usam o clock medido sob carga (1,56 GHz). As três rodadas tiveram telemetria praticamente idêntica.

**De onde vem o ganho de K3 para K4? (M4)** Só de reuso de dados. Os dois executam o mesmo número de instruções de Tensor Core; o K4 mantém o Tensor Core ocupado 2,9× mais tempo porque os dados chegam pela shared memory, com cópia em segundo plano.

## Glossário

| Termo | Significado |
| --- | --- |
| AMP | Automatic Mixed Precision: o recurso do PyTorch que aplica mixed precision sozinho |
| Acumulador | A variável onde a soma dos produtos vai sendo guardada; pode ser FP16 ou FP32 |
| Banda de memória | Quantos bytes por segundo a GPU consegue ler e escrever na memória (medimos 250 GB/s) |
| Calibração | Rodar dados de amostra num modelo para medir faixas de valores e escolher escalas de quantização |
| cp.async | Instrução que copia da memória global para a shared memory em segundo plano |
| cuBLAS / cuBLASLt | Bibliotecas de álgebra linear da NVIDIA; o Lt dá mais controle e suporta FP8 |
| CUTLASS | Biblioteca de templates C++ da NVIDIA para escrever GEMMs rápidas |
| Decode / prefill | As duas fases de um LLM: gerar um token por vez / ler o prompt inteiro de uma vez |
| FLOPs / TFLOPS | Operações de ponto flutuante / trilhões delas por segundo. TOPS é o equivalente para inteiros |
| FMA | Fused multiply-add: a × b + c numa só operação |
| Fragment | Um bloco de matriz espalhado pelos registradores das 32 threads de um warp |
| GEMM | Multiplicação geral de matrizes, C = A × B (com escalas α e β) |
| HMMA / IMMA | Instruções de máquina de Tensor Core para ponto flutuante / inteiros |
| Leading dimension (ld) | Quantos elementos pular na memória para passar de uma coluna à próxima |
| Lei de Amdahl | O ganho total é limitado pela parte do programa que não foi acelerada |
| Loss scaling | Multiplicar a loss antes do backward para que gradientes pequenos não virem zero em FP16 |
| Mantissa / expoente | Os dígitos significativos / a ordem de grandeza de um número de ponto flutuante |
| NF4 | Formato de 4 bits do bitsandbytes, com níveis distribuídos para pesos com distribuição normal |
| Nsight Compute | Ferramenta da NVIDIA que lê contadores de hardware de cada kernel |
| Overflow / underflow | Número grande demais vira infinito / pequeno demais vira zero |
| Perplexidade | Medida de qualidade de um modelo de linguagem; menor é melhor |
| Pico teórico | Máximo de operações por segundo que o hardware consegue, pela especificação |
| PTQ / QAT | Quantizar depois do treino / treinar já simulando a quantização |
| PTX / SASS | A linguagem intermediária da GPU / o código de máquina real |
| Roofline | Gráfico com o teto de memória e o teto de cálculo, usado para ver o que limita um kernel |
| Shared memory | Memória pequena e rápida, compartilhada pelas threads de um bloco |
| SM | Streaming Multiprocessor: o "núcleo" da GPU; a RTX 4060 Laptop tem 24 |
| STE | Straight-through estimator: finge que o arredondamento tem derivada 1 no backward |
| Tensor Core | Unidade de hardware que faz uma multiplicação de pequenas matrizes por instrução |
| Throttling | Redução automática de clock por temperatura ou limite de potência |
| Tiling | Dividir as matrizes em blocos e carregá-los na shared memory para reutilizar dados |
| Warp | Grupo de 32 threads que a GPU executa juntas, na mesma instrução |
| WMMA | Warp Matrix Multiply-Accumulate: a API de CUDA C para usar Tensor Cores |
| Zero-point / escala | Os dois parâmetros que convertem um número real em inteiro na quantização |
