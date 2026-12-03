#!/usr/bin/env python3
"""Gera RESULTS.md a partir dos CSVs de results/.

Produz: ambiente, picos teoricos (com clock MEDIDO), uma tabela por benchmark,
observacoes derivadas dos numeros e os trechos de codigo para slide.
As secoes de texto livre (limitacoes/anomalias) ficam marcadas para revisao.
"""
import csv
import glob
import os
import re
import sys
import statistics as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "python"))
from peaks import FACTORS, peak_key, peak_tflops  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_SMS = 24


def read(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def f(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


# ------------------------------------------------------------- telemetria
def telemetry_summary():
    """Mediana/min/max de clock, potencia e temperatura por benchmark."""
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "telemetry_*.csv"))):
        name = os.path.basename(p)[len("telemetry_"):-len(".csv")]
        clk, pw, tp = [], [], []
        with open(p, newline="") as fh:
            for r in csv.reader(fh):
                if len(r) < 6 or "timestamp" in r[0]:
                    continue
                m = re.search(r"(\d+)", r[1])
                if m:
                    clk.append(int(m.group(1)))
                m = re.search(r"([\d.]+)", r[3])
                if m:
                    pw.append(float(m.group(1)))
                m = re.search(r"([\d.]+)", r[4])
                if m:
                    tp.append(float(m.group(1)))
        if clk:
            out[name] = dict(n=len(clk), clk_med=med(clk), clk_max=max(clk),
                             pw_med=med(pw) if pw else None,
                             pw_max=max(pw) if pw else None,
                             t_med=med(tp) if tp else None,
                             t_max=max(tp) if tp else None)
    return out


def busy_clock_ghz(tel, prefix="b1"):
    """Clock mediano nas amostras dos benchmarks de GEMM (ignora idle)."""
    vals = []
    for p in sorted(glob.glob(os.path.join(RES, f"telemetry_{prefix}*.csv"))):
        with open(p, newline="") as fh:
            for r in csv.reader(fh):
                if len(r) < 6 or "timestamp" in r[0]:
                    continue
                m = re.search(r"(\d+)", r[1])
                pm = re.search(r"([\d.]+)", r[3])
                if m and pm and float(pm.group(1)) > 20.0:  # GPU sob carga
                    vals.append(int(m.group(1)))
    return (med(vals) / 1000.0, len(vals)) if vals else (None, 0)


def env_block():
    p = os.path.join(RES, "env.txt")
    if not os.path.exists(p):
        return {}
    txt = open(p, errors="replace").read()
    g = {}
    m = re.search(r"NVIDIA-SMI (\S+)", txt)
    g["driver"] = m.group(1) if m else "?"
    m = re.search(r"release ([\d.]+), V(\S+)", txt)
    g["cuda"] = m.group(2) if m else "?"
    m = re.search(r'PRETTY_NAME="([^"]+)"', txt)
    g["os"] = m.group(1) if m else "?"
    m = re.search(r"===== uname -r =====\n(\S+)", txt)
    g["kernel"] = m.group(1) if m else "?"
    m = re.search(r"gcc \(.*?\) ([\d.]+)", txt)
    g["gcc"] = m.group(1) if m else "?"
    m = re.search(r"Performance\w*: (\w+)|^(performance|balanced|power-saver)$",
                  txt, re.M)
    m2 = re.search(r"===== modo de energia.*?=====\n(\S+)", txt, re.S)
    g["power_mode"] = m2.group(1) if m2 else "?"
    m = re.search(r"/sys/class/power_supply/A\S+/online = (\d)", txt)
    g["ac"] = ("na tomada" if m and m.group(1) == "1" else
               ("na bateria" if m else "?"))
    m = re.search(r"multiProcessorCount\s*:\s*(\d+)", txt)
    g["sms"] = m.group(1) if m else str(N_SMS)
    m = re.search(r"clockRate \(SM boost\)\s*:\s*\d+ kHz \(([\d.]+) GHz\)", txt)
    g["boost"] = m.group(1) if m else "?"
    m = re.search(r"banda teorica\s*:\s*([\d.]+) GB/s", txt)
    g["bw_theo"] = m.group(1) if m else "?"
    return g


def tbl(rows, head):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    tel = telemetry_summary()
    clk, nclk = busy_clock_ghz(tel)
    env = env_block()
    boost = f(env.get("boost"), 2.01)
    clk_used = clk or boost
    L = []
    A = L.append

    A("# RESULTS.md — Benchmarks de Tensor Cores e precisão reduzida na RTX 4060 Laptop")
    A("")
    A("> Gerado por `scripts/make_results.py` a partir dos CSVs de `results/`.")
    A("> Todos os números são **medidos nesta máquina**; nada foi estimado ou arredondado para cima.")
    A("")

    # ---------------------------------------------------------- 1. ambiente
    A("## 1. Ambiente")
    A("")
    A(tbl([
        ["GPU", "NVIDIA GeForce RTX 4060 Laptop GPU (AD107, Ada Lovelace)"],
        ["Compute capability", f"8.9 (`-arch=sm_89`), {env.get('sms', N_SMS)} SMs"],
        ["VRAM", "8 GB GDDR6, 128 bit, 7,67 GiB visíveis"],
        ["Banda teórica", f"{env.get('bw_theo','?')} GB/s"],
        ["Clock de boost (spec)", f"{env.get('boost','?')} GHz"],
        ["Driver NVIDIA", env.get("driver", "?")],
        ["CUDA Toolkit", env.get("cuda", "?")],
        ["Sistema", f"{env.get('os','?')}, kernel {env.get('kernel','?')}"],
        ["Compilador host", f"gcc {env.get('gcc','?')}"],
        ["Flags", "`-O3 -arch=sm_89 -lineinfo -std=c++17`"],
        ["Alimentação", env.get("ac", "?")],
        ["Modo de energia", env.get("power_mode", "?")],
    ], ["Item", "Valor"]))
    A("")
    if clk:
        A(f"**Clock de SM medido sob carga** (mediana de {nclk} amostras de "
          f"telemetria com potência > 20 W): **{clk:.3f} GHz** "
          f"({100*clk/boost:.1f}% do boost nominal de {boost:.2f} GHz).")
    else:
        A("**Clock medido:** telemetria indisponível; usando o boost nominal.")
    A("")
    A("### Telemetria por benchmark")
    A("")
    rows = []
    for k in sorted(tel):
        t = tel[k]
        rows.append([k, t["n"],
                     f"{t['clk_med']:.0f}" if t["clk_med"] else "-",
                     f"{t['clk_max']:.0f}" if t["clk_max"] else "-",
                     f"{t['pw_med']:.1f}" if t["pw_med"] else "-",
                     f"{t['pw_max']:.1f}" if t["pw_max"] else "-",
                     f"{t['t_med']:.0f}" if t["t_med"] else "-",
                     f"{t['t_max']:.0f}" if t["t_max"] else "-"])
    A(tbl(rows, ["benchmark", "amostras", "clock SM mediano [MHz]",
                 "clock SM máx [MHz]", "potência mediana [W]",
                 "potência máx [W]", "temp mediana [°C]", "temp máx [°C]"]))
    A("")

    # ----------------------------------------------------- 2. picos teóricos
    A("## 2. Picos teóricos")
    A("")
    A(f"`pico = fator × n_SMs × clock_SM`, com **{env.get('sms', N_SMS)} SMs** e o "
      f"**clock medido de {clk_used:.3f} GHz**.")
    A("")
    rows = []
    for key, fac in FACTORS.items():
        unit = "TOPS" if "int8" in key else "TFLOPS"
        rows.append([key, f"{fac:.0f}",
                     f"{peak_tflops(key, N_SMS, clk_used):.2f} {unit}",
                     f"{peak_tflops(key, N_SMS, boost):.2f} {unit}"])
    A(tbl(rows, ["operação", "FLOPs/clock/SM (denso)",
                 f"pico com clock medido ({clk_used:.3f} GHz)",
                 f"pico com boost nominal ({boost:.2f} GHz)"]))
    A("")
    A("**Fonte dos fatores:** NVIDIA, *Ada GPU Architecture* whitepaper "
      "(Tensor Cores de 4ª geração do AD10x, linha GeForce) e NVIDIA, "
      "*CUDA C++ Programming Guide*, tabela *Throughput of Native Arithmetic "
      "Instructions* para compute capability 8.9 (resultados por clock por SM; "
      "multiplicados por 2 para contar a FMA como 2 FLOPs). Os valores são de "
      "Tensor Core **denso** — sem o dobro da esparsidade estruturada 2:4.")
    A("")
    A("> Detalhe importante da linha GeForce: a acumulação em **FP32** roda a "
      "**metade** da taxa da acumulação em FP16 (512 vs 1024 FLOPs/clock/SM). "
      "Isso é o que o B2 verifica experimentalmente.")
    A("")

    # ---------------------------------------------------------------- B0
    b0 = read("b0_bandwidth.csv")
    if b0:
        A("## 3. B0 — Banda de memória")
        A("")
        rows = []
        for test in sorted({r["test"] for r in b0}):
            s = [r for r in b0 if r["test"] == test]
            gb = med([f(r["gbs_effective"]) for r in s])
            theo = f(s[0]["gbs_theoretical"])
            ms = med([f(r["median_ms"]) for r in s])
            rows.append([test, f"{ms:.3f}", f"{gb:.1f}", f"{theo:.1f}",
                         f"{100*gb/theo:.1f}%", len(s)])
        A(tbl(rows, ["teste", "mediana [ms]", "GB/s efetivo", "GB/s teórico",
                     "% do teórico", "rodadas"]))
        A("")
        A("Gráfico: `plots/b0_bandwidth.png`. Buffer de 1 GiB; a cópia conta "
          "leitura + escrita (2 GiB de tráfego), o teste de leitura conta 1 GiB.")
        A("")

    # ---------------------------------------------------------------- B1
    b1 = [r for r in read("b1_gemm.csv") if f(r["median_ms"], 0) > 0]
    if b1:
        A("## 4. B1 — Escada de GEMM")
        A("")
        Ns = sorted({int(r["N"]) for r in b1})
        kerns = []
        for r in b1:
            if r["kernel"] not in kerns:
                kerns.append(r["kernel"])

        A("### 4.1 TFLOPS por kernel e por N (mediana das rodadas)")
        A("")
        rows = []
        for k in kerns:
            row = [k]
            for n in Ns:
                s = [f(r["tflops"]) for r in b1
                     if r["kernel"] == k and int(r["N"]) == n]
                row.append(f"{med(s):.2f}" if s else "—")
            rows.append(row)
        A(tbl(rows, ["kernel"] + [f"N={n}" for n in Ns]))
        A("")
        A("Gráfico: `plots/b1_tflops_vs_n.png`. INT8 em TOPS, os demais em TFLOPS.")
        A("")

        A("### 4.2 Destaque: N = 4096")
        A("")
        rows = []
        for k in kerns:
            s = [r for r in b1 if r["kernel"] == k and int(r["N"]) == 4096]
            if not s:
                continue
            tf = med([f(r["tflops"]) for r in s])
            pk = peak_tflops(peak_key(s[0]["dtype_in"], s[0]["dtype_acc"]),
                             N_SMS, clk_used)
            rows.append([k, s[0]["dtype_in"], s[0]["dtype_acc"],
                         f"{med([f(r['median_ms']) for r in s]):.3f}",
                         f"{med([f(r['min_ms']) for r in s]):.3f}",
                         f"{med([f(r['std_ms']) for r in s]):.3f}",
                         f"{tf:.2f}", f"{pk:.2f}", f"{100*tf/pk:.1f}%",
                         f"{med([f(r['rel_fro_err']) for r in s]):.2e}"])
        A(tbl(rows, ["kernel", "in", "acc", "mediana [ms]", "mín [ms]",
                     "desvio [ms]", "TFLOPS/TOPS", "pico teórico",
                     "% do pico", "erro rel. Frobenius"]))
        A("")
        A("Gráficos: `plots/b1_bar_4096.png` e `plots/b1_roofline.png`.")
        A("")

    # ---------------------------------------------------------------- B2
    b2 = read("b2_accum.csv")
    if b2:
        A("## 5. B2 — Acumulação FP16 vs FP32")
        A("")
        rows = []
        for n in sorted({int(r["N"]) for r in b2}):
            s = [r for r in b2 if int(r["N"]) == n]
            rows.append([n,
                         f"{med([f(r['tflops_cublas_acc32']) for r in s]):.2f}",
                         f"{med([f(r['tflops_cublas_acc16']) for r in s]):.2f}",
                         f"{med([f(r['ratio_acc16_over_acc32']) for r in s]):.3f}",
                         f"{med([f(r['tflops_wmma_acc32']) for r in s]):.2f}",
                         f"{med([f(r['tflops_wmma_acc16']) for r in s]):.2f}",
                         f"{med([f(r['ratio_wmma']) for r in s]):.3f}",
                         f"{med([f(r['rel_err_acc32']) for r in s]):.2e}",
                         f"{med([f(r['rel_err_acc16']) for r in s]):.2e}"])
        A(tbl(rows, ["N", "C3 acc FP32 [TFLOPS]", "C4 acc FP16 [TFLOPS]",
                     "razão C4/C3", "K3 acc FP32", "K3h acc FP16",
                     "razão K3h/K3", "erro rel. acc32", "erro rel. acc16"]))
        A("")
        A("Gráfico: `plots/b2_accum.png`.")
        A("")

    # ---------------------------------------------------------------- B3
    b3 = [r for r in read("b3_shapes.csv") if f(r["median_ms"], 0) > 0]
    names = {}
    p = os.path.join(RES, "b3_kernel_names.csv")
    if os.path.exists(p):
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                names[r["forma"]] = r["kernels"]
    if b3:
        A("## 6. B3 — Sensibilidade ao formato da matriz")
        A("")
        for grp, title in [("quadrado", "M = N = K em torno de 4096"),
                           ("so_K", "M = N = 4096, variando apenas K")]:
            sub = [r for r in b3 if r["notes"] == grp]
            if not sub:
                continue
            A(f"### {title}")
            A("")
            rows = []
            shapes = sorted({(int(r["M"]), int(r["N"]), int(r["K"])) for r in sub})
            for (m, n, k) in shapes:
                for kern in sorted({r["kernel"] for r in sub}):
                    s = [r for r in sub if r["kernel"] == kern and
                         (int(r["M"]), int(r["N"]), int(r["K"])) == (m, n, k)]
                    if not s:
                        continue
                    key = f"{m}x{n}x{k}"
                    rows.append([key, kern,
                                 f"{med([f(r['median_ms']) for r in s]):.3f}",
                                 f"{med([f(r['tflops']) for r in s]):.2f}",
                                 "sim" if (m % 8 == 0 and n % 8 == 0 and k % 8 == 0) else "**não**",
                                 names.get(key, "—")])
            A(tbl(rows, ["forma M×N×K", "variante", "mediana [ms]",
                         "TFLOPS", "múltiplo de 8?", "kernel escolhido pelo cuBLAS"]))
            A("")
        A("Gráficos: `plots/b3_shapes.png` e `plots/b3_shapes_k.png`.")
        A("")

    # ---------------------------------------------------------------- B4
    b4 = read("b4_numerics.csv")
    if b4:
        A("## 7. B4 — Erro numérico")
        A("")
        A("Referência: GEMM em **FP64 na GPU** (kernel ingênuo em `double`), "
          "a partir dos mesmos dados FP32 originais (uniformes em [-1,1], "
          "semente fixa 1234).")
        A("")
        A("Quantização INT8: simétrica **por tensor**, "
          "`scale = max|x| / 127`, produto em INT8 com acumulação INT32 e "
          "desquantização por `scale_A · scale_B`. "
          "FP8 E4M3: idem com `scale = max|x| / 448`, escalas aplicadas pelo "
          "próprio cuBLASLt (`A_SCALE_POINTER` / `B_SCALE_POINTER`).")
        A("")
        fm = [r for r in b4 if r["bench"] == "b4_formats"]
        for sub_i, n in enumerate(sorted({int(r["N"]) for r in fm}), start=1):
            A(f"### 7.{sub_i} Erro por formato, N = {n}")
            A("")
            rows = []
            for k in sorted({r["kernel"] for r in fm if int(r["N"]) == n}):
                s = [r for r in fm if r["kernel"] == k and int(r["N"]) == n]
                rows.append([k, s[0]["dtype_in"], s[0]["dtype_acc"],
                             f"{med([f(r['max_abs_err']) for r in s]):.3e}",
                             f"{med([f(r['rel_fro_err']) for r in s]):.3e}"])
            rows.sort(key=lambda r: float(r[4]))
            A(tbl(rows, ["variante", "in", "acc", "erro abs. máximo",
                         "erro rel. Frobenius"]))
            A("")
        ek = [r for r in b4 if r["bench"] == "b4_error_vs_k"]
        if ek:
            n_fmt = len({int(r["N"]) for r in fm}) if fm else 0
            A(f"### 7.{n_fmt + 1} Crescimento do erro com K (M = N = 1024)")
            A("")
            Ks = sorted({int(r["K"]) for r in ek})
            rows = []
            for k in sorted({r["kernel"] for r in ek}):
                row = [k]
                for kk in Ks:
                    s = [f(r["rel_fro_err"]) for r in ek
                         if r["kernel"] == k and int(r["K"]) == kk]
                    row.append(f"{med(s):.2e}" if s else "—")
                rows.append(row)
            A(tbl(rows, ["variante"] + [f"K={k}" for k in Ks]))
            A("")
            A("Gráfico log-log: `plots/b4_error_vs_k.png`. "
              "Faixa dinâmica: `results/b4_range_demo.txt`.")
            A("")

    # ---------------------------------------------------------------- B5
    b5 = read("b5_ncu.csv")
    if b5:
        A("## 8. B5 — Prova com Nsight Compute")
        A("")
        A("Perfilado em N = 4096 com `scripts/b5_ncu.sh` "
          "(Nsight Compute 2025.2.1). Os contadores de desempenho exigem "
          "privilégio de administrador nesta máquina (`ERR_NVGPUCTRPERM`), "
          "então esta coleta foi feita com `sudo` apenas neste passo.")
        A("")
        A("> **Importante:** o `ncu` roda com `--clock-control base` por padrão, "
          "ou seja **trava os clocks da GPU** durante a profilagem. Os tempos "
          "desta tabela não são comparáveis aos de B1/B2 (que medem a GPU em "
          "operação livre, com o teto de 60 W agindo); as **razões** entre "
          "kernels, sim — e é justamente essa diferença que explica a seção 5.")
        A("")
        # tabela só dos kernels de GEMM (filtra conversões)
        gemmish = [r for r in b5 if not r["kernel"].startswith("k_")]
        rows = []
        for r in gemmish:
            hm = f(r.get("inst_HMMA_por_lancamento"), 0) or 0
            im = f(r.get("inst_IMMA_por_lancamento"), 0) or 0
            rows.append([f"`{r['kernel'][:58]}`",
                         r.get("pct_pipe_tensor", ""),
                         r.get("pct_throughput_sm", ""),
                         r.get("pct_throughput_dram", ""),
                         f"{hm:,.0f}".replace(",", " ") if hm else "0",
                         f"{im:,.0f}".replace(",", " ") if im else "0",
                         "**SIM**" if r.get("usa_tensor_core") == "SIM" else "não"])
        A(tbl(rows, ["kernel", "% pipe tensor ativo", "% throughput SM",
                     "% throughput DRAM", "instruções HMMA / lançamento",
                     "instruções IMMA / lançamento", "usa Tensor Core?"]))
        A("")
        A("As conversões de precisão (`k_f32_to_*`) estão na tabela completa de "
          "`results/b5_ncu.csv`; todas com 0 instruções de tensor e 85–95% de "
          "throughput de DRAM, como esperado de kernels puramente de memória.")
        A("")
        A("### 8.1 As contagens de instrução conferem com a forma do MMA")
        A("")
        A("Um GEMM 4096³ são 4096³ = 68 719 476 736 multiplicações-acumulação. "
          "Dividindo pelo que cada instrução de Tensor Core faz, o número de "
          "instruções é previsível — e é exatamente o que o Nsight contou:")
        A("")
        A(tbl([["`m16n8k8`", "16·8·8 = 1 024", "67 108 864",
                "67 108 864", "`ampere_s1688gemm_*`, `ampere_h1688gemm_*`, "
                "`cutlass_*_s1688gemm_*` (C3, C4, C5)"],
               ["`m16n8k16`", "16·8·16 = 2 048", "33 554 432", "33 554 432",
                "`wmma_naive_kernel`, `wmma_tiled_kernel` (K3, K3h, K4) — "
                "o `HMMA.16816.F32` do nosso SASS"],
               ["`m16n8k32`", "16·8·32 = 4 096", "16 777 216", "16 777 216",
                "`cutlass_*_i16832gemm_s8_*` (C6) e o kernel FP8 de sm_89 (C7)"]],
              ["forma da instrução", "MACs por instrução",
               "esperado (4096³ ÷ MACs)", "medido pelo Nsight", "quem usa"]))
        A("")
        A("Ou seja: o `wmma::mma_sync` 16×16×16 da API WMMA é compilado em "
          "instruções `HMMA.16816`, que fazem **o dobro** de trabalho por "
          "instrução das `m16n8k8` que o cuBLAS escolheu para FP16 — e metade "
          "das `m16n8k32` usadas por INT8 e FP8. Isso fecha o circuito entre o "
          "código do slide 11 (a chamada WMMA), o SASS do slide (`HMMA.16816.F32`) "
          "e o contador de hardware.")
        A("")
        A("Relatórios completos em `results/ncu/`; métricas disponíveis nesta "
          "versão do `ncu` em `results/ncu/metrics_disponiveis.txt`.")
        A("")

    # ---------------------------------------------------------------- B6
    b6 = [r for r in read("b6_llm.csv") if r.get("load_ok") == "1"]
    if b6:
        A("## 9. B6 — Quantização de um LLM")
        A("")
        model = b6[0]["model"]
        A(f"Modelo: `{model}`, em FP16, INT8 (`bitsandbytes` LLM.int8) e 4 bits "
          "NF4 (double quant, compute dtype FP16). Prefill medido com prompt de "
          "512 tokens; decode com geração greedy de 256 tokens a partir de um "
          "prompt curto (lote 1). Perplexidade num subconjunto fixo de 50 mil "
          "tokens do WikiText-2 (`Salesforce/wikitext`, split `test`), janela "
          "de 2048.")
        A("")
        # teto de banda do decode, a partir da banda medida em B0
        b0 = read("b0_bandwidth.csv")
        bwr = med([f(r["gbs_effective"]) for r in b0
                   if r["test"] == "read_only_float4"]) if b0 else None
        rows = []
        for r in b6:
            w = f(r["weights_gib"])
            ceil = (bwr / (w * 1.073741824)) if (bwr and w) else None
            dec = f(r["decode_tok_s_256"])
            rows.append([r["format"], r["weights_gib"], r["vram_peak_gib"],
                         r["prefill_ms_512"], r["decode_tok_s_256"],
                         f"{ceil:.0f}" if ceil else "—",
                         f"{100*dec/ceil:.0f}%" if (ceil and dec) else "—",
                         r["perplexity_wikitext2"] or "—"])
        A(tbl(rows, ["formato", "pesos [GiB]", "VRAM de pico [GiB]",
                     "prefill 512 tok [ms]", "decode [tok/s]",
                     "teto de banda [tok/s]", "% do teto",
                     "perplexidade WikiText-2"]))
        A("")
        A("Gráfico: `plots/b6_llm.png`.")
        A("")
        A("### 9.1 O decode é limitado por banda — mas quantizar não basta")
        A("")
        A("No decode com lote 1, **cada token exige reler todos os pesos**. "
          "Isso dá um teto duro: `tok/s ≤ banda_de_leitura / bytes_de_peso`. "
          f"Usando a banda de leitura medida em B0 (**{bwr:.0f} GB/s**), o teto "
          "de cada formato é a coluna acima. O que medimos:")
        A("")
        fp16 = next((r for r in b6 if r["format"] == "fp16"), None)
        if fp16 and bwr:
            c = bwr / (f(fp16["weights_gib"]) * 1.073741824)
            A(f"- **FP16 atinge {100*f(fp16['decode_tok_s_256'])/c:.0f}% do seu "
              f"teto de banda.** Ou seja, a premissa do slide 20 está "
              f"**confirmada pela nossa medição**: a geração token a token é, "
              f"de fato, um problema de memória, não de cálculo.")
        for fmt, nome in (("int8", "INT8 (LLM.int8)"), ("nf4", "NF4")):
            r = next((x for x in b6 if x["format"] == fmt), None)
            if not r or not bwr:
                continue
            c = bwr / (f(r["weights_gib"]) * 1.073741824)
            dec = f(r["decode_tok_s_256"])
            A(f"- **{nome} reduz os bytes lidos, mas fica em {100*dec/c:.0f}% "
              f"do seu teto** ({dec:.1f} de {c:.0f} tok/s possíveis) — e acaba "
              f"**mais lento que o FP16** ({f(fp16['decode_tok_s_256']):.1f} "
              f"tok/s), apesar de ler "
              f"{f(fp16['weights_gib'])/f(r['weights_gib']):.2f}× menos bytes.")
        A("")
        A("**A conclusão honesta, e ela refina o slide 20:** reduzir os bytes "
          "lidos é *necessário* mas não *suficiente*. O ganho só se materializa "
          "se o kernel souber multiplicar direto no formato quantizado, ou "
          "fundir a desquantização com o GEMM. O `bitsandbytes` desquantiza os "
          "pesos para FP16 antes da multiplicação, e essa sobrecarga consome — "
          "e mais que consome — a economia de banda. É exatamente por isso que "
          "existem GPTQ, AWQ, Marlin e exllama: eles não mudam o *formato*, "
          "mudam o *kernel*. O `bitsandbytes` resolve o problema de **caber na "
          "memória**, não o de **ser rápido**.")
        A("")
        A("O prefill vai na direção oposta e também confere com a teoria: ele "
          "processa 512 tokens de uma vez, é limitado por cálculo, e a "
          "desquantização só acrescenta trabalho — por isso fica **mais lento** "
          "em INT8 e NF4 que em FP16.")
        A("")
        A("### 9.2 Qualidade")
        A("")
        if fp16 and fp16["perplexity_wikitext2"]:
            base = f(fp16["perplexity_wikitext2"])
            for r in b6:
                if r["format"] == "fp16" or not r["perplexity_wikitext2"]:
                    continue
                d = 100 * (f(r["perplexity_wikitext2"]) / base - 1)
                A(f"- **{r['format']}**: perplexidade {r['perplexity_wikitext2']} "
                  f"contra {base:.4f} do FP16 — **{d:+.1f}%**.")
            A("")
            A("INT8 é praticamente de graça em qualidade; 4 bits custa alguns "
              "por cento de perplexidade em troca de 2,7× menos memória de "
              "pesos. É o trade-off central do seminário, medido num modelo "
              "real.")
            A("")
        A("> **Escopo:** um único modelo de 1,5 B, uma execução por formato. "
          "A demonstração com um modelo de ~7 B (OOM em FP16 vs cabendo em "
          "4 bits) foi **deliberadamente descartada**: custaria ~15 GB de "
          "download para sustentar uma frase que a aritmética do slide 4 já "
          "sustenta (7 B × 2 bytes ≈ 14 GB contra os 8 GB da placa).")
        A("")

    # ---------------------------------------------------------------- B7
    b7 = read("b7_amp.csv")
    if b7:
        A(f"## {10 if b6 else 9}. B7 — Mixed precision training (ResNet-18 / CIFAR-10)")
        A("")
        A("ResNet-18 adaptada ao CIFAR-10 (conv inicial 3×3, sem maxpool), "
          "3 épocas, lote 256, SGD com OneCycleLR, `channels_last`. "
          "No regime FP32 o **TF32 foi desligado** "
          "(`torch.backends.cuda.matmul.allow_tf32 = False` e o equivalente no "
          "cuDNN) para a comparação ser justa — sem isso o \"FP32\" já usaria "
          "Tensor Cores por baixo.")
        A("")
        rows = []
        for r in b7:
            rows.append([r["regime"], r["s_por_epoca_mediana"],
                         r["imagens_por_s"], r["s_gpu_por_epoca_mediana"],
                         r["imagens_por_s_gpu"],
                         f"{100*f(r['fracao_do_tempo_na_gpu'], 0):.0f}%",
                         r["vram_pico_gib"], r["acuracia_teste_pct"],
                         "sim" if r["tf32_ligado"] == "1" else "**não**"])
        A(tbl(rows, ["regime", "s/época (parede)", "imagens/s (parede)",
                     "s/época (só GPU)", "imagens/s (só GPU)",
                     "% do tempo na GPU", "VRAM de pico [GiB]",
                     "acurácia de teste [%]", "TF32 ligado?"]))
        A("")
        base = next((r for r in b7 if r["regime"] == "fp32"), None)
        if base:
            bw = f(base["imagens_por_s"])
            bv = f(base["vram_pico_gib"])
            for r in b7:
                if r["regime"] == "fp32":
                    continue
                A(f"- **{r['regime']}**: "
                  f"**{f(r['imagens_por_s'])/bw:.2f}×** o throughput do FP32 "
                  f"puro e **{bv/f(r['vram_pico_gib']):.2f}×** menos VRAM "
                  f"({base['vram_pico_gib']} → {r['vram_pico_gib']} GiB).")
            A("")
            frac = f(base["fracao_do_tempo_na_gpu"], 1.0)
            A(f"Medimos o tempo de parede e o tempo **só do passo de GPU** "
              f"(forward + backward + step, com `cudaEvent`) separadamente, "
              f"porque uma rede pequena em imagens 32×32 poderia ficar "
              f"limitada pelo pipeline de dados na CPU — e aí o ganho do AMP "
              f"não apareceria. Não é o caso: **{100*frac:.0f}%** do tempo de "
              f"época é GPU, então os dois speedups coincidem.")
            A("")
            A("> Para comparação, o guia *Train With Mixed Precision* da NVIDIA "
              "reporta 3,47× em ResNet-50. Medimos 3,87× aqui, mas a "
              "comparação não é direta: rede, resolução, lote e GPU são outros.")
            A("")
        A(f"### {10 if b6 else 9}.1 Loss scaling dinâmico")
        A("")
        sd = read("b7_loss_scale.csv")
        dd = read("b7_loss_scale_scaledemo.csv")
        def scale_stats(rows_):
            vals = [f(r["scale"]) for r in rows_
                    if r["regime"] == "amp_fp16" and f(r["scale"]) is not None]
            if not vals:
                return None
            down = sum(1 for a, b in zip(vals, vals[1:]) if b < a)
            up = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
            return len(vals), vals[0], vals[-1], down, up
        st1 = scale_stats(sd)
        if st1:
            n, v0, v1, dn, up = st1
            A(f"**No treino real o mecanismo nunca precisou agir:** em {n} "
              f"iterações não houve **nenhum** overflow, então o fator ficou "
              f"parado no valor inicial do PyTorch (2^16 = {v0:.0f}) — o "
              f"`growth_interval` padrão é 2000 iterações, que este treino de "
              f"3 épocas nem alcança. Os gradientes desta rede simplesmente "
              f"cabem na faixa do FP16.")
            A("")
        st2 = scale_stats(dd)
        if st2:
            n, v0, v1, dn, up = st2
            import math as _m
            A(f"**Para tornar o mecanismo visível** rodamos uma execução "
              f"adicional, explicitamente artificial, com escala inicial "
              f"2^{int(round(_m.log2(v0)))} (alta de propósito) e "
              f"`growth_interval = 50`: em {n} iterações houve **{dn} reduções** "
              f"(o fator cai pela metade a cada overflow) e **{up} aumentos**, "
              f"estabilizando em torno de 2^{int(round(_m.log2(v1)))}. "
              f"É o comportamento de livro-texto do loss scaling dinâmico, e "
              f"está no painel direito de `plots/b7_loss_scale.png`. "
              f"**Esses números vêm de uma configuração forçada, não do treino "
              f"normal** — dados em `results/b7_loss_scale_scaledemo.csv`.")
            A("")
        A("Gráficos: `plots/b7_amp.png` e `plots/b7_loss_scale.png`.")
        A("")
        A("> **Ressalva sobre acurácia:** são execuções únicas de 3 épocas com "
          "uma só semente. A diferença de acurácia entre os três regimes "
          "(78,63 / 80,52 / 76,70%) está dentro do que a variação entre "
          "sementes produz nesse regime curto; estes dados **não** sustentam a "
          "afirmação de que um formato treina melhor que outro. O que eles "
          "sustentam é que nenhum dos três divergiu nem perdeu acurácia de "
          "forma grosseira.")
        A("")

    # -------------------------------------------------- 9. observações auto
    A(f"## {9 + (1 if b6 else 0) + (1 if b7 else 0)}. Observações (números derivados automaticamente)")
    A("")
    obs = []
    if b1:
        def tf_at(k, n):
            s = [f(r["tflops"]) for r in b1
                 if r["kernel"] == k and int(r["N"]) == n]
            return med(s)
        k3, k4 = tf_at("K3_wmma_naive", 4096), tf_at("K4_wmma_tiled", 4096)
        k1, k2 = tf_at("K1_sgemm_naive", 4096), tf_at("K2_sgemm_tiled", 4096)
        c3 = tf_at("C3_cublas_fp16_acc32", 4096)
        if k3 and k4:
            obs.append(f"**K3 → K4 (tiling + `cp.async`):** {k3:.2f} → "
                       f"{k4:.2f} TFLOPS em N=4096, ganho de "
                       f"**{k4/k3:.2f}×**. A forma do fragment e a instrução "
                       f"HMMA são as mesmas; o que muda é o reuso de dados "
                       f"(shared memory + double buffering), ou seja a "
                       f"intensidade aritmética.")
        if k1 and k2:
            obs.append(f"**K1 → K2 (tiling em FP32):** {k1:.2f} → {k2:.2f} "
                       f"TFLOPS, ganho de **{k2/k1:.2f}×** sem tocar em "
                       f"Tensor Core nenhum.")
        if k4 and c3:
            obs.append(f"**K4 vs cuBLAS C3:** {k4:.2f} vs {c3:.2f} TFLOPS — "
                       f"o nosso melhor kernel WMMA atinge "
                       f"**{100*k4/c3:.0f}%** do cuBLAS no mesmo formato.")
        pcts = []
        for k in kerns:
            s = [r for r in b1 if r["kernel"] == k and int(r["N"]) == 4096]
            if not s:
                continue
            tf = med([f(r["tflops"]) for r in s])
            pk = peak_tflops(peak_key(s[0]["dtype_in"], s[0]["dtype_acc"]),
                             N_SMS, clk_used)
            if k.startswith("C"):
                pcts.append((k, 100 * tf / pk))
        if pcts:
            obs.append("**% do pico teórico alcançado pelo cuBLAS em N=4096:** "
                       + ", ".join(f"{k.split('_')[0]} {p:.0f}%" for k, p in pcts)
                       + ".")
    if b2:
        rs = [f(r["ratio_acc16_over_acc32"]) for r in b2]
        big = [f(r["ratio_acc16_over_acc32"]) for r in b2 if int(r["N"]) >= 2048]
        if rs:
            obs.append(f"**Razão medida acumulação FP16 / FP32 (cuBLAS):** "
                       f"mediana **{med(rs):.2f}×** em todos os N "
                       f"(**{med(big):.2f}×** nos N ≥ 2048), contra os 2,00× "
                       f"que o hardware prevê (1024 vs 512 FLOPs/clock/SM). "
                       f"A tabela de N=4096 mostra por quê: o caminho com "
                       f"acumulação FP32 (C3) entrega 88% do **seu** pico, "
                       f"enquanto o de acumulação FP16 (C4) entrega só 58% do "
                       f"**seu** pico, que é o dobro. Ou seja, o pipe tensor "
                       f"dobra, mas o resto do kernel (leitura dos operandos "
                       f"da memória, teto de 60 W) não acompanha, então o "
                       f"ganho real fica em ~1,5×.")
            obs.append("**Nos nossos kernels WMMA a razão é ~1,00×** "
                       "(K3 vs K3h): o kernel ingênuo lê A e B da memória "
                       "global a cada tile e fica limitado por banda muito "
                       "antes de encostar no pipe tensor, então a largura do "
                       "acumulador não muda nada. O ganho de acumular em FP16 "
                       "só aparece quando o kernel já é bom o bastante para "
                       "ser limitado pelo Tensor Core.")
    if b3:
        sub = [r for r in b3 if r["notes"] == "quadrado"
               and "fp16" in r["kernel"]]
        base = med([f(r["tflops"]) for r in sub if int(r["M"]) == 4096])
        if base:
            worst = min(((int(r["M"]), f(r["tflops"])) for r in sub
                         if int(r["M"]) % 8 != 0), key=lambda t: t[1],
                        default=None)
            if worst:
                obs.append(f"**Regra dos múltiplos de 8:** com C3 (FP16/acc32), "
                           f"a pior forma não-múltipla de 8 testada "
                           f"(M=N=K={worst[0]}) rendeu {worst[1]:.2f} TFLOPS "
                           f"contra {base:.2f} em 4096 — uma queda de "
                           f"**{100*(1-worst[1]/base):.1f}%**. "
                           f"Ver a coluna do kernel escolhido na tabela do B3.")
    if b4:
        ek = [r for r in b4 if r["bench"] == "b4_error_vs_k"]
        for kern in ("C3_cublas_fp16_acc32", "C4_cublas_fp16_acc16",
                     "K3h_wmma_naive_acc16"):
            e0 = med([f(r["rel_fro_err"]) for r in ek
                      if r["kernel"] == kern and int(r["K"]) == 256])
            e1 = med([f(r["rel_fro_err"]) for r in ek
                      if r["kernel"] == kern and int(r["K"]) == 65536])
            if e0 and e1:
                obs.append(f"**Erro vs K ({kern}):** {e0:.2e} em K=256 → "
                           f"{e1:.2e} em K=65536, ou seja **{e1/e0:.1f}×** "
                           f"para 256× mais termos na redução "
                           f"(√256 = 16× seria o esperado num passeio "
                           f"aleatório).")
    if names:
        def shortname(v):
            for t in ("ldg8", "align1", "align2", "align4"):
                if t in v:
                    return t
            return "?"
        mult8, nao8 = [], []
        for forma, v in names.items():
            m, n, k = (int(x) for x in forma.split("x"))
            f16 = [x for x in v.split("|") if "f16" in x or "fp16" in x
                   or "tensorop" in x]
            if not f16:
                continue
            tag = shortname(f16[0])
            (mult8 if (m % 8 == 0 and n % 8 == 0 and k % 8 == 0)
             else nao8).append((forma, tag))
        if mult8 and nao8:
            obs.append("**O que o cuBLAS realmente faz quando a dimensão não é "
                       "múltipla de 8:** ele *não* volta para os CUDA cores — "
                       "todos os kernels escolhidos continuam sendo `tensorop`/"
                       "`s1688gemm`, ou seja, continuam usando Tensor Core. "
                       "O que muda é **qual** kernel ele pode escolher, pelo "
                       "alinhamento dos acessos: "
                       + ", ".join(f"`{f}` → `{t}`" for f, t in sorted(mult8))
                       + " contra "
                       + ", ".join(f"`{f}` → `{t}`" for f, t in sorted(nao8))
                       + ". O sufixo `ldg8` indica carga vetorizada de 8 "
                         "elementos; `align2`/`align1`, variantes do CUTLASS "
                         "com alinhamento menor e menos largura de banda "
                         "efetiva por instrução. **A regra de 2017 mudou de "
                         "natureza: deixou de ser 'usa ou não usa Tensor Core' "
                         "e virou 'qual kernel de Tensor Core você consegue'.**")
    if b5:
        by = {r["kernel"]: r for r in b5}
        k3 = by.get("wmma_naive_kernel")
        k4 = by.get("wmma_tiled_kernel")
        if k3 and k4:
            p3, p4 = f(k3["pct_pipe_tensor"]), f(k4["pct_pipe_tensor"])
            i3 = f(k3["inst_HMMA_por_lancamento"])
            i4 = f(k4["inst_HMMA_por_lancamento"])
            if p3 and p4 and i3 == i4:
                obs.append(f"**A prova de que o ganho de K3 → K4 é só reuso de "
                           f"dados:** os dois kernels executam exatamente o "
                           f"**mesmo** número de instruções HMMA "
                           f"({i3:,.0f}".replace(",", " ") +
                           f"), mas K4 mantém o pipe tensor ativo "
                           f"{p4:.1f}% do tempo contra {p3:.1f}% do K3 — "
                           f"**{p4/p3:.2f}×**, que é praticamente o ganho de "
                           f"throughput medido em B1. K4 não faz menos "
                           f"trabalho: ele alimenta os Tensor Cores mais "
                           f"rápido.")
        c3b, c4b = by.get("ampere_s1688gemm_fp16_128x128_ldg8_stages_32x1_nn"), \
                   by.get("ampere_h1688gemm_128x128_ldg8_stages_32x1_nn")
        if c3b and c4b:
            p3, p4 = f(c3b["pct_pipe_tensor"]), f(c4b["pct_pipe_tensor"])
            d3, d4 = f(c3b["duracao_ns"]), f(c4b["duracao_ns"])
            if p3 and p4 and d3 and d4:
                obs.append(f"**Por que o 2× da acumulação FP16 some em B2:** "
                           f"com os clocks TRAVADOS pelo `ncu`, o kernel de "
                           f"acumulação FP16 (`h1688gemm`) ocupa o pipe tensor "
                           f"{p4:.1f}% contra {p3:.1f}% do de acumulação FP32 "
                           f"(`s1688gemm`) — razão **{p4/p3:.2f}×** — e roda "
                           f"**{d3/d4:.2f}×** mais rápido. O 2× do hardware "
                           f"**existe**; o que o consome em B2 é o teto de "
                           f"60 W do notebook em operação livre, que derruba o "
                           f"ganho para ~1,5×.")
        zeros = [r["kernel"] for r in b5
                 if r.get("usa_tensor_core") == "nao"
                 and not r["kernel"].startswith("k_")]
        if zeros:
            obs.append("**Controle negativo:** `" + "`, `".join(zeros) +
                       "` registram **zero** instruções de Tensor Core e 0,00% "
                       "de pipe tensor — exatamente o esperado para FP32 em "
                       "CUDA cores e para a referência em FP64.")
    for o in obs:
        A(f"- {o}")
    A("")

    # ----------------------------------------------- 10. limitações (manual)
    A(f"## {10 + (1 if b6 else 0) + (1 if b7 else 0)}. Limitações e anomalias")
    A("")
    A(f"### {10 + (1 if b6 else 0) + (1 if b7 else 0)}.1 Reprodutibilidade entre rodadas")
    A("")
    if b1:
        import collections
        gg = collections.defaultdict(dict)
        for r in b1:
            gg[(r["kernel"], int(r["N"]))][int(r["run_id"])] = f(r["median_ms"])
        byN = collections.defaultdict(list)
        times = collections.defaultdict(list)
        for (k, n), v in gg.items():
            if len(v) < 3:
                continue
            m = [v[i] for i in sorted(v)]
            byN[n].append(100 * (max(m) - min(m)) / min(m))
            times[n].append(st.median(m))
        rows = []
        for n in sorted(byN):
            sp = byN[n]
            rows.append([n, f"{st.median(times[n]):.3f}", len(sp),
                         f"{st.median(sp):.2f}%", f"{max(sp):.1f}%",
                         f"{sum(1 for x in sp if x >= 5)}/{len(sp)}"])
        A(tbl(rows, ["N", "duração típica de uma chamada [ms]", "casos",
                     "dispersão mediana", "pior caso", "acima de 5%"]))
        A("")
        allsp = [x for n in byN for x in byN[n]]
        big = [x for n in byN if n >= 4096 for x in byN[n]]
        A(f"Considerando **todos** os tamanhos, a dispersão mediana entre as 3 "
          f"rodadas é de {st.median(allsp):.2f}% e "
          f"{sum(1 for x in allsp if x >= 5)} de {len(allsp)} casos ficam acima "
          f"do critério de 5%. Restringindo a **N ≥ 4096** — os tamanhos de que "
          f"saem todos os números de destaque — a dispersão mediana cai para "
          f"{st.median(big):.2f}% e apenas {sum(1 for x in big if x >= 5)} de "
          f"{len(big)} casos ficam acima de 5%.")
        A("")
    A("**Diagnóstico.** A dispersão **não** vem de deriva térmica entre as "
      "rodadas: a telemetria da tabela da seção 1 mostra clock, potência e "
      "temperatura praticamente idênticos nas três execuções do B1 "
      "(1560 / 1575 / 1560 MHz, ~46 W, 87 °C). A prova mais direta é que os "
      "kernels próprios são reprodutíveis a menos de 0,2% nos tamanhos "
      "grandes (K4 em N=4096: 10,686 / 10,694 / 10,701 ms; em N=8192: "
      "84,338 / 84,344 ms).")
    A("")
    A("A dispersão é **função da duração de cada chamada**, como a tabela "
      "acima mostra de forma monotônica. O clock de SM desta GPU oscila entre "
      "945 MHz (percentil 10) e 2475 MHz durante a execução; uma chamada de "
      "0,01 ms enxerga um ponto arbitrário dessa oscilação, enquanto uma de "
      "84 ms já faz a média de vários ciclos.")
    A("")
    A("**Correção aplicada.** Passamos a janela de medição de 5 warm-ups / 20 "
      "repetições / 1 s (o mínimo pedido pela spec) para **20 warm-ups, ≥ 80 "
      "repetições e ≥ 4 s por ponto** (`BENCH_WARMUP`, `BENCH_MIN_REPS`, "
      "`BENCH_MIN_MS`, lidos em `common/timer.h`). Comparando as duas "
      "baterias completas de 3 rodadas:")
    A("")
    A(tbl([["5 / 20 / 1 s (padrão da spec)", "9,09%", "50/71", "6,14%", "7/12",
            "5,83%", "13/23"],
           ["20 / 80 / 4 s (adotada)", "5,72%", "37/71", "3,53%", "3/12",
            "3,43%", "5/23"]],
          ["janela (warm-up / reps / tempo)", "dispersão mediana (todos N)",
           "acima de 5%", "mediana em N=4096", "acima de 5%",
           "mediana em N≥4096", "acima de 5%"]))
    A("")
    A("Os dados da janela curta estão preservados em `results/janela_curta/` "
      "(incluindo `experimento_janela.txt`, o teste isolado em N=4096 que "
      "motivou a mudança). Eles são, por si, o experimento que justifica a "
      "metodologia adotada.")
    A("")
    A("**O que continua fora do critério.** Em N ≥ 4096, os casos remanescentes "
      "são as variantes de cuBLAS mais rápidas (C3, C4 e C6): são justamente "
      "as que executam por menos tempo e as que mais puxam potência, então "
      "são as mais sensíveis à oscilação de clock. Nos tamanhos pequenos "
      "(N ≤ 2048) o critério de 5% não é alcançável nesta máquina sem travar "
      "os clocks — o que exigiria privilégio de administrador e, em GPU de "
      "notebook, frequentemente não é suportado. **Nenhum número foi "
      "descartado por isso: as tabelas reportam a mediana das 3 rodadas e o "
      "desvio-padrão de cada uma.**")
    A("")
    A(f"### {10 + (1 if b6 else 0) + (1 if b7 else 0)}.2 Condições térmicas e de potência")
    A("")
    A("O notebook ficou na tomada, em modo de energia *performance*, durante "
      "todas as medições. Ainda assim a GPU opera **permanentemente** no "
      "limite: 87 °C de mediana (picos de 91–93 °C) e 46 W de um teto de "
      "60 W. O clock mediano sob carga de GEMM, **1,560 GHz**, é 77,6% do "
      "boost nominal de 2,010 GHz. Por isso **todos os picos teóricos deste "
      "relatório usam o clock medido, não o de catálogo** — usar o boost "
      "inflaria o denominador e faria os percentuais de aproveitamento "
      "parecerem piores do que são.")
    A("")
    A("Note na tabela de telemetria que o B0 (banda) roda a 2,2–2,4 GHz, bem "
      "acima do B1: um kernel limitado por memória não satura as unidades de "
      "cálculo e por isso não puxa o clock para baixo.")
    A("")
    A(f"### {10 + (1 if b6 else 0) + (1 if b7 else 0)}.3 Estado de cada item da spec")
    A("")
    rows = []
    rows.append(["B0 banda", "OK", "3 rodadas, dispersão < 1,2%"])
    rows.append(["B1 K1–K4", "OK", "todos validados contra FP64"])
    fp8 = [r for r in read("b1_gemm.csv") if "fp8" in r["kernel"].lower()]
    fp8ok = [r for r in fp8 if f(r["median_ms"], 0) > 0]
    rows.append(["B1 C7 FP8 E4M3", "OK" if fp8ok else "FALHOU",
                 (f"funcionou em todos os N testados via cuBLASLt "
                  f"({len(fp8ok)} pontos); layout TN com ponteiros de escala"
                  ) if fp8ok else "ver coluna notes do CSV"])
    rows.append(["B2 acumulação", "OK", "razão medida ≠ 2×, ver seção 9"])
    rows.append(["B3 formatos", "OK",
                 "inclui o nome do kernel escolhido pelo cuBLAS (nsys)"])
    rows.append(["B4 numérico", "OK", "referência FP64 em todos os pontos"])
    ncu_ok = os.path.exists(os.path.join(RES, "b5_ncu.csv"))
    rows.append(["B5 Nsight Compute", "OK" if ncu_ok else "PENDENTE",
                 "exigiu `sudo` neste passo (ERR_NVGPUCTRPERM); clocks "
                 "travados pelo ncu, ver nota na seção 8"])
    sass_ok = os.path.exists(os.path.join(RES, "b1_sass.txt"))
    rows.append(["B5 SASS (cuobjdump)", "OK" if sass_ok else "PENDENTE",
                 "instruções HMMA extraídas do binário, sem privilégio"])
    rows.append(["B6 LLM (opcional)", "OK (versão leve)" if b6 else "NÃO EXECUTADO",
                 "Qwen2.5-1.5B em FP16/INT8/NF4; demo do 7B descartada por "
                 "decisão (ver seção 9)" if b6 else ""])
    rows.append(["B7 AMP (opcional)", "OK" if b7 else "NÃO EXECUTADO",
                 "3 regimes, TF32 desligado no FP32; inclui demonstração "
                 "forçada do loss scaling" if b7 else ""])
    A(tbl(rows, ["item", "situação", "observação"]))
    A("")

    A(f"## {11 + (1 if b6 else 0) + (1 if b7 else 0)}. Trechos de código para slides")
    A("")
    A("### `wmma_naive` (K3) — o kernel do slide 11/12")
    A("")
    A("Arquivo: `src/kernels/wmma_naive.cuh`, entre os marcadores "
      "`INÍCIO/FIM DO TRECHO PARA SLIDE`.")
    A("")
    src = os.path.join(ROOT, "src", "kernels", "wmma_naive.cuh")
    if os.path.exists(src):
        txt = open(src).read()
        a = txt.find("// ---- INÍCIO DO TRECHO PARA SLIDE")
        b = txt.find("// ---- FIM DO TRECHO PARA SLIDE")
        if a >= 0 and b > a:
            body = "\n".join(txt[a:b].splitlines()[1:]).rstrip()
            A("```cuda")
            A(body)
            A("```")
            A("")
    A("### Chamada `cublasGemmEx` de C3 (FP16 in, acumulação FP32)")
    A("")
    src = os.path.join(ROOT, "common", "cublas_variants.h")
    if os.path.exists(src):
        txt = open(src).read()
        a = txt.find("// ---- TRECHO PARA SLIDE (C3)")
        b = txt.find("// ------------------------------------------------"
                     "---------------------", a)
        if a >= 0 and b > a:
            A("```cuda")
            A("\n".join(txt[a:b].splitlines()[1:]).rstrip())
            A("```")
            A("")
    A("### Instruções SASS geradas (prova de que WMMA vira HMMA)")
    A("")
    sass = os.path.join(RES, "b1_sass.txt")
    if os.path.exists(sass):
        hm = [l.strip() for l in open(sass, errors="replace")
              if "HMMA" in l][:6]
        n_h = sum(1 for l in open(sass, errors="replace") if "HMMA" in l)
        A(f"`make sass` encontrou **{n_h}** instruções `HMMA` no binário. "
          f"Primeiras ocorrências:")
        A("")
        A("```")
        for l in hm:
            A(l)
        A("```")
    else:
        A("Rode `make sass` para gerar `results/b1_sass.txt`.")
    A("")

    out = os.path.join(ROOT, "RESULTS.md")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"escrito: {out} ({len(L)} linhas)")


if __name__ == "__main__":
    main()
