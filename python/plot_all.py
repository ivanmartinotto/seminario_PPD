#!/usr/bin/env python3
"""Gera todos os PNGs de plots/ a partir dos CSVs de results/.

Estilo (secao 7 da spec): 10x6 in, 150 dpi, fonte >= 12 pt, fundo branco,
titulos e rotulos em portugues com unidades, uma cor por formato, linhas de
pico teorico tracejadas e rotuladas.
"""
import os
import sys
import glob
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from peaks import COLORS, peak_key, peak_tflops, arithmetic_intensity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "plots")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

N_SMS = 24  # RTX 4060 Laptop


# ----------------------------------------------------------------- ambiente
def measured_clock_ghz(pattern="telemetry_b1*.csv", default=2.01):
    """Mediana do clock de SM durante os benchmarks, a partir da telemetria."""
    vals = []
    for p in glob.glob(os.path.join(RES, pattern)):
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        col = [c for c in df.columns if "clocks.sm" in c or "clocks.current.sm" in c]
        pcol = [c for c in df.columns if "power.draw" in c]
        if not col:
            continue
        s = (df[col[0]].astype(str).str.extract(r"(\d+)")[0].astype(float))
        # Só amostras com a GPU SOB CARGA (> 20 W); o mesmo filtro usado em
        # scripts/make_results.py, para que gráficos e tabelas coincidam.
        if pcol:
            pw = (df[pcol[0]].astype(str).str.extract(r"([\d.]+)")[0].astype(float))
            s = s[(s > 0) & (pw > 20.0)]
        else:
            s = s[s > 0]
        vals.extend((s / 1000.0).tolist())  # MHz -> GHz
    if not vals:
        print(f"  aviso: sem telemetria ({pattern}); usando clock {default} GHz")
        return default, False
    vals.sort()
    med = vals[len(vals) // 2]
    print(f"  clock de SM medido (mediana da telemetria): {med:.3f} GHz "
          f"({len(vals)} amostras)")
    return med, True


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print(f"  pulando: {name} nao existe")
        return None
    df = pd.read_csv(p)
    return df if len(df) else None


def agg_runs(df, keys, value="median_ms"):
    """Mediana entre as rodadas (run_id) -- a estatistica reportada."""
    return df.groupby(keys, as_index=False)[value].median()


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    print(f"  escrito: plots/{name}")


def color_for(row):
    return COLORS.get(row["dtype_in"], "#333333")


# ---------------------------------------------------------------------- B1
def plot_b1(clock):
    df = load("b1_gemm.csv")
    if df is None:
        return
    df = df[(df["median_ms"] > 0) & (df["tflops"] > 0)].copy()
    if not len(df):
        print("  B1 sem linhas validas")
        return
    g = df.groupby(["kernel", "dtype_in", "dtype_acc", "N"], as_index=False).agg(
        tflops=("tflops", "median"), median_ms=("median_ms", "median"))

    # --- TFLOPS vs N ---
    fig, ax = plt.subplots()
    for (kern, din, dacc), sub in g.groupby(["kernel", "dtype_in", "dtype_acc"]):
        sub = sub.sort_values("N")
        ls = "--" if kern.startswith("C") else "-"
        mk = "o" if kern.startswith("K") else "s"
        ax.plot(sub["N"], sub["tflops"], ls, marker=mk,
                color=COLORS.get(din, "#333"), label=f"{kern}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(g["N"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yscale("log")
    ax.set_xlabel("N (matrizes N x N x N)")
    ax.set_ylabel("Throughput [TFLOPS]  (INT8 em TOPS)")
    ax.set_title("Escada de GEMM na RTX 4060 Laptop: do kernel ingenuo ao cuBLAS")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    save(fig, "b1_tflops_vs_n.png")

    # --- barras em N=4096 com picos teoricos ---
    n0 = 4096
    b = g[g["N"] == n0].sort_values("tflops")
    if len(b):
        fig, ax = plt.subplots(figsize=(12, 6.5))
        xs = range(len(b))
        cols = [COLORS.get(d, "#333") for d in b["dtype_in"]]
        bars = ax.bar(list(xs), b["tflops"], color=cols)
        # Linhas de pico, uma por VALOR distinto (TF32 e FP32 coincidem,
        # assim como FP16-acc16 e FP8), rotuladas à esquerda para não colidir.
        drawn, by_value = {}, {}
        for _, r in b.iterrows():
            k = peak_key(r["dtype_in"], r["dtype_acc"])
            pk = peak_tflops(k, N_SMS, clock)
            drawn[k] = pk
            by_value.setdefault(round(pk, 1), []).append((k, r["dtype_in"]))
        for pk, entries in sorted(by_value.items()):
            keys = sorted({k for k, _ in entries})
            col = COLORS.get(entries[0][1], "#333")
            ax.axhline(pk, ls="--", lw=1.2, color=col, alpha=0.85, zorder=1)
            ax.text(-0.45, pk * 1.03, f"pico {' = '.join(keys)}: {pk:.1f}",
                    va="bottom", ha="left", fontsize=8.5, color=col, zorder=6)
        for i, (rect, (_, r)) in enumerate(zip(bars, b.iterrows())):
            pk = drawn[peak_key(r["dtype_in"], r["dtype_acc"])]
            pct = 100.0 * r["tflops"] / pk if pk else 0
            # alterna a altura do rótulo para barras vizinhas de valor parecido
            off = 1.04 if i % 2 == 0 else 1.22
            ax.text(rect.get_x() + rect.get_width() / 2,
                    rect.get_height() * off,
                    f"{r['tflops']:.1f}\n({pct:.0f}% do pico)",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(b["kernel"], rotation=35, ha="right", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylabel("Throughput [TFLOPS]  (INT8 em TOPS)")
        ax.set_title(f"N = {n0}: throughput medido e percentual do pico teórico\n"
                     f"(clock de SM medido sob carga: {clock:.2f} GHz, {N_SMS} SMs)")
        ax.set_xlim(-0.65, len(b) - 0.35)
        ax.set_ylim(top=max(drawn.values()) * 3.0)
        ax.margins(y=0.25)
        save(fig, "b1_bar_4096.png")

    # --- roofline ---
    bw = None
    b0 = load("b0_bandwidth.csv")
    if b0 is not None:
        cp = b0[b0["test"] == "copy_float4"]
        if len(cp):
            bw = float(cp["gbs_effective"].median())
    if bw is None:
        print("  roofline pulado: falta B0")
        return
    fig, ax = plt.subplots()
    ai = [2 ** (i / 4.0) for i in range(0, 57)]  # 2^0 .. 2^14, 4 pontos/oitava
    roofs = [("fp32_cuda", "pico FP32 (CUDA cores)", COLORS["fp32"]),
             ("fp16_acc32", "pico FP16/BF16 Tensor (acc FP32)", COLORS["fp16"]),
             ("fp16_acc16", "pico FP16 Tensor (acc FP16)", "#0b4f8a"),
             ("int8_acc32i", "pico INT8 Tensor (TOPS)", COLORS["int8"])]
    top = 0.0
    for key, lbl, col in roofs:
        pk = peak_tflops(key, N_SMS, clock)
        top = max(top, pk)
        unit = "TOPS" if "int8" in key else "TFLOPS"
        ax.plot(ai, [min(bw * x / 1000.0, pk) for x in ai], color=col, lw=1.8,
                label=f"{lbl} = {pk:.0f} {unit}")
    # Teto de banda: só até encostar no maior pico (depois vira linha inútil).
    ax.plot([x for x in ai if bw * x / 1000.0 <= top * 1.05],
            [bw * x / 1000.0 for x in ai if bw * x / 1000.0 <= top * 1.05],
            color="black", ls=":", lw=1.5,
            label=f"teto de banda = {bw:.0f} GB/s (medido em B0)")
    pts = []
    for (kern, din, dacc), sub in g.groupby(["kernel", "dtype_in", "dtype_acc"]):
        s4 = sub[sub["N"] == n0]
        if not len(s4):
            s4 = sub.sort_values("N").tail(1)
        n = int(s4["N"].iloc[0])
        pts.append((arithmetic_intensity(n, din), float(s4["tflops"].iloc[0]),
                    kern.split("_")[0], din))
    pts.sort(key=lambda t: t[1])
    for i, (x, y, lbl, din) in enumerate(pts):
        ax.scatter([x], [y], s=60, color=COLORS.get(din, "#333"), zorder=5,
                   edgecolor="white", linewidth=0.8)
        # alterna o lado do rótulo para pontos de intensidade parecida
        dx, ha = ((7, "left") if i % 2 == 0 else (-7, "right"))
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(dx, -3),
                    fontsize=9, ha=ha, zorder=6)
    ax.set_ylim(min(y for _, y, _, _ in pts) * 0.45, top * 2.2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Intensidade aritmética teórica [FLOP/byte]  "
                  "(modelo de tráfego mínimo: ler A e B, escrever C)")
    ax.set_ylabel("Throughput [TFLOPS]")
    ax.set_title("Roofline da RTX 4060 Laptop com os kernels de B1 (N = 4096)\n"
                 "todos os kernels estão na região limitada por cálculo")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
    save(fig, "b1_roofline.png")


# ---------------------------------------------------------------------- B2
def plot_b2():
    df = load("b2_accum.csv")
    if df is None:
        return
    g = df.groupby("N", as_index=False).median(numeric_only=True).sort_values("N")
    fig, ax = plt.subplots()
    ax.plot(g["N"], g["tflops_cublas_acc32"], "-o", color=COLORS["fp16"],
            label="cuBLAS C3: FP16 in, acumulação FP32")
    ax.plot(g["N"], g["tflops_cublas_acc16"], "-s", color="#0b4f8a",
            label="cuBLAS C4: FP16 in, acumulação FP16")
    ax.plot(g["N"], g["tflops_wmma_acc32"], "--o", color="#7fb3d5",
            label="WMMA K3: acumulador FP32")
    ax.plot(g["N"], g["tflops_wmma_acc16"], "--s", color="#154360",
            label="WMMA K3h: acumulador FP16")
    ax.set_xscale("log", base=2)
    ax.set_xticks(g["N"].tolist())
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("N (matrizes N x N x N)")
    ax.set_ylabel("Throughput [TFLOPS]")
    ax2 = ax.twinx()
    ax2.plot(g["N"], g["ratio_acc16_over_acc32"], "-^", color="crimson",
             label="razão medida acc16 / acc32 (cuBLAS)")
    ax2.axhline(2.0, ls="--", color="crimson", alpha=0.6)
    ax2.text(g["N"].iloc[-1], 2.03, "2× (previsto pelo hardware: 1024 vs 512 FLOP/clock/SM) ",
             color="crimson", fontsize=9, ha="right", va="bottom")
    ax2.set_ylabel("Razão acc16 / acc32", color="crimson")
    ax2.set_ylim(0, max(2.4, float(g["ratio_acc16_over_acc32"].max()) * 1.2))
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Acumular em FP16 vs FP32 nos Tensor Cores (GeForce Ada)\n"
                 "a razão medida fica bem abaixo do 2× previsto")
    save(fig, "b2_accum.png")


# ---------------------------------------------------------------------- B3
def plot_b3(kernel_names=None):
    df = load("b3_shapes.csv")
    if df is None:
        return
    df = df[df["median_ms"] > 0]
    g = df.groupby(["kernel", "dtype_in", "M", "N", "K", "notes"],
                   as_index=False)["tflops"].median()
    for grp, title, fname in [
            ("quadrado", "M = N = K variando em torno de 4096",
             "b3_shapes.png"),
            ("so_K", "M = N = 4096, variando apenas K", "b3_shapes_k.png")]:
        sub = g[g["notes"] == grp]
        if not len(sub):
            continue
        fig, ax = plt.subplots(figsize=(11, 6))
        kerns = sorted(sub["kernel"].unique())
        labels = sorted(sub["K"].unique()) if grp == "so_K" else sorted(sub["M"].unique())
        width = 0.8 / max(len(kerns), 1)
        for i, kern in enumerate(kerns):
            s = sub[sub["kernel"] == kern]
            key = "K" if grp == "so_K" else "M"
            s = s.set_index(key).reindex(labels).reset_index()
            xs = [x + i * width for x in range(len(labels))]
            din = kern_dtype(kern)
            bars = ax.bar(xs, s["tflops"], width=width * 0.95,
                          color=COLORS.get(din, "#333"), label=kern)
            for rect, (_, r) in zip(bars, s.iterrows()):
                if math.isnan(r["tflops"]):
                    continue
                txt = f"{r['tflops']:.0f}"
                if kernel_names:
                    nm = kernel_names.get(grp, {}).get((kern, int(r[key])))
                    if nm:
                        txt += f"\n{nm}"
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                        txt, ha="center", va="bottom", fontsize=7)
        ax.set_xticks([x + 0.4 - width / 2 for x in range(len(labels))])
        ax.set_xticklabels([str(x) for x in labels])
        ax.set_xlabel("K" if grp == "so_K" else "M = N = K")
        ax.set_ylabel("Throughput [TFLOPS]")
        ax.set_title(f"Sensibilidade do cuBLAS ao formato da matriz: {title}")
        ax.legend(fontsize=9)
        ax.margins(y=0.18)
        save(fig, fname)


def load_kernel_names():
    """Mapa (variante, valor do eixo) -> rótulo curto do kernel que o cuBLAS
    escolheu, a partir de results/b3_kernel_names.csv (coletado com nsys)."""
    import csv as _csv
    p = os.path.join(RES, "b3_kernel_names.csv")
    if not os.path.exists(p):
        print("  B3: sem b3_kernel_names.csv (rode scripts/b3_kernel_names.sh)")
        return {}
    def short(n):
        for tag in ("ldg8", "align1", "align2", "align4", "align8"):
            if tag in n:
                return tag
        return "sgemm" if "sgemm" in n else n[:18]
    # Dois mapas separados: as formas quadradas são indexadas por M e as do
    # grupo "só K" por K. Sem isso, 4096x4096x4095 sobrescreveria a entrada
    # da forma quadrada 4096.
    out = {"quadrado": {}, "so_K": {}}
    with open(p, newline="") as fh:
        for r in _csv.DictReader(fh):
            m, n, k = (int(x) for x in r["forma"].split("x"))
            names = [x for x in r["kernels"].split("|") if x]
            fp16 = [x for x in names if ("f16" in x or "fp16" in x
                                         or "tensorop" in x)]
            fp32 = [x for x in names if x not in fp16]
            targets = []
            if m == n == k:
                targets.append(("quadrado", m))
            if m == n == 4096:
                targets.append(("so_K", k))
            for grp, key in targets:
                if fp16:
                    out[grp][("C3_cublas_fp16_acc32", key)] = short(fp16[0])
                if fp32:
                    out[grp][("C1_cublas_fp32_pedantic", key)] = short(fp32[0])
    return out


def kern_dtype(kern):
    for d in ("fp16", "bf16", "int8", "tf32", "fp8", "fp32"):
        if d in kern:
            return d
    return "fp32"


# ---------------------------------------------------------------------- B4
def plot_b4():
    df = load("b4_numerics.csv")
    if df is None:
        return
    sub = df[(df["bench"] == "b4_error_vs_k") & (df["rel_fro_err"] > 0)]
    if not len(sub):
        print("  B4 sem linhas de error_vs_k")
        return
    g = sub.groupby(["kernel", "dtype_in", "dtype_acc", "K"],
                    as_index=False)["rel_fro_err"].median()
    # Estilos explícitos: TF32 e FP16/acc32 têm erro IDÊNTICO (ambos com 10
    # bits de mantissa), então sobrepõem-se; marcadores e traços diferentes
    # deixam isso visível em vez de esconder uma curva sob a outra.
    STYLE = {
        "C2_cublas_tf32":       dict(color=COLORS["tf32"], ls="-",   marker="^",
                                     ms=9,  lw=3.0, zorder=2,
                                     label="TF32 in / acc FP32 (cuBLAS C2)"),
        "C3_cublas_fp16_acc32": dict(color=COLORS["fp16"], ls="-",   marker="o",
                                     ms=5,  lw=1.8, zorder=3,
                                     label="FP16 in / acc FP32 (cuBLAS C3)"),
        "C5_cublas_bf16_acc32": dict(color=COLORS["bf16"], ls="-",   marker="s",
                                     ms=5,  lw=1.8, zorder=3,
                                     label="BF16 in / acc FP32 (cuBLAS C5)"),
        "C6_cublas_int8_acc32i":dict(color=COLORS["int8"], ls="-",   marker="D",
                                     ms=5,  lw=1.8, zorder=3,
                                     label="INT8 in / acc INT32 (cuBLAS C6)"),
        "C4_cublas_fp16_acc16": dict(color="#0b4f8a",      ls="--",  marker="v",
                                     ms=6,  lw=1.8, zorder=4,
                                     label="FP16 in / acc FP16 (cuBLAS C4)"),
        "K3h_wmma_naive_acc16": dict(color="#6a1b9a",      ls="-.",  marker="*",
                                     ms=11, lw=1.8, zorder=5,
                                     label="FP16 in / acc FP16 (K3h, WMMA próprio)"),
    }
    fig, ax = plt.subplots()
    for (kern, din, dacc), s in g.groupby(["kernel", "dtype_in", "dtype_acc"]):
        s = s.sort_values("K")
        stl = dict(STYLE.get(kern, dict(color=COLORS.get(din, "#333"), ls="-",
                                        marker="o", ms=5, lw=1.8, zorder=3,
                                        label=f"{din} / acc {dacc} ({kern})")))
        lbl = stl.pop("label")
        ax.plot(s["K"], s["rel_fro_err"], label=lbl, **stl)
    ks = sorted(g["K"].unique())
    # Linha de referência ~sqrt(K), ancorada no K3h em K=256.
    anc = g[(g["kernel"] == "K3h_wmma_naive_acc16") & (g["K"] == ks[0])]
    a0 = float(anc["rel_fro_err"].iloc[0]) if len(anc) else float(g["rel_fro_err"].median())
    ax.plot(ks, [a0 * math.sqrt(k / ks[0]) for k in ks], ":", color="gray",
            lw=1.5, zorder=1,
            label=r"referência $\propto \sqrt{K}$ (passeio aleatório)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("K (profundidade da redução), M = N = 1024")
    ax.set_ylabel(r"Erro relativo de Frobenius  $\|C-C_{ref}\|_F / \|C_{ref}\|_F$")
    ax.set_title("O erro cresce com K — e quem decide quanto é o ACUMULADOR\n"
                 "(referência: GEMM em FP64 na GPU; M = N = 1024)")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
    ax.set_ylim(top=float(g["rel_fro_err"].max()) * 4)
    save(fig, "b4_error_vs_k.png")

    # barras de erro por formato (N=4096 se existir)
    fm = df[(df["bench"] == "b4_formats") & (df["rel_fro_err"] >= 0)]
    if len(fm):
        n0 = 4096 if (fm["N"] == 4096).any() else int(fm["N"].max())
        fm = fm[fm["N"] == n0].groupby(["kernel", "dtype_in"], as_index=False)[
            "rel_fro_err"].median().sort_values("rel_fro_err")
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar(range(len(fm)), fm["rel_fro_err"].clip(lower=1e-16),
               color=[COLORS.get(d, "#333") for d in fm["dtype_in"]])
        for i, v in enumerate(fm["rel_fro_err"]):
            ax.text(i, max(v, 1e-16), f"{v:.1e}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(range(len(fm)))
        ax.set_xticklabels(fm["kernel"], rotation=35, ha="right", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylabel("Erro relativo de Frobenius")
        ax.set_title(f"Erro de cada formato em N = {n0} (referencia FP64)")
        ax.margins(y=0.2)
        save(fig, "b4_error_por_formato.png")


# ---------------------------------------------------------------------- B0
def plot_b0():
    df = load("b0_bandwidth.csv")
    if df is None:
        return
    g = df.groupby("test", as_index=False)[["gbs_effective", "gbs_theoretical"]].median()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.bar(range(len(g)), g["gbs_effective"], color="#4c72b0")
    theo = float(g["gbs_theoretical"].iloc[0])
    ax.axhline(theo, ls="--", color="black")
    ax.text(len(g) - 0.5, theo, f" teorico {theo:.0f} GB/s", va="bottom", fontsize=9)
    for i, v in enumerate(g["gbs_effective"]):
        ax.text(i, v, f"{v:.0f}\n({100*v/theo:.0f}%)", ha="center", va="bottom",
                fontsize=9)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g["test"], fontsize=10)
    ax.set_ylabel("Banda efetiva [GB/s]")
    ax.set_title("B0: banda de memoria medida vs teorica (buffer de 1 GiB)")
    ax.margins(y=0.2)
    save(fig, "b0_bandwidth.png")


def main():
    print("Gerando graficos em plots/ ...")
    clock, measured = measured_clock_ghz()
    plot_b0()
    plot_b1(clock)
    plot_b2()
    plot_b3(load_kernel_names())
    plot_b4()
    if not measured:
        print("\nATENCAO: picos teoricos calculados com clock PADRAO, nao medido.")
        print("Rode os benchmarks com scripts/telemetry.sh para ter o clock real.")
    print("Pronto.")


if __name__ == "__main__":
    main()
