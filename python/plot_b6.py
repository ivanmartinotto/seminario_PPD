#!/usr/bin/env python3
"""Graficos de B6: memoria, velocidade e qualidade por formato de quantizacao.

O painel do decode traz o TETO DE BANDA de cada formato, calculado com a banda
de leitura medida em B0: no decode com lote 1 cada token exige reler todos os
pesos, entao tok/s <= banda / bytes_de_peso. E esse teto que mostra se a
quantizacao converteu a economia de bytes em velocidade -- ou nao.
"""
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COL = {"fp16": "#1f77b4", "int8": "#ff7f0e", "nf4": "#9467bd"}
NAME = {"fp16": "FP16", "int8": "INT8\n(LLM.int8)", "nf4": "NF4\n(4 bits)"}

plt.rcParams.update({"figure.dpi": 150, "font.size": 12,
                     "figure.facecolor": "white", "axes.grid": True,
                     "grid.alpha": 0.3})

df = pd.read_csv("results/b6_llm.csv")
df = df[df["load_ok"] == 1].reset_index(drop=True)
if not len(df):
    raise SystemExit("results/b6_llm.csv sem execucoes bem-sucedidas")

# banda de leitura medida em B0
bw = st.median([float(r["gbs_effective"])
                for r in csv.DictReader(open("results/b0_bandwidth.csv"))
                if r["test"] == "read_only_float4"])

df["ceiling_tok_s"] = 1e3 / (df["weights_gib"] * 1.073741824 / bw * 1e3)
model = df["model"].iloc[0].split("/")[-1]
xs = range(len(df))
labels = [NAME.get(f, f) for f in df["format"]]
cols = [COL.get(f, "#333") for f in df["format"]]

fig, axs = plt.subplots(1, 4, figsize=(17, 5.8))

# 1) memoria
ax = axs[0]
w = 0.38
ax.bar([x - w/2 for x in xs], df["weights_gib"], w, color=cols, label="pesos")
ax.bar([x + w/2 for x in xs], df["vram_peak_gib"], w, color=cols, alpha=0.45,
       label="VRAM de pico (com KV cache)")
for i, r in df.iterrows():
    ax.text(i - w/2, r["weights_gib"], f"{r['weights_gib']:.2f}", ha="center",
            va="bottom", fontsize=9)
    ax.text(i + w/2, r["vram_peak_gib"], f"{r['vram_peak_gib']:.2f}", ha="center",
            va="bottom", fontsize=9)
ax.axhline(8.0, ls="--", color="red")
ax.text(-0.45, 8.05, "8 GiB da RTX 4060", color="red", va="bottom",
        ha="left", fontsize=9)
ax.set_ylabel("GiB")
ax.set_title("Memória")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.93))
ax.set_ylim(0, 9.6)

# 2) decode com teto de banda
ax = axs[1]
ax.bar(xs, df["decode_tok_s_256"], color=cols)
for i, r in df.iterrows():
    ax.hlines(r["ceiling_tok_s"], i - 0.42, i + 0.42, color="black", ls="--",
              lw=1.6)
    ax.text(i, r["ceiling_tok_s"] * 1.04, f"teto {r['ceiling_tok_s']:.0f}",
            ha="center", va="bottom", fontsize=8)
    pct = 100 * r["decode_tok_s_256"] / r["ceiling_tok_s"]
    ax.text(i, r["decode_tok_s_256"], f"{r['decode_tok_s_256']:.1f}\n({pct:.0f}% do teto)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Decode [tokens/s]")
ax.set_title(f"Geração (lote 1, 256 tokens)\nteto = {bw:.0f} GB/s ÷ bytes de peso")
ax.set_ylim(0, float(df["ceiling_tok_s"].max()) * 1.35)

# 3) prefill
ax = axs[2]
ax.bar(xs, df["prefill_ms_512"], color=cols)
for i, r in df.iterrows():
    ax.text(i, r["prefill_ms_512"], f"{r['prefill_ms_512']:.0f}", ha="center",
            va="bottom", fontsize=9)
ax.set_ylabel("Latência [ms]")
ax.set_title("Prefill de 512 tokens\n(regime limitado por cálculo)")
ax.margins(y=0.18)

# 4) perplexidade
ax = axs[3]
if df["perplexity_wikitext2"].notna().any():
    base = float(df[df["format"] == "fp16"]["perplexity_wikitext2"].iloc[0])
    ax.bar(xs, df["perplexity_wikitext2"], color=cols)
    for i, r in df.iterrows():
        d = 100 * (r["perplexity_wikitext2"] / base - 1)
        ax.text(i, r["perplexity_wikitext2"],
                f"{r['perplexity_wikitext2']:.2f}"
                + ("" if i == 0 else f"\n({d:+.1f}%)"),
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, float(df["perplexity_wikitext2"].max()) * 1.25)
ax.set_ylabel("Perplexidade (WikiText-2)")
ax.set_title("Qualidade\n(menor é melhor)")

for ax in axs:
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)

fig.suptitle(
    f"B6: quantização de LLM na RTX 4060 Laptop — {model}\n"
    "o FP16 já roda a 83% do teto de banda; INT8 e NF4 reduzem os bytes lidos "
    "mas o kernel de dequantização do bitsandbytes come o ganho",
    fontsize=12)
fig.tight_layout()
os.makedirs("plots", exist_ok=True)
fig.savefig("plots/b6_llm.png")
print("escrito: plots/b6_llm.png")
