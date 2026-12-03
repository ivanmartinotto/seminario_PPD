#!/usr/bin/env python3
"""Graficos de B7: comparacao dos regimes e evolucao do fator de escala.

Mostra DOIS throughputs: o de parede (inclui o dataloader na CPU) e o do
passo de GPU. A diferenca entre os dois speedups e a lei de Amdahl na pratica.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COL = {"fp32": "#7f7f7f", "amp_fp16": "#1f77b4", "amp_bf16": "#2ca02c"}
LBL = {"fp32": "FP32 puro\n(TF32 desligado)", "amp_fp16": "AMP FP16\n(+ GradScaler)",
       "amp_bf16": "AMP BF16\n(sem scaler)"}

plt.rcParams.update({"figure.dpi": 150, "font.size": 12,
                     "figure.facecolor": "white", "axes.grid": True,
                     "grid.alpha": 0.3})

df = pd.read_csv("results/b7_amp.csv")
os.makedirs("plots", exist_ok=True)

fig, axs = plt.subplots(1, 4, figsize=(16, 5.8))
panels = [
    ("imagens_por_s",     "Imagens/s (tempo de parede)", "Treino ponta a ponta"),
    ("imagens_por_s_gpu", "Imagens/s (só passo de GPU)", "Só o cálculo na GPU"),
    ("vram_pico_gib",     "VRAM de pico [GiB]",          "Memória"),
    ("acuracia_teste_pct", "Acurácia de teste [%]",      "Qualidade"),
]
for ax, (col, ylab, title) in zip(axs, panels):
    vals = [float(r[col]) for _, r in df.iterrows()]
    for i, (_, r) in enumerate(df.iterrows()):
        v = float(r[col])
        ax.bar(i, v, color=COL.get(r["regime"], "#333"))
        ax.text(i, v, f"{v:.2f}" if v < 100 else f"{v:.0f}", ha="center",
                va="bottom", fontsize=10)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([LBL.get(r["regime"], r["regime"]) for _, r in df.iterrows()],
                       fontsize=8)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.margins(y=0.18)

base = df[df["regime"] == "fp32"]
if len(base):
    b_wall = float(base["imagens_por_s"].iloc[0])
    b_gpu = float(base["imagens_por_s_gpu"].iloc[0])
    sp = []
    for _, r in df.iterrows():
        if r["regime"] == "fp32":
            continue
        sp.append(f"{r['regime']} {float(r['imagens_por_s'])/b_wall:.2f}×")
    frac = float(base["fracao_do_tempo_na_gpu"].iloc[0])
    fig.suptitle("B7: mixed precision training (ResNet-18 / CIFAR-10, 3 épocas, "
                 "lote 256) — speedup sobre FP32 puro: " + ", ".join(sp)
                 + f"\n{100*frac:.0f}% do tempo de época é GPU, então o ganho "
                   "de parede e o do passo de GPU coincidem "
                   "(o pipeline de dados não é gargalo aqui)",
                 fontsize=11)
fig.tight_layout()
fig.savefig("plots/b7_amp.png")
print("escrito: plots/b7_amp.png")

# ---- fator de escala: execução real (sem overflow) + demonstração forçada ----
import os as _os
fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, (path, title) in zip(axs, [
        ("results/b7_loss_scale.csv",
         "Treino real: nenhum overflow em 585 iterações\n"
         "o fator fica no valor inicial 2$^{16}$"),
        ("results/b7_loss_scale_scaledemo.csv",
         "Demonstração do mecanismo: escala inicial 2$^{39}$\n"
         "(propositalmente alta) e growth_interval = 50")]):
    if not _os.path.exists(path):
        ax.set_visible(False)
        continue
    sc = pd.read_csv(path)
    sc = sc[sc["regime"] == "amp_fp16"].dropna(subset=["scale"])
    if not len(sc):
        ax.set_visible(False)
        continue
    d = sc["scale"].diff()
    nd, nu = int((d < 0).sum()), int((d > 0).sum())
    ax.step(sc["iter"], sc["scale"], where="post", color="#1f77b4", lw=1.8)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Iteração de treino")
    ax.set_title(f"{title}\n{nd} reduções (overflow) e {nu} aumentos",
                 fontsize=10)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("Fator de escala da loss (GradScaler)")
fig.suptitle("Loss scaling dinâmico: o fator cai pela metade quando o gradiente "
             "estoura em FP16\ne dobra após N passos sem overflow", fontsize=12)
fig.tight_layout()
fig.savefig("plots/b7_loss_scale.png")
print("escrito: plots/b7_loss_scale.png")
