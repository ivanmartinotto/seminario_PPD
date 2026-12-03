#!/usr/bin/env python3
"""B7 (opcional) — mixed precision training: ResNet-18 no CIFAR-10, 3 epocas.

Tres regimes: FP32 puro (com TF32 DESLIGADO, para a comparacao ser justa),
AMP FP16 (autocast + GradScaler) e AMP BF16 (sem GradScaler, pois o BF16 tem
a faixa do FP32).

Metricas: tempo por epoca, imagens/s, VRAM de pico, acuracia de teste final e
a evolucao do fator de escala do GradScaler (loga a cada 100 iteracoes).

Uso: python python/b7_amp_training.py [--epochs 3] [--batch 256]
Baixa o CIFAR-10 (~170 MB) em data/.
"""
import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

OUT_CSV = "results/b7_amp.csv"
SCALE_CSV = "results/b7_loss_scale.csv"


def loaders(batch, workers=4):
    tr = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize((0.4914, 0.4822, 0.4465),
                                (0.2470, 0.2435, 0.2616))])
    te = T.Compose([T.ToTensor(),
                    T.Normalize((0.4914, 0.4822, 0.4465),
                                (0.2470, 0.2435, 0.2616))])
    dtr = torchvision.datasets.CIFAR10("data", train=True, download=True, transform=tr)
    dte = torchvision.datasets.CIFAR10("data", train=False, download=True, transform=te)
    return (torch.utils.data.DataLoader(dtr, batch_size=batch, shuffle=True,
                                        num_workers=workers, pin_memory=True,
                                        drop_last=True, persistent_workers=workers > 0),
            torch.utils.data.DataLoader(dte, batch_size=512, shuffle=False,
                                        num_workers=workers, pin_memory=True))


def make_model():
    # ResNet-18 adaptada ao CIFAR-10 (32x32): conv 3x3 e sem maxpool inicial.
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m.cuda().to(memory_format=torch.channels_last)


@torch.inference_mode()
def test_acc(model, dl, amp_dtype):
    model.eval()
    ok = tot = 0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        if amp_dtype is None:
            out = model(x)
        else:
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(x)
        ok += (out.argmax(1) == y).sum().item()
        tot += y.numel()
    return 100.0 * ok / tot


def run(regime, epochs, batch, scale_log, init_scale=0.0, growth_interval=0):
    """regime: 'fp32' | 'amp_fp16' | 'amp_bf16'"""
    # TF32 so e permitido fora do regime fp32 puro.
    pure = (regime == "fp32")
    torch.backends.cuda.matmul.allow_tf32 = not pure
    torch.backends.cudnn.allow_tf32 = not pure
    torch.backends.cudnn.benchmark = True

    amp_dtype = {"fp32": None, "amp_fp16": torch.float16,
                 "amp_bf16": torch.bfloat16}[regime]
    use_scaler = (regime == "amp_fp16")

    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    lossf = nn.CrossEntropyLoss()
    # init_scale/growth_interval != 0 só na demonstração do mecanismo de loss
    # scaling (ver --init-scale); no treino normal usamos os padrões do PyTorch
    # (init_scale = 2^16, growth_interval = 2000).
    skw = {}
    if init_scale:
        skw["init_scale"] = init_scale
    if growth_interval:
        skw["growth_interval"] = growth_interval
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, **skw)
    dtr, dte = loaders(batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.4, epochs=epochs, steps_per_epoch=len(dtr))

    torch.cuda.reset_peak_memory_stats()
    # Medimos DUAS coisas:
    #  - tempo de parede da época (inclui o dataloader na CPU);
    #  - tempo só do passo de GPU (forward+backward+step), com cudaEvent.
    # ResNet-18 em 32x32 é pequena: o pipeline de dados pode dominar e esconder
    # o ganho do AMP. Reportar os dois separa o que o AMP acelera do que ele
    # não acelera — que é a lei de Amdahl na prática.
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    epoch_times, gpu_times, it = [], [], 0
    for ep in range(epochs):
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gpu_ms = 0.0
        for x, y in dtr:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            ev0.record()
            opt.zero_grad(set_to_none=True)
            if amp_dtype is None:
                loss = lossf(model(x), y)
                loss.backward()
                opt.step()
            else:
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = lossf(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            ev1.record()
            ev1.synchronize()
            gpu_ms += ev0.elapsed_time(ev1)
            sched.step()
            # A spec pede log a cada 100 iterações; com 3 épocas isso daria ~6
            # pontos e os ajustes do GradScaler (que acontecem nas primeiras
            # iterações) não apareceriam. Logamos TODAS as iterações.
            scale_log.append({"regime": regime, "iter": it, "epoch": ep,
                              "scale": scaler.get_scale() if use_scaler else "",
                              "loss": f"{loss.item():.4f}"})
            it += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        gpu_times.append(gpu_ms / 1e3)
        n_img = len(dtr) * batch
        print(f"  [{regime}] epoca {ep+1}/{epochs}: parede {dt:.1f} s "
              f"({n_img/dt:.0f} img/s) | GPU {gpu_ms/1e3:.1f} s "
              f"({n_img/(gpu_ms/1e3):.0f} img/s) | loss {loss.item():.3f}")

    acc = test_acc(model, dte, amp_dtype)
    n_img = len(dtr) * batch
    med = sorted(epoch_times)[len(epoch_times) // 2]
    gmed = sorted(gpu_times)[len(gpu_times) // 2]
    row = {"regime": regime, "epochs": epochs, "batch": batch,
           "s_por_epoca_mediana": f"{med:.3f}",
           "s_gpu_por_epoca_mediana": f"{gmed:.3f}",
           "imagens_por_s": f"{n_img/med:.1f}",
           "imagens_por_s_gpu": f"{n_img/gmed:.1f}",
           "fracao_do_tempo_na_gpu": f"{gmed/med:.3f}",
           "vram_pico_gib": f"{torch.cuda.max_memory_allocated()/2**30:.3f}",
           "acuracia_teste_pct": f"{acc:.2f}",
           "tf32_ligado": int(not pure),
           "scaler_final": scaler.get_scale() if use_scaler else ""}
    print(f"  [{regime}] mediana parede {med:.1f} s/epoca ({n_img/med:.0f} img/s), "
          f"GPU {gmed:.1f} s/epoca ({n_img/gmed:.0f} img/s, "
          f"{100*gmed/med:.0f}% do tempo), VRAM {row['vram_pico_gib']} GiB, "
          f"acuracia {acc:.2f}%")
    del model, opt
    torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--regimes", default="fp32,amp_fp16,amp_bf16")
    ap.add_argument("--init-scale", type=float, default=0.0,
                    help="escala inicial do GradScaler (0 = padrao 2^16). "
                         "Valores altos forcam overflow e tornam visivel o "
                         "mecanismo dinamico de backoff.")
    ap.add_argument("--growth-interval", type=int, default=0,
                    help="iteracoes sem overflow antes de aumentar a escala "
                         "(0 = padrao 2000)")
    ap.add_argument("--tag", default="",
                    help="sufixo dos arquivos de saida (para nao sobrescrever "
                         "a execucao principal)")
    a = ap.parse_args()
    out_csv = OUT_CSV.replace(".csv", f"{a.tag}.csv")
    scale_csv = SCALE_CSV.replace(".csv", f"{a.tag}.csv")
    os.makedirs("results", exist_ok=True)

    rows, scale_log = [], []
    for r in a.regimes.split(","):
        print(f"\n=== B7: {r} ===")
        rows.append(run(r, a.epochs, a.batch, scale_log, a.init_scale,
                        a.growth_interval))

    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(scale_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["regime", "iter", "epoch", "scale", "loss"])
        w.writeheader()
        w.writerows(scale_log)
    print(f"\nB7 concluido -> {out_csv} e {scale_csv}")


if __name__ == "__main__":
    main()
