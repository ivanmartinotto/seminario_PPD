#!/usr/bin/env python3
"""Consolida a saida `ncu --csv --page raw` numa tabela kernel x metrica (B5).

O formato `--page raw` e LARGO: uma linha por lancamento de kernel e uma
coluna por metrica. Agregamos por nome de kernel (varios lancamentos do mesmo
kernel viram uma linha) e mantemos so as colunas de interesse.
"""
import csv
import collections
import re
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/ncu/b5_raw.csv"
DST = sys.argv[2] if len(sys.argv) > 2 else "results/b5_ncu.csv"

# O `--page raw` emite TODAS as sub-metricas (.avg por SM, .min, .max, .sum).
# Escolhemos explicitamente a que queremos: `.sum` para contagens de instrucao
# (total do kernel, nao a media por SM) e `.avg.pct_...` para as utilizacoes.
# Agregacao ENTRE lancamentos: mediana — cada lancamento e o mesmo kernel com
# a mesma forma, entao somar contagens entre lancamentos nao teria sentido.
WANTED = [
    (["gpu__time_duration.sum"], "duracao_ns", "{:.0f}"),
    (["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
     "pct_throughput_sm", "{:.2f}"),
    (["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
     "pct_throughput_dram", "{:.2f}"),
    (["sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active",
      "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"],
     "pct_pipe_tensor", "{:.2f}"),
    (["sm__inst_executed_pipe_tensor_op_hmma_v2.sum",
      "sm__inst_executed_pipe_tensor_op_hmma.sum"],
     "inst_HMMA_por_lancamento", "{:.0f}"),
    (["sm__inst_executed_pipe_tensor_op_imma_v2.sum",
      "sm__inst_executed_pipe_tensor_op_imma.sum"],
     "inst_IMMA_por_lancamento", "{:.0f}"),
]


def num(x):
    x = (x or "").strip().replace(",", "")
    if not x or x in ("N/A", "n/a"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def shorten(name):
    """Nome de kernel legivel: tira assinatura C++ e wrappers do CUTLASS."""
    n = name.strip()
    m = re.search(r"cutlass[_a-z0-9]*gemm[_a-z0-9]*", n)
    if m:
        return m.group(0)
    n = n.split("(")[0]
    n = n.replace("void ", "").strip()
    return n.split("<")[0] if "<" in n else n


def main():
    lines = open(SRC, errors="replace").read().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"ID"')), None)
    if start is None:
        sys.exit(f"ERRO: cabecalho CSV nao encontrado em {SRC}. "
                 "O ncu rodou mesmo? Veja results/ncu/b5_stderr.txt")
    rows = list(csv.reader(lines[start:]))
    cols = rows[0]
    kcol = cols.index("Kernel Name")

    # localiza as colunas pedidas (nome EXATO, com alternativas)
    found = []
    for names, label, fmt in WANTED:
        idx = next((cols.index(n) for n in names if n in cols), None)
        if idx is None:
            print(f"  aviso: metrica ausente nesta coleta: {names[0]}")
            continue
        found.append((idx, label, fmt))
        print(f"  coluna usada para {label}: {cols[idx]}")

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    launches = collections.Counter()
    for r in rows[1:]:
        if len(r) <= kcol:
            continue
        k = shorten(r[kcol])
        launches[k] += 1
        for j, label, _ in found:
            v = num(r[j]) if j < len(r) else None
            if v is not None:
                agg[k][label].append(v)

    labels = [lab for _, lab, _ in found]
    fmt_of = {lab: f for _, lab, f in found}
    hmma_lab = "inst_HMMA_por_lancamento"
    imma_lab = "inst_IMMA_por_lancamento"

    def med(xs):
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

    out = []
    order = sorted(agg, key=lambda x: -(med(agg[x]["duracao_ns"])
                                        if agg[x].get("duracao_ns") else 0))
    for k in order:
        row = {"kernel": k, "lancamentos": launches[k]}
        for lab in labels:
            vs = agg[k].get(lab, [])
            row[lab] = fmt_of[lab].format(med(vs)) if vs else ""
        if not ({hmma_lab, imma_lab} & set(labels)):
            row["usa_tensor_core"] = "? (metrica nao coletada)"
        else:
            h = med(agg[k].get(hmma_lab, [0])) if agg[k].get(hmma_lab) else 0
            i = med(agg[k].get(imma_lab, [0])) if agg[k].get(imma_lab) else 0
            row["usa_tensor_core"] = "SIM" if (h > 0 or i > 0) else "nao"
        out.append(row)

    fields = ["kernel", "lancamentos"] + labels + ["usa_tensor_core"]
    with open(DST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    wid = max([len(r["kernel"]) for r in out] + [20])
    hdr = f"{'kernel':<{wid}}" + "".join(f"{f:>20}" for f in fields[1:])
    print(hdr)
    print("-" * len(hdr))
    for r in out:
        print(f"{r['kernel']:<{wid}}" + "".join(f"{str(r[f]):>20}" for f in fields[1:]))
    print(f"\nescrito: {DST}  ({len(out)} kernels)")


if __name__ == "__main__":
    main()
