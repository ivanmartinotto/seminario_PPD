#!/usr/bin/env python3
"""Confere o criterio de aceite: medianas das 3 rodadas com < 5% de variacao."""
import csv, collections, sys, os

LIM = 5.0
problems = []

def load(path, keyf, valf):
    if not os.path.exists(path):
        return {}
    g = collections.defaultdict(list)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                v = float(r[valf])
            except (ValueError, KeyError):
                continue
            if v <= 0:
                continue
            g[keyf(r)].append(v)
    return g

def report(title, groups):
    print(f"\n-- {title} --")
    print(f"{'caso':<58} {'n':>2} {'min':>10} {'max':>10} {'spread%':>8}")
    for k in sorted(groups):
        vs = groups[k]
        if len(vs) < 2:
            continue
        lo, hi = min(vs), max(vs)
        spread = 100.0 * (hi - lo) / lo
        flag = "" if spread < LIM else "  <-- ACIMA DE 5%"
        if spread >= LIM:
            problems.append((title, k, spread))
        print(f"{k:<58} {len(vs):>2} {lo:>10.3f} {hi:>10.3f} {spread:>7.2f}%{flag}")

report("B0 banda (GB/s)",
       load("results/b0_bandwidth.csv", lambda r: r["test"], "gbs_effective"))
report("B1 mediana_ms por (kernel, N)",
       load("results/b1_gemm.csv",
            lambda r: f'{r["kernel"]} N={r["N"]}', "median_ms"))
report("B2 razao acc16/acc32 por N",
       load("results/b2_accum.csv", lambda r: f'N={r["N"]}',
            "ratio_acc16_over_acc32"))
report("B3 mediana_ms por (kernel, forma)",
       load("results/b3_shapes.csv",
            lambda r: f'{r["kernel"]} {r["M"]}x{r["N"]}x{r["K"]}', "median_ms"))

print()
if problems:
    print(f"ATENCAO: {len(problems)} caso(s) com variacao >= {LIM}% entre rodadas.")
    print("Investigue a telemetria (results/telemetry_*.csv) e registre no RESULTS.md.")
else:
    print(f"OK: todas as medianas comparaveis ficaram com variacao < {LIM}%.")
