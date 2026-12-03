#!/usr/bin/env bash
# B3 — descobre QUAL kernel o cuBLAS escolheu em cada forma, com nsys.
# Roda b3_shapes com filtro de uma forma por vez e extrai os nomes dos kernels
# gemm/sgemm/*mma* do relatorio. Saida: results/b3_kernel_names.csv
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/nsys
OUT=results/b3_kernel_names.csv

if ! command -v nsys >/dev/null; then
  echo "ERRO: nsys nao encontrado no PATH." >&2; exit 1
fi

# So precisamos dos NOMES dos kernels, nao de tempos: 1 repeticao basta.
export BENCH_WARMUP=0 BENCH_MIN_REPS=1 BENCH_MIN_MS=0 BENCH_MAX_REPS=1

echo "forma,kernels" > "$OUT"
SHAPES="4088x4088x4088 4095x4095x4095 4096x4096x4096 4097x4097x4097 \
4100x4100x4100 4104x4104x4104 4096x4096x4095 4096x4096x4097"

for s in $SHAPES; do
  echo "== $s =="
  rep="results/nsys/b3_${s}"
  nsys profile --force-overwrite true -o "$rep" --trace cuda \
       ./bin/b3_shapes 98 /dev/null "$s" > "results/nsys/b3_${s}.log" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "  nsys falhou (ver results/nsys/b3_${s}.log)"
    echo "$s,ERRO_NSYS" >> "$OUT"
    continue
  fi
  names=$(nsys stats --report cuda_gpu_kern_sum --format csv "$rep.nsys-rep" 2>/dev/null \
          | awk -F',' 'NR>1 {print $NF}' \
          | grep -iE "gemm|mma|tensor" | sed 's/^"//; s/"$//' \
          | sort -u | paste -sd'|' -)
  echo "  kernels: ${names:-nenhum}"
  echo "$s,\"${names:-nenhum}\"" >> "$OUT"
done
echo
echo "escrito: $OUT"
