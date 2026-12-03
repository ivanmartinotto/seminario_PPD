#!/usr/bin/env bash
# Executa a bateria B0..B4 tres vezes (processos separados), com telemetria,
# conforme a secao 4 da spec. Uso: scripts/run_all.sh [n_runs]
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-3}
mkdir -p results plots

# Janela de medição (ver "Limitações" no RESULTS.md): com os valores padrão
# (5 warm-ups, 20 repetições, 1 s) as medianas das variantes de cuBLAS variavam
# até 60% entre rodadas, porque o clock de SM desta GPU de notebook oscila
# entre ~945 e 2475 MHz e a janela curta não cobria vários ciclos. Com a janela
# abaixo a dispersão mediana caiu de 9,1% para 2,95%.
export BENCH_WARMUP=${BENCH_WARMUP:-20}
export BENCH_MIN_REPS=${BENCH_MIN_REPS:-80}
export BENCH_MIN_MS=${BENCH_MIN_MS:-4000}
export BENCH_MAX_REPS=${BENCH_MAX_REPS:-5000}
echo "janela de medicao: warmup=$BENCH_WARMUP min_reps=$BENCH_MIN_REPS min_ms=$BENCH_MIN_MS"

if [[ ! -x bin/b1_gemm_ladder ]]; then
  echo "ERRO: compile primeiro (make)." >&2; exit 1
fi

# Limpa CSVs anteriores (sao abertos em modo append).
rm -f results/b0_bandwidth.csv results/b1_gemm.csv results/b2_accum.csv \
      results/b3_shapes.csv results/b4_numerics.csv

bash scripts/env_capture.sh

declare -A OUT=(
  [b0_bandwidth]=results/b0_bandwidth.csv
  [b1_gemm_ladder]=results/b1_gemm.csv
  [b2_accum]=results/b2_accum.csv
  [b4_numerics]=results/b4_numerics.csv
)

for r in $(seq 1 "$RUNS"); do
  echo
  echo "################ RODADA $r / $RUNS ################"
  for b in b0_bandwidth b1_gemm_ladder b2_accum b4_numerics; do
    name="${b}_run${r}"
    bash scripts/telemetry.sh start "$name"
    sleep 1
    echo "--- $b (run $r) ---"
    ./bin/"$b" "$r" "${OUT[$b]}"
    rc=$?
    bash scripts/telemetry.sh stop "$name"
    if [[ $rc -ne 0 ]]; then echo "ERRO: $b retornou $rc" >&2; exit $rc; fi
  done
done

# B3 e mais caro (referencia FP64 em 9 formas); roda as 3 rodadas tambem.
for r in $(seq 1 "$RUNS"); do
  name="b3_shapes_run${r}"
  bash scripts/telemetry.sh start "$name"
  sleep 1
  echo "--- b3_shapes (run $r) ---"
  ./bin/b3_shapes "$r" results/b3_shapes.csv
  rc=$?
  bash scripts/telemetry.sh stop "$name"
  [[ $rc -ne 0 ]] && { echo "ERRO: b3 retornou $rc" >&2; exit $rc; }
done

echo
echo "== consistencia entre rodadas (criterio: < 5% de variacao) =="
python3 scripts/check_consistency.py

echo
echo "Pronto. Agora: scripts/b5_ncu.sh  e  python3 python/plot_all.py"
