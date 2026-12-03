#!/usr/bin/env bash
# Telemetria durante um benchmark (seção 2 da spec).
#   scripts/telemetry.sh start <nome>   -> inicia e guarda o PID
#   scripts/telemetry.sh stop  <nome>   -> encerra
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
ACTION=${1:?start|stop}; NAME=${2:?nome do bench}
PIDF="results/.telemetry_${NAME}.pid"
case "$ACTION" in
  start)
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate \
               --format=csv -lms 200 > "results/telemetry_${NAME}.csv" 2>&1 &
    echo $! > "$PIDF"
    echo "telemetria iniciada (pid $(cat "$PIDF")) -> results/telemetry_${NAME}.csv"
    ;;
  stop)
    if [[ -f "$PIDF" ]]; then
      kill "$(cat "$PIDF")" 2>/dev/null || true
      wait "$(cat "$PIDF")" 2>/dev/null || true
      rm -f "$PIDF"
      echo "telemetria encerrada: results/telemetry_${NAME}.csv ($(wc -l < "results/telemetry_${NAME}.csv") linhas)"
    else
      echo "sem PID para ${NAME}"
    fi
    ;;
  *) echo "uso: $0 start|stop <nome>"; exit 1;;
esac
