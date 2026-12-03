#!/usr/bin/env bash
# Captura o ambiente de medição em results/env.txt (seção 2 da spec).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/env.txt
{
  echo "===== data ====="; date -Is
  echo; echo "===== nvidia-smi ====="; nvidia-smi
  echo; echo "===== nvidia-smi -q -d CLOCK,POWER,PERFORMANCE ====="
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE
  echo; echo "===== nvcc --version ====="; nvcc --version 2>&1
  echo; echo "===== /etc/os-release ====="; cat /etc/os-release
  echo; echo "===== uname -r ====="; uname -r
  echo; echo "===== gcc --version ====="; gcc --version
  echo; echo "===== modo de energia (power-profiles-daemon) ====="
  powerprofilesctl get 2>&1 || echo "powerprofilesctl indisponivel"
  echo; echo "===== energia AC ====="
  for s in /sys/class/power_supply/A*/online; do echo "$s = $(cat "$s" 2>/dev/null)"; done
  echo; echo "===== ncu / nsys ====="
  (ncu --version 2>&1 | head -3) || echo "ncu indisponivel"
  (nsys --version 2>&1 | head -3) || echo "nsys indisponivel"
  echo; echo "===== device_info ====="
  ./bin/device_info 2>&1 || echo "bin/device_info nao compilado"
} > "$OUT" 2>&1
echo "escrito: $OUT"
