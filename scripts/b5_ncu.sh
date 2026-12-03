#!/usr/bin/env bash
# B5 — prova com Nsight Compute de que os kernels usam (ou nao) Tensor Cores.
# Perfila N=4096 e extrai, por kernel: % do pipe tensor ativo, % throughput SM,
# % throughput DRAM e numero de instrucoes HMMA/IMMA.
# Contadores podem exigir permissao de administrador (ERR_NVGPUCTRPERM).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/ncu

# O ncu cria um lock de interprocesso no diretorio temporario. Um lock de uma
# execucao anterior (ou criado por outro usuario) faz a profilagem falhar com
# InterprocessLockFailed; usamos um TMPDIR proprio e limpamos antes.
export TMPDIR="$PWD/results/ncu/tmp"
mkdir -p "$TMPDIR"
rm -f "$TMPDIR/nsight-compute-lock" /tmp/nsight-compute-lock 2>/dev/null || true

if ! command -v ncu >/dev/null; then
  echo "ERRO: ncu (Nsight Compute) nao encontrado no PATH." >&2
  exit 1
fi

echo "== versao do ncu =="
ncu --version | head -3

echo
echo "== metricas de tensor core disponiveis nesta versao =="
ncu --query-metrics 2>/dev/null | grep -i -E "tensor|hmma|imma" \
  | tee results/ncu/metrics_disponiveis.txt | head -40
echo "(lista completa em results/ncu/metrics_disponiveis.txt)"

# Escolhe os nomes de metrica que existirem nesta versao do ncu.
# ATENCAO: --query-metrics lista o nome BASE (sem o sufixo .sum/.avg.pct_...),
# entao o teste precisa comparar so a parte antes do primeiro ponto.
have() {
  local base="${1%%.*}"
  grep -qE "^${base}([[:space:]]|$)" results/ncu/metrics_disponiveis.txt
}

METRICS="gpu__time_duration.sum"
METRICS+=",sm__throughput.avg.pct_of_peak_sustained_elapsed"
METRICS+=",dram__throughput.avg.pct_of_peak_sustained_elapsed"

# % do pipe tensor ativo: prefere a metrica _v2 (a sem sufixo esta DEPRECATED).
for m in sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active \
         sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active ; do
  if have "$m"; then METRICS+=",$m"; echo "metrica (pipe tensor): $m"; break; fi
done
# instrucoes HMMA (FP16/BF16/TF32/FP8) e IMMA (INT8)
for m in sm__inst_executed_pipe_tensor_op_hmma_v2.sum \
         sm__inst_executed_pipe_tensor_op_hmma.sum ; do
  if have "$m"; then METRICS+=",$m"; echo "metrica (HMMA): $m"; break; fi
done
for m in sm__inst_executed_pipe_tensor_op_imma_v2.sum \
         sm__inst_executed_pipe_tensor_op_imma.sum ; do
  if have "$m"; then METRICS+=",$m"; echo "metrica (IMMA): $m"; break; fi
done

REP=results/ncu/b5_n4096
echo
echo "== perfilando N=4096 (K1,K2,K3,K3h,K4,C1..C6) =="
echo "   metricas: $METRICS"

set -x
ncu --target-processes all \
    --metrics "$METRICS" \
    --csv --page raw \
    --export "$REP" --force-overwrite \
    --kernel-name-base function \
    ./bin/b1_gemm_ladder 99 results/b1_gemm_ncu.csv 4096 \
    > results/ncu/b5_raw.csv 2> results/ncu/b5_stderr.txt
rc=$?
set +x

if [[ $rc -ne 0 ]]; then
  echo
  echo "ncu retornou $rc. Inicio do stderr:" >&2
  head -20 results/ncu/b5_stderr.txt >&2
  if grep -q "ERR_NVGPUCTRPERM" results/ncu/b5_stderr.txt; then
    cat >&2 <<'MSG'

----------------------------------------------------------------------
ERR_NVGPUCTRPERM: o acesso aos contadores de desempenho esta restrito a
administradores. Opcoes (ESCOLHA DO USUARIO, nao executadas por padrao):

  a) rodar so este comando com sudo:
       sudo -E env "PATH=$PATH" scripts/b5_ncu.sh

  b) liberar permanentemente (exige reboot):
       echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
         | sudo tee /etc/modprobe.d/nvidia-profiling.conf
       sudo update-initramfs -u && reboot
----------------------------------------------------------------------
MSG
  fi
  exit $rc
fi

echo
echo "== tabela consolidada =="
python3 scripts/b5_table.py results/ncu/b5_raw.csv results/b5_ncu.csv

# Se rodamos sob sudo, devolve a posse de TUDO ao usuario original (por ultimo,
# para cobrir tambem os arquivos que acabamos de gerar).
if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "$SUDO_USER":"$(id -gn "$SUDO_USER")" results
  echo "posse dos arquivos devolvida a $SUDO_USER"
fi
