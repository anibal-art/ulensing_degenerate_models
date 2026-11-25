#!/bin/bash
#SBATCH -p cosmoobs
#SBATCH -n 1
#SBATCH -t 3-00:00:00
# Corrida completa de la politica ciega: un tramo de la lista de H5 por tarea del array.
# Uso: sbatch --array=0-(NT-1)%M -J NOMBRE -o LOGS/%x_%A_%a.out run_blind_full.slurm LIST CFG OUTD CHUNK [opciones]
# Reanudable: un evento con Event_<row>_blind_policy.json ya escrito se saltea.
set +e; set +u; set +o pipefail
LIST="$1"; CFG="$2"; OUTD="$3"; CHUNK="$4"; shift 4
EXTRA=("$@")
source ~/frr_refactor/blind_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ID="${SLURM_ARRAY_TASK_ID:?sin SLURM_ARRAY_TASK_ID}"
START=$((ID * CHUNK + 1)); END=$(((ID + 1) * CHUNK))
mkdir -p "$OUTD/summary"
TODO=()
while read -r H5; do
  [ -z "$H5" ] && continue
  ROW=$(basename "$H5" .h5); ROW="${ROW#Event_}"
  [ -s "$OUTD/Event_${ROW}_blind_policy.json" ] || TODO+=("$H5")
done < <(sed -n "${START},${END}p" "$LIST")
echo "[task $ID] lineas $START-$END, pendientes ${#TODO[@]} | $(hostname) | $(date)"
[ "${#TODO[@]}" -eq 0 ] && exit 0
python "$B/blind_fit_policy_one_event.py" --config "$CFG" --h5 "${TODO[@]}" --out-dir "$OUTD" \
  --no-plots --summary-csv "$OUTD/summary/task_${ID}_${SLURM_JOB_ID}.csv" "${EXTRA[@]}"
echo "[task $ID] rc=$? | $(date)"
