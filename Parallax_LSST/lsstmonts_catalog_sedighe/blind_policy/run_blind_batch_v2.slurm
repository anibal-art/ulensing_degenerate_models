#!/bin/bash
#SBATCH --partition=cosmoobs
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Uso: sbatch -D DIR --job-name=blind_h1 --array=0-5 run_blind_batch.slurm h1_list.txt CONFIG 5 OUTDIR [opciones extra]
set +e; set +u; set +o pipefail
LIST=$1; CFGF=$2; PER=$3; OUTD=$4
shift 4
source ~/frr_refactor/env.sh
if [ -f "${HOME}/.bashrc" ]; then source "${HOME}/.bashrc"; fi
CONDA_BASE="$(conda info --base)"; source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate pyLIMA_test
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export ULENSING_DEGENERATE_MODELS_ROOT=/export/storage3/rubin/microlensing/romanrubin/ulensing_degenerate_models
export PARALLAX_LSST_BASE=$ULENSING_DEGENERATE_MODELS_ROOT/Parallax_LSST
export OUTPUT_ROOT=/export/storage3/rubin/microlensing/romanrubin/hidden_parallax
export RUBIN_SIM_DATA_DIR=/share/storage3/rubin/microlensing/romanrubin/rubin_sim_data
export ROMAN_RUBIN_DIR=$REPO
cd $WORK/blind_policy
A=$(( SLURM_ARRAY_TASK_ID * PER + 1 )); B=$(( A + PER - 1 ))
FILES=$(sed -n "${A},${B}p" $LIST)
echo "task ${SLURM_ARRAY_TASK_ID}: lineas ${A}-${B} de ${LIST}"; echo "$FILES"
[ -z "$FILES" ] && exit 0
echo "opciones extra: $@"
python blind_fit_policy_one_event.py --config $CFGF --h5 $FILES --out-dir $OUTD --no-plots \
  --summary-csv $OUTD/summary_$(basename $LIST .txt)_${SLURM_ARRAY_TASK_ID}.csv "$@"
echo "fin rc=$?"
