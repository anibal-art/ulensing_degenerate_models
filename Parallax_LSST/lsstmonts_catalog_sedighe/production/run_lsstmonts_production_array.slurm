#!/bin/bash
#SBATCH --partition=cosmoobs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# #SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@90
#SBATCH --mail-type=FAIL,END
#SBATCH --job-name=lsstmonts_prod
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -euo pipefail

# ============================================================
# SLURM job-array chunk runner
# One array task = one non-overlapping catalog row interval [START, STOP)
# ============================================================

echo "============================================================"
echo "SLURM job info"
echo "============================================================"
echo "HOST       : $(hostname)"
echo "CWD        : $(pwd)"
echo "JOB_ID     : ${SLURM_JOB_ID:-NA}"
echo "ARRAY_JOB  : ${SLURM_ARRAY_JOB_ID:-NA}"
echo "ARRAY_TASK : ${SLURM_ARRAY_TASK_ID:-NA}"
echo "CFG_PATH   : ${CFG_PATH:-UNSET}"
echo "RUNNER_PATH: ${RUNNER_PATH:-UNSET}"
echo "RUN_TAG    : ${RUN_TAG:-UNSET}"
echo "============================================================"

if [[ -z "${CFG_PATH:-}" ]]; then
  echo "ERROR: CFG_PATH is not defined." >&2
  exit 1
fi

if [[ -z "${RUNNER_PATH:-}" ]]; then
  echo "ERROR: RUNNER_PATH is not defined." >&2
  exit 1
fi

if [[ -z "${RUN_TAG:-}" ]]; then
  echo "ERROR: RUN_TAG is not defined." >&2
  exit 1
fi

if [[ ! -f "${CFG_PATH}" ]]; then
  echo "ERROR: config file does not exist: ${CFG_PATH}" >&2
  exit 1
fi

if [[ ! -f "${RUNNER_PATH}" ]]; then
  echo "ERROR: runner file does not exist: ${RUNNER_PATH}" >&2
  exit 1
fi

if [[ -z "${EXPECTED_REPO_COMMIT:-}" ]]; then
  echo "ERROR: EXPECTED_REPO_COMMIT is not defined." >&2
  exit 1
fi

JOB_PROJECT_DIR="$(cd "$(dirname "${RUNNER_PATH}")/.." && pwd)"

# Compute nodes do not necessarily provide the git executable.
# Resolve the current repository HEAD directly from .git metadata.
# The submit script already verifies that the tracked checkout is clean
# before the campaign is submitted.
ACTUAL_REPO_COMMIT="$(
  python - "${JOB_PROJECT_DIR}" <<'PY_HEAD'
import sys
from pathlib import Path

start = Path(sys.argv[1]).resolve()

git_marker = None
repo_root = None

for candidate in (start, *start.parents):
    marker = candidate / ".git"
    if marker.exists():
        git_marker = marker
        repo_root = candidate
        break

if git_marker is None:
    raise SystemExit(
        f"ERROR: could not find .git metadata above {start}"
    )

if git_marker.is_dir():
    git_dir = git_marker
else:
    text = git_marker.read_text().strip()

    prefix = "gitdir:"
    if not text.startswith(prefix):
        raise SystemExit(
            f"ERROR: unsupported .git file contents: {git_marker}"
        )

    git_dir_raw = text[len(prefix):].strip()
    git_dir = Path(git_dir_raw)

    if not git_dir.is_absolute():
        git_dir = (repo_root / git_dir).resolve()

head_text = (git_dir / "HEAD").read_text().strip()

if head_text.startswith("ref:"):
    ref_name = head_text[4:].strip()
    ref_path = git_dir / ref_name

    if ref_path.is_file():
        commit = ref_path.read_text().strip()
    else:
        packed_refs = git_dir / "packed-refs"

        if not packed_refs.is_file():
            raise SystemExit(
                f"ERROR: ref {ref_name} was not found"
            )

        commit = None

        for line in packed_refs.read_text().splitlines():
            line = line.strip()

            if (
                not line
                or line.startswith("#")
                or line.startswith("^")
            ):
                continue

            sha, name = line.split(" ", 1)

            if name == ref_name:
                commit = sha
                break

        if commit is None:
            raise SystemExit(
                f"ERROR: ref {ref_name} was not found in packed-refs"
            )
else:
    commit = head_text

if (
    len(commit) not in (40, 64)
    or any(
        char not in "0123456789abcdefABCDEF"
        for char in commit
    )
):
    raise SystemExit(
        f"ERROR: invalid commit id resolved from .git: {commit!r}"
    )

print(commit)
PY_HEAD
)"

echo "EXPECTED REPO COMMIT: ${EXPECTED_REPO_COMMIT}"
echo "ACTUAL REPO COMMIT  : ${ACTUAL_REPO_COMMIT}"

if [[ "${ACTUAL_REPO_COMMIT}" != "${EXPECTED_REPO_COMMIT}" ]]; then
  echo "ERROR: repository commit changed after campaign submission." >&2
  exit 1
fi

# ------------------------------------------------------------
# Verify frozen config checksum
# ------------------------------------------------------------

if [[ -f "${CFG_PATH}.SHA256" ]]; then
  EXPECTED="$(awk '{print $1}' "${CFG_PATH}.SHA256")"
  ACTUAL="$(sha256sum "${CFG_PATH}" | awk '{print $1}')"

  echo "EXPECTED SHA256: ${EXPECTED}"
  echo "ACTUAL SHA256  : ${ACTUAL}"

  if [[ "${EXPECTED}" != "${ACTUAL}" ]]; then
    echo "ERROR: checksum mismatch for ${CFG_PATH}" >&2
    exit 1
  fi
else
  echo "WARNING: checksum file not found: ${CFG_PATH}.SHA256"
fi

# ------------------------------------------------------------
# Conda environment
# ------------------------------------------------------------
# The cluster bashrc can reference unset variables. Since this
# script uses `set -u`, temporarily disable nounset while
# initializing conda.

set +u

# ~/.bashrc may export paths of other work (e.g. ~/port_env.sh sets
# ROMAN_RUBIN_DIR and OUTPUT_ROOT). Keep the ones this job was submitted with.
_SUBMITTED_PATH_VARS=(MICROLENSING_ROOT ULENSING_DEGENERATE_MODELS_ROOT PARALLAX_LSST_BASE
                      ROMAN_RUBIN_DIR RUBIN_SIM_DATA_DIR OUTPUT_ROOT)
declare -A _SUBMITTED_PATH_VALUES=()
for _v in "${_SUBMITTED_PATH_VARS[@]}"; do
  _SUBMITTED_PATH_VALUES[$_v]="${!_v-}"
done

if [[ -f "${HOME}/.bashrc" ]]; then
  source "${HOME}/.bashrc"
fi

# Robust conda activation for batch shells.
if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
else
  # Fallbacks in case conda is not in PATH before shell init.
  for CONDA_SH in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "/opt/anaconda3/etc/profile.d/conda.sh" \
    "/opt/miniconda3/etc/profile.d/conda.sh"
  do
    if [[ -f "${CONDA_SH}" ]]; then
      # shellcheck disable=SC1090
      source "${CONDA_SH}"
      break
    fi
  done
fi

conda activate pyLIMA_test

for _v in "${_SUBMITTED_PATH_VARS[@]}"; do
  if [[ -n "${_SUBMITTED_PATH_VALUES[$_v]}" ]]; then
    if [[ "${!_v-}" != "${_SUBMITTED_PATH_VALUES[$_v]}" ]]; then
      echo "[env] ${_v}: keeping the submitted value (shell init had set ${!_v-})"
    fi
    export "${_v}=${_SUBMITTED_PATH_VALUES[$_v]}"
  fi
done

set -u

echo "[env] ROMAN_RUBIN_DIR=${ROMAN_RUBIN_DIR} (git $(git -C "${ROMAN_RUBIN_DIR}" rev-parse --short HEAD))"
echo "[env] OUTPUT_ROOT=${OUTPUT_ROOT}"

# ------------------------------------------------------------
# Numerical-library thread control
# ------------------------------------------------------------

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1

# ------------------------------------------------------------
# CPU binding and local scratch
# ------------------------------------------------------------

export SLURM_CPU_BIND=cores
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export MPLCONFIGDIR="${TMPDIR}/mplconfig_${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${MPLCONFIGDIR}"
mkdir -p slurm_logs

# ------------------------------------------------------------
# Chunk parameters
# ------------------------------------------------------------

ROW_START_GLOBAL="${ROW_START_GLOBAL:?ROW_START_GLOBAL is required}"
ROW_STOP_GLOBAL="${ROW_STOP_GLOBAL:?ROW_STOP_GLOBAL is required}"
CHUNK_SIZE="${CHUNK_SIZE:?CHUNK_SIZE is required}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

START=$(( ROW_START_GLOBAL + TASK_ID * CHUNK_SIZE ))
STOP=$(( START + CHUNK_SIZE ))

if (( STOP > ROW_STOP_GLOBAL )); then
  STOP=${ROW_STOP_GLOBAL}
fi

if (( START >= STOP )); then
  echo "Nothing to do for TASK_ID=${TASK_ID}: START=${START}, STOP=${STOP}"
  exit 0
fi

CHUNK_NAME="rows_${START}_${STOP}"

# ------------------------------------------------------------
# Read output root and run-name from config
# ------------------------------------------------------------

mapfile -t CFG_INFO < <(python - "${CFG_PATH}" <<'PY'
import json
import os
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
cfg = json.loads(cfg_path.read_text())

paths = cfg.get("paths", {})

output_root_raw = paths.get(
    "output_root"
)

output_root = (
    os.path.expandvars(
        output_root_raw
    )
    if output_root_raw
    else None
)

run_name = cfg.get("run_name")

if not output_root:
    raise SystemExit("Missing paths.output_root in config")
if not run_name:
    raise SystemExit("Missing run_name in config")

print(output_root)
print(run_name)
PY
)

OUTPUT_ROOT="${CFG_INFO[0]}"
RUN_NAME_BASE="${CFG_INFO[1]}"

RUN_BASE="${OUTPUT_ROOT}/runs/${RUN_NAME_BASE}/${RUN_TAG}"
RUN_DIR="${RUN_BASE}/${CHUNK_NAME}"

LOCK_BASE="${OUTPUT_ROOT}/slurm_locks/${RUN_TAG}"
DONE_BASE="${OUTPUT_ROOT}/slurm_done/${RUN_TAG}"

LOCK_DIR="${LOCK_BASE}/${CHUNK_NAME}.lock"
DONE_FILE="${DONE_BASE}/${CHUNK_NAME}.DONE"

mkdir -p "${LOCK_BASE}" "${DONE_BASE}"

# ------------------------------------------------------------
# Collision protection
# ------------------------------------------------------------

if [[ -f "${DONE_FILE}" ]]; then
  if     grep -Fxq "status=done" "${DONE_FILE}" &&     grep -Fxq "run_tag=${RUN_TAG}" "${DONE_FILE}" &&     grep -Fxq "start=${START}" "${DONE_FILE}" &&     grep -Fxq "stop=${STOP}" "${DONE_FILE}"
  then
    echo "Validated DONE marker. Skipping completed chunk:"
    echo "  ${DONE_FILE}"
    exit 0
  fi

  echo "ERROR: DONE marker exists but is incomplete or inconsistent:" >&2
  echo "  ${DONE_FILE}" >&2
  exit 1
fi

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "ERROR: lock already exists: ${LOCK_DIR}" >&2
  echo "Another job may be running this same chunk. If stale, inspect and remove manually." >&2
  exit 1
fi

cleanup_lock() {
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}
trap cleanup_lock EXIT

if [[ -d "${RUN_DIR}" ]]; then
  echo "Partial/existing chunk directory found."
  echo "The two-fit runner will validate and resume it:"
  echo "  ${RUN_DIR}"
else
  echo "Creating new chunk directory:"
  echo "  ${RUN_DIR}"
fi

mkdir -p "${RUN_DIR}"

# ------------------------------------------------------------
# Audit
# ------------------------------------------------------------

echo "============================================================"
echo "Resource audit"
echo "============================================================"
lscpu | egrep 'Model name|Socket|Core|Thread|CPU\(s\)|MHz' || true
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-NA}"
echo "SLURM_CPU_BIND=${SLURM_CPU_BIND:-NA}"
echo "TMPDIR=${TMPDIR}"
echo "MPLCONFIGDIR=${MPLCONFIGDIR}"
echo "ROW_START_GLOBAL=${ROW_START_GLOBAL}"
echo "ROW_STOP_GLOBAL=${ROW_STOP_GLOBAL}"
echo "CHUNK_SIZE=${CHUNK_SIZE}"
echo "TASK_ID=${TASK_ID}"
echo "START=${START}"
echo "STOP=${STOP}"
echo "CHUNK_NAME=${CHUNK_NAME}"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "RUN_NAME_BASE=${RUN_NAME_BASE}"
echo "RUN_DIR=${RUN_DIR}"
echo "DONE_FILE=${DONE_FILE}"
echo "============================================================"

# ------------------------------------------------------------
# Run frozen resumable two-fit chunk
# ------------------------------------------------------------

srun --cpu-bind=cores -u python -u "${RUNNER_PATH}" \
  --config "${CFG_PATH}" \
  --row-start "${START}" \
  --row-stop "${STOP}" \
  --out-dir "${RUN_DIR}"

# ------------------------------------------------------------
# Mark done only after the runner exits successfully
# ------------------------------------------------------------

DONE_TMP="${DONE_FILE}.tmp.${SLURM_JOB_ID:-manual}.${SLURM_ARRAY_TASK_ID:-0}"

{
  echo "status=done"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=${SLURM_JOB_ID:-NA}"
  echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-NA}"
  echo "slurm_array_task_id=${SLURM_ARRAY_TASK_ID:-NA}"
  echo "run_tag=${RUN_TAG}"
  echo "start=${START}"
  echo "stop=${STOP}"
  echo "run_dir=${RUN_DIR}"
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${DONE_TMP}"

mv "${DONE_TMP}" "${DONE_FILE}"

echo "DONE: ${DONE_FILE}"
