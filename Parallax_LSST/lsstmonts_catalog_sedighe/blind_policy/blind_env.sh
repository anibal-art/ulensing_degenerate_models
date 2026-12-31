# Environment of the blind-policy runs on che (MONTsave_2).
# Sourced by run_blind_full.slurm and usable interactively: source blind_policy/blind_env.sh
# It sets every path explicitly and does not source ~/.bashrc, whose ~/port_env.sh
# overrides ROMAN_RUBIN_DIR and OUTPUT_ROOT (see CODE_INDEX.md, "Environment on che").
S=/share/storage3/rubin/microlensing/romanrubin
export ULENSING_DEGENERATE_MODELS_ROOT=$S/ulensing_degenerate_models
export PARALLAX_LSST_BASE=$ULENSING_DEGENERATE_MODELS_ROOT/Parallax_LSST
export ROMAN_RUBIN_DIR=$S/roman_rubin_lsst          # roman_rubin branch lsst-t0-parallax
export RUBIN_SIM_DATA_DIR=$S/rubin_sim_data
export OUTPUT_ROOT=$S/hidden_parallax
export B=$PARALLAX_LSST_BASE/lsstmonts_catalog_sedighe/blind_policy
export PY=/home/anibalvarela/.conda/envs/pyLIMA_test/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_$USER
