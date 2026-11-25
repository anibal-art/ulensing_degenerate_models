source ~/frr_refactor/env.sh
conda activate pyLIMA_test
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_$USER
export ULENSING_DEGENERATE_MODELS_ROOT=/export/storage3/rubin/microlensing/romanrubin/ulensing_degenerate_models
export PARALLAX_LSST_BASE=$ULENSING_DEGENERATE_MODELS_ROOT/Parallax_LSST
export OUTPUT_ROOT=/export/storage3/rubin/microlensing/romanrubin/hidden_parallax
export RUBIN_SIM_DATA_DIR=/share/storage3/rubin/microlensing/romanrubin/rubin_sim_data
export ROMAN_RUBIN_DIR=$REPO
export B=$HOME/frr_refactor/blind_policy
export PC=$OUTPUT_ROOT/production_configs
