# Code index: ulensing_degenerate_models

Where each part of the hidden-parallax study lives, what it does, and what it
depends on. It describes the repository as it is now (branch `main`).
Keep it up to date in the same commit as any change
that adds, moves or retires one of the pieces listed here.

## Branches

All work is done on `main`; it is the only branch. The branches below were
merged into `main` and deleted on 2026-12-30. To recreate one:
`git branch <name> <commit>`.

| Branch | Last commit | Content |
|---|---|---|
| `cleanup/hidden-parallax-lrt` | `f3d5c2f` | LRT clean-up, September 2026 |
| `feat/lrt-timeout-laggards` | `5ba57ab` | 600 s fit timeout and laggard records |
| `feat/chunk-artifact-archives` | `5ea9c3b` | one TAR archive per production chunk |
| `port-roman-rubin-main` | `35d6f77` | the pipeline on roman_rubin `main` |
| `sedighe-orbit-validation` | `91bf33f` | Sedighe catalogue validation, MONTsave_2, this documentation |

## Scope: this repository versus roman_rubin

- **This repository** holds the study: catalogue handling, event construction,
  the LRT fit policies, production runners, configurations, samples, decision
  tests and analysis.
- **roman_rubin** (`anibal-art/roman_rubin`) holds the simulation and fitting
  code built on pyLIMA. This repository only calls it; it never copies or
  reimplements it. Functions used:
  - `simulation.simulate_event.sim_event`: simulate one event
    (called from `lrt_engine/materialize.py`)
  - `read_save.save_sim`: write `Event_<row>.h5` (`materialize.py`)
  - `photometry.constants.SIMULATION_BAND_ZERO_POINTS` (`materialize.py`)
  - `set_telescopes_pyLIMA.tel_roman_rubin`, `configure_rubin_paths`
    (`lrt_engine/sedighe_catalog.py`)
  - `fit_lc.fit_rubin_roman`: every H0 and H1 fit
    (`lrt_engine/run_one_fit_full.py`)
- **roman_rubin branch required:** `lsst-t0-parallax` (commit `a962012`) =
  `main` (`b72b9ea`) plus one change: `sim_event` takes the parallax reference
  time `t0_parallax` from the row (default `t0`). The MONTsave_2 runs need it.
  The options from `port-degenerate-models` (`fit_coordinates="log_te_rho"`,
  `flux_method="bounded_profile"`, `noise_seed`, `active_bands`) are already in
  `main`.
- The runners abort if the imported `fit_lc` is not under `ROMAN_RUBIN_DIR`.

## Catalogue

- Sedighe Sajadian's Monte Carlo catalogues are not tracked. They are read from
  `${PARALLAX_LSST_BASE}/data_sedighe/`:
  - `MONTsave_2.dat` (100,000 events): the catalogue for all new production.
  - `LSSTMONTS.dat` with `columns`: the earlier catalogue (LRT_FAST and
    LRT_TWO_FIT_V2 configs).
- Column names of MONTsave_2: `Parallax_LSST/lsstmonts_catalog_sedighe/production/data/columns_104`.
- Row 54177 of MONTsave_2 is invalid in the pipeline (`blend_u = 0`).

## Study directory: `Parallax_LSST/lsstmonts_catalog_sedighe/`

Paths below are relative to this directory.

### `lrt_engine/`: event construction and fits

- `sedighe_catalog.py`: catalogue row -> prepared row (xi -> piEN/piEE, band
  availability, fluxes); telescope setup through roman_rubin.
- `sedighe_orbit.py`: Earth orbit options (`astropy`, Sedighe's circular
  `sedighe`) and `transform_catalog_parameters`, which converts her
  heliocentric trajectory (anchored at the survey start) into pyLIMA's
  geocentric t0, u0, tE, piEN, piEE and `t0_parallax`. The closest approach is
  searched over the whole survey.
- `materialize.py`: catalogue row -> roman_rubin row -> `sim_event` ->
  `Event_<row>.h5`. Config keys: `sedighe.trajectory` =
  `geocentric_at_t0` (default) | `catalog_heliocentric`;
  `input.t0_origin` = `first_maf_timestamp` | `first_opsim_night`;
  `selection.catalog_rows_file` (sample manifest). Returns the pre-fit
  detectability metrics with the result.
- `detectability.py`: the pre-fit detectability gate. Its Delta chi2 is
  computed from the noiseless model magnitudes with the real errors (Asimov),
  not from the simulated noisy points.
- `lrt_fit_policy.py`: `lrt_two_fit_policy_v2`, the policy of the LSSTMONTS
  production. It is **not blind**: H1 starts from the truth, H0 from the shared
  truth (log tE, log rho); one TRF fit per hypothesis. Superseded by the blind
  policy below; the blind script still runs it on each event for comparison.
- `run_one_fit_full.py`: bounds and the call to `fit_lc.fit_rubin_roman`.
- `fit_core.py`, `numerical_safeguards.py`, `policy_diagnostics.py`,
  `load_new_event.py`: support for the fits.

### `blind_policy/`: the blind fit policy

- `blind_fit_policy_one_event.py` (frozen v6, md5
  `815535b79cfc1387a98c64c05df9b8b3`): the LRT policy that uses no true value:
  t0 candidates from the data, H0 grid, local H0/H1 fits, piE profile if T <= 20,
  H0 refit from every H1. Run with `--rho-max 0.1 --s3-skip-above 20`. Reads
  materialized H5 files; all fits go through `run_one_fit_full`. Its history
  v1 to v6 is in git (October 2026). Described in the slides
  `blind_policy_slides_2.pdf` (pilot of 500 + 500 LSSTMONTS events).
- `run_blind_full.slurm`: SLURM array over a list of H5 files; resumable.
- `blind_env.sh`: paths of the blind runs on che (sets everything explicitly;
  does not source `~/.bashrc`).
- `audit_blind_policy.py`, `plot_policy_pilot.py`, `figs_policy_pilot/`:
  audit and figures of the October pilot. `pick_events.py`,
  `run_blind_batch*.slurm`, `s3_ablation.py`, `step13.py`,
  `check_step13.py`, `jax_check.py`, `h0_list.txt`, `h1_list.txt`:
  development scripts and pilot event lists.

### `production/`: runners and SLURM

- `run_lrt_two_fit_chunk.py`: LRT on H1-generated events, one chunk of rows;
  also writes `detectability_metrics.jsonl` per chunk.
- `run_h0_calibration_chunk.py`: H0 calibration (H0-generated events).
- `run_lsstmonts_production_array.slurm`, `run_h0_calibration_array.slurm`
  and `submit_*_array.sh`: SLURM arrays on che.
- `merge_lsstmonts_production.py`, `finalize_h0_calibration.py`: merge chunk
  outputs; freeze the H0 calibration sample.
- `materialize_rows_chunk.py`: materialize the H5 files of one chunk of a
  config's sample (`--generating-model H0|H1`), without fitting; input of the
  blind policy. Calls `materialize.materialize_event`; resumable.
- `archive_chunk_artifacts.py`: pack each finished chunk into one TAR with a
  SHA256 checksum. `lrt_json_io.py`: atomic JSON writes.

### `production/data/`: samples

- `montsave2_detectable_astropy.csv` (`catalog_row, catalog_event_id`;
  42,076 rows, commit `65a9eaa`): **the H1 sample of the LRT**. MONTsave_2
  rows passing Sedighe's code criteria (dchiL >= 400, 3 consecutive 3-sigma
  points, FWHM <= timeobs, ndd >= 10) with parallax and the real orbit,
  baseline_v5.3.0 (`detection_check_ms2`). Commit `85f6107` held an earlier
  noiseless-screening sample, not used.
- `montsave2_h0_detectable_noparallax.csv` (50,694 rows, commit `20429e2`):
  **the H0 null sample**: rows passing the same criteria simulated without
  parallax (`detection_check_noparallax`).
- `columns_104`: MONTsave_2 column names.
- `h0_generated_sample_frozen.csv`, `profiling_sample_frozen_100.csv`,
  `dev_excluded_rows.json`: LSSTMONTS-era samples.

### `configs/`

- `production/LRT_FAST.json`, `LRT_TWO_FIT_V2.json`: LSSTMONTS.dat,
  OpSim baseline_v5.3.5, t0 from the first MAF timestamp, pre-fit gate on.
- `production/LRT_TWO_FIT_V2_MONTSAVE2.json`: MONTsave_2, baseline_v5.3.0,
  `trajectory = catalog_heliocentric`, `t0_origin = first_opsim_night`,
  bands `all`, sample from `catalog_rows_file` (the H1 sample), pre-fit gate off.
- `production/LRT_TWO_FIT_V2_MONTSAVE2_H0NULL.json`: identical except
  `run_name` and the sample (the H0 null sample); simulate with
  `generating_model` H0.
- `production/LRT_TWO_FIT_V2_MONTSAVE2_SCREEN.json`: all MONTsave_2 rows,
  pre-fit gate in `audit_only`, used for the noiseless screening (not used).
- `validation/`, `repro/`: frozen benchmark, history and reproducibility
  configs (see `configs/README.md`).

### `decision_tests/`: checks against Sedighe's code

- `sedighe_detection_check.py`: her detection criteria (RubinMicroLF.cpp)
  with her orbit and the real orbit; `--criteria code | manuscript`.
- `make_detectable_manifest.py`: builds the sample manifest;
  `--criteria code | manuscript | screen`.
- `detection_check_summary.py`: counts and per-orbit estimates.
- `test_sedighe_orbit.py`, `test_materialize_montsave2.py`: tests of the
  orbit conversion and of event construction against her `lightcurve()`.
- The other `compare_*`, `reproduce_*`, `digitize_*` scripts reproduce her
  example light curves.

### Other

- `analysis/`: plots and parquet exports of H0/H1 results.
- `README.md` (this directory): the LSSTMONTS pipeline as of September 2026,
  including fit bounds and initialization options; reproduced in
  `DOCUMENTATION.md`.
- `legacy/`: historical code, not maintained. Its documents are in
  `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/`.

## Documentation

- `DOCUMENTATION.md`: all the written documentation of the repository, by
  topic and date (pipeline, catalogue conventions, LRT workflow, fit domain,
  fit-policy development, H0 calibration, production, analysis).
- `docs/history/`: the original documents, under their original paths.
- Not in `DOCUMENTATION.md`: `analysis/lrt/report/lrt_analysis_report.tex`
  (LRT report; section "Frozen production fitting policy" for the policy of
  the LSSTMONTS production).

## Repository root

- `analysis/lrt/`: LRT analysis and paper-figure suite (`DOCUMENTATION.md`,
  section 8).
- `code/`, `tools/`, other `Parallax_LSST/*.py`: not indexed yet.

## Environment on che

Variables read by the runners: `ROMAN_RUBIN_DIR`,
`ULENSING_DEGENERATE_MODELS_ROOT`, `PARALLAX_LSST_BASE`, `RUBIN_SIM_DATA_DIR`,
`OUTPUT_ROOT`.

- roman_rubin checkout for MONTsave_2 runs: the worktree
  `/share/storage3/rubin/microlensing/romanrubin/roman_rubin_lsst` on branch
  `lsst-t0-parallax`.
- **Trap:** `~/.bashrc` sources `~/port_env.sh`, which sets
  `ROMAN_RUBIN_DIR` and `OUTPUT_ROOT` to the port-reference paths and overrides
  what `sbatch` exports. The two `.slurm` scripts save the submitted values
  before `source ~/.bashrc` and restore them after `conda activate`.
- OpSim databases under `${RUBIN_SIM_DATA_DIR}`:
  `sim_baseline/baseline_v5.3.0_10yrs.db` (MONTsave_2) and
  `sim_baseline/sim_baseline_2026_07_23/sim_baseline/baseline_v5.3.5_10yrs.db`
  (LSSTMONTS).
- Conda environment: `pyLIMA_test`.
