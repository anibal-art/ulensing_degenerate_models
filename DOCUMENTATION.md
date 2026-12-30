# Hidden-parallax study: documentation

All the written documentation of this repository, gathered in one place and
ordered by topic; within each topic, by date. Each section reproduces one
original document in full, with its headings shifted down three levels. The
line under each section heading gives where the document lives now, where it
was written, and the date it was added to the repository.

- Moved documents live in `docs/history/`, under their original path, so the
  relative paths inside them (`results/...`, `../...`) refer to the folder
  where they were written, given in each section.
- `Parallax_LSST/lsstmonts_catalog_sedighe/README.md`,
  `Parallax_LSST/lsstmonts_catalog_sedighe/configs/README.md` and
  `README_PAPER_FIGURES.md` are still in place; their text is reproduced here.
- Not reproduced: the LaTeX LRT report
  `analysis/lrt/report/lrt_analysis_report.tex`. Its section "Frozen
  production fitting policy" describes the policy used by the LSSTMONTS
  production (`lrt_engine/lrt_fit_policy.py`, `lrt_two_fit_policy_v2`).
- Where each piece of code, config and sample is: `CODE_INDEX.md`.

Dated documents record a decision or result at that date. A later document can
supersede an earlier one; read them as history, not as the current state.

## Contents

1. [Pipeline on roman_rubin main](#1-pipeline-on-romanrubin-main)
2. [Catalogue conventions](#2-catalogue-conventions)
3. [LRT workflow, detectability gate, optimizer and production storage](#3-lrt-workflow-detectability-gate-optimizer-and-production-storage)
4. [Fit domain and bounds](#4-fit-domain-and-bounds)
5. [Fit policy development](#5-fit-policy-development)
6. [H0 calibration](#6-h0-calibration)
7. [Production profiling and handoff to che](#7-production-profiling-and-handoff-to-che)
8. [LRT analysis and paper figures](#8-lrt-analysis-and-paper-figures)

## 1. Pipeline on roman_rubin main

### Hidden-parallax LRT pipeline on roman_rubin main

*Source: `Parallax_LSST/lsstmonts_catalog_sedighe/README.md`, lines 1-35. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/`. Added 2026-10-27.*

#### Hidden-parallax LRT pipeline on roman_rubin main

The production pipeline (`production/run_lrt_two_fit_chunk.py` for H1,
`production/run_h0_calibration_chunk.py` for the H0 calibration) runs on
roman_rubin `main` with the options added in branch
`port-degenerate-models`: `fit_coordinates="log_te_rho"` (pyLIMA
fancy_parameters), `flux_method="bounded_profile"`, `sim_event(noise_seed=...)`
and per-event `active_bands`. No runtime patches of roman_rubin or pyLIMA
are installed.

`lrt_engine/` holds the project-specific code:

- `sedighe_catalog.py`: Sedighe LSSTMONTS row -> prepared row (xi -> piEN/piEE,
  t0 from the first visible MAF timestamp, visible bands from DetectionFlag).
- `detectability.py`: pre-fit Asimov detectability gate.
- `materialize.py`: prepared row -> materialized roman_rubin row
  (fsource/ftotal/blend_ratio for the visible bands, tE from the catalogue)
  -> `sim_event` -> `Event_<row>.h5`.
- `fit_core.py`, `lrt_fit_policy.py`, `run_one_fit_full.py`, ...: the frozen
  two-fit LRT policy on `fit_lc.fit_rubin_roman`.

`sedighe_catalog.py`, `detectability.py` and parts of `fit_core.py` were moved
verbatim from the historical code with `tools/extract_module.py`.

Validation of the port (commit deeeaae + roman_rubin 9653d94 as reference):
identical prepared rows and event selection, identical light-curve times and
truth parameters (tE: catalogue value instead of the ulens_params
reconstruction, |dtE/tE| <= 1e-4), statistically equivalent photometric
noise, and bit-identical H0/H1 fits on the reference light curves.

The historical runner, standalone materializer, bounds-audit core and all of
`validation/` are in `legacy/` (not maintained; kept for provenance).

Environment: `ROMAN_RUBIN_DIR`, `ULENSING_DEGENERATE_MODELS_ROOT`,
`PARALLAX_LSST_BASE`, `RUBIN_SIM_DATA_DIR`, `OUTPUT_ROOT`.

## 2. Catalogue conventions

### LSSTMONTS runner: assume catalog alpha is xi

*Source: `Parallax_LSST/lsstmonts_catalog_sedighe/README.md`, lines 37-103. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/`. Added 2026-08-04.*

#### LSSTMONTS runner: assume catalog alpha is xi

This version makes the provisional assumption explicit:

\[
\alpha_{\rm catalog} \equiv \xi.
\]

Here \(\xi\) is the angle of the relative source-lens trajectory used in
Equations 5-6 of Sajadian & Sahu (2023). It is not treated as the geometrical
\(\alpha\) from Appendix Equation A3.

The local tangent-plane convention is:

\[
\mathbf n_1 = +l,\qquad \mathbf n_2 = +b,
\]

so the catalog parallax amplitude is decomposed as

\[
\pi_{E,n_1}=\pi_E\cos\xi,
\qquad
\pi_{E,n_2}=\pi_E\sin\xi.
\]

The runner then rotates that vector into the ICRS North/East components
required by pyLIMA. The same \(\xi\) is passed to the simulated trajectory as
`theta_rad` and `traj_angle`.

The catalog column remains named `alpha` for input compatibility. Output files
record:

- `alpha_catalog`
- `alpha_interpretation = xi`
- `xi_catalog`
- `xi_rad`
- `xi_deg`
- `piEN`
- `piEE`

##### Preparation test

```bash
python run_lsstmonts_catalog_sedighe_alpha_as_xi.py \
    --config lsstmonts_catalog_sedighe_alpha_as_xi.yaml \
    --prepare-only
```

The preparation summary should contain:

```text
Catalog angle column:   alpha
Angle interpretation:   alpha == xi
Xi tangent-plane basis: galactic_n1n2
```

##### Run the 25-event test

```bash
python run_lsstmonts_catalog_sedighe_alpha_as_xi.py \
    --config lsstmonts_catalog_sedighe_alpha_as_xi.yaml
```

The existing zero-blending-factor handling is retained: filters with
`f_s == 0` are omitted and at least three positive catalog filters are
required.

## 3. LRT workflow, detectability gate, optimizer and production storage

### Hidden-parallax LRT pipeline

*Source: `Parallax_LSST/lsstmonts_catalog_sedighe/README.md`, lines 105-430. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/`. Added 2026-09-06.*

<!-- BEGIN HIDDEN_PARALLAX_LRT_STATUS -->

#### Hidden-parallax LRT pipeline

##### Scientific objective

The original scientific objective has not changed. Physical systems are taken from the Sedighe/LSSTMONTS catalogue and the primary physical population is simulated as FSPL microlensing with parallax.

The question is whether Rubin observations can distinguish that signal from an otherwise equivalent FSPL model without parallax.

The nested hypotheses are:

- `H0`: FSPL with `piEN = piEE = 0`
- `H1`: FSPL with parallax

The likelihood-ratio statistic is

`T = Delta chi2 = chi2(H0) - chi2(H1)`.

The auxiliary H0 truth population used in Monte Carlo calibration does not replace the original FSPL+parallax population. It is used only to determine the false-positive distribution of the LRT.

##### Original workflow versus current workflow

Originally:

```text
Sedighe catalogue event
    -> simulate FSPL + parallax
    -> fit FSPL models to Rubin data
```

Currently:

```text
Sedighe catalogue event
    -> construct Rubin cadence
    -> noise-independent pre-fit detectability
       -> FAIL: save diagnostics and stop
       -> PASS: simulate noisy realization
    -> fit H0 and H1
    -> T = chi2(H0) - chi2(H1)
    -> empirical H0 calibration / H1 power
```

The physical model of interest is therefore unchanged. The additions are the detectability gate, explicit nested LRT, bounded flux profiling, robust optimization, and empirical calibration.

##### Pre-fit detectability

The catalogue-level selection does not guarantee that the exact Rubin cadence assigned by the runner samples the microlensing event. A noise-independent detectability gate is therefore applied before the expensive fits.

The reference used for selection is FSPL without parallax, so selection does not depend on the parallax signal being tested.

Current requirements are:

- at least 10 usable Rubin observations;
- at least 3 Rubin bands;
- at least 5 observations within `|t-t0| <= tE`;
- at least one point before and after `t0` inside that interval;
- at least 6 expected points at 3 sigma relative to a constant model;
- Asimov `Delta chi2_const / Nobs >= 2`.

A 5000-event pilot gave:

```text
audited events      = 5000
detectable events   = 1508
not detectable      = 3492
detectable fraction = 0.3016
```

The catalogue row used in the earliest single-event noise experiments was later found to have no Rubin points inside `t0 +/- tE`. Its old empirical LRT threshold is therefore not used as the final calibration.

##### Bounded flux profiling

For fixed physical microlensing parameters, source and blend fluxes are linear nuisance parameters. The current implementation profiles them at every physical trial point while preserving the original allowed flux bounds.

The bounded linear problem is solved with `scipy.optimize.lsq_linear` using BVLS.

For H1, the nonlinear optimizer therefore works only in:

```text
t0, u0, tE, rho, piEN, piEE
```

The runtime patch is enabled with:

```bash
export HIDDEN_PARALLAX_BOUNDED_PROFILE=1
```

Fixed-physical-parameter validation showed agreement with the original bounded likelihood at approximately `1e-3` in chi-square or better.

##### H1 optimization

The current production candidate is the FAST optimizer:

```text
bounded flux profiling
    + embedded H0 start
    + 3x3 piE multistart
    + adaptive TRF polish
```

H0 is fitted with TRF. For H1, the best H0 physical solution is embedded with `piEN = piEE = 0`, a deterministic 3x3 grid in `(piEN, piEE)` supplies additional starts, and the best local solution is polished with tighter TRF tolerances.

##### Differential Evolution validation

Differential Evolution was used as an expensive global-search reference, not as the default production optimizer.

The benchmark used:

```text
strategy        = rand1bin
population_size = 10
max_iteration   = 1500
tol             = 0
atol            = 1e-4
seeds           = 20260903, 20260904
```

Each DE result was subsequently polished with TRF.

For 75 matched FAST versus DE+TRF datasets:

```text
median(delta_H1) = 2.65e-10
q90              = 2.27e-4
q95              = 7.27e-3
q99              = 2.91e-1
max              = 9.32e-1

N(delta_H1 > 0.01) = 4
N(delta_H1 > 0.1)  = 1
N(delta_H1 > 1)    = 0
N(delta_H1 > 5)    = 0
```

where `delta_H1 = chi2_H1_FAST - chi2_H1_DE+TRF`.

FAST tasks required about 43 seconds to 2.5 minutes per physical event in this benchmark. Completed GLOBAL DE+TRF tasks ranged from about 9 to 53 minutes, with many around 25-35 minutes. DE for every event is therefore not computationally justified.

The refined H1 likelihood is always:

`chi2_H1_best = min(chi2_H1_FAST, chi2_H1_DE_seed1, chi2_H1_DE_seed2)`.

A worse DE result never replaces FAST.

##### Current LRT strategy

The current adopted workflow is:

1. construct the Rubin event;
2. evaluate pre-fit detectability;
3. stop before fitting if the event is not detectable;
4. fit H0 with bounded-profile TRF;
5. fit H1 with FAST;
6. compute `T = chi2_H0 - chi2_H1`;
7. determine the empirical threshold `T_alpha` from H0 noise realizations;
8. refine only near-threshold cases with DE+TRF when necessary.

A provisional conservative refinement region is `|T_FAST - T_alpha| < 2`. This is deliberately wider than the largest FAST-to-DE correction observed so far (`0.932`) and must be reassessed after the full H0 calibration.

##### Configuration files

The runner is controlled by JSON configuration files.

Frozen reference configurations from the optimizer benchmark are stored in:

```text
configs/validation/lrt_benchmark/FAST.json
configs/validation/lrt_benchmark/GLOBAL.json
```

Historical development configurations are stored in:

```text
configs/validation/lrt_history/
```

For a new experiment, copy the FAST reference rather than editing the frozen file:

```bash
cp configs/validation/lrt_benchmark/FAST.json configs/my_experiment.json
```

Typical setup:

```bash
conda activate pyLIMA_test

export PROJECT_DIR="/export/storage3/rubin/microlensing/romanrubin/ulensing_degenerate_models/Parallax_LSST/lsstmonts_catalog_sedighe"
export CFG_PATH="$PROJECT_DIR/configs/my_experiment.json"
export HIDDEN_PARALLAX_BOUNDED_PROFILE=1

bash "$PROJECT_DIR/production/submit_lsstmonts_production_array.sh"
```

Important configuration groups:

- `simulation`: event generation, surveys and photometric filtering.
- `noise_realizations`: Monte Carlo realization count, seeds, paired noise and H0/H1 truth cases.
- `selection.prefit_detectability`: noise-independent Rubin detectability gate.
- `fit.fits`: H0/H1 model definitions, bounds and optimizer options.
- `fit.h1_multistart`: embedded-H0 initialization, piE multistart and adaptive polish.
- `fit.h1_multistart.diagnostic_global_de`: expensive DE validation/fallback.

For detectability:

- `audit_only = true`: compute detectability diagnostics only.
- `audit_only = false`: detectable events continue to H0/H1 fitting.

The H1 parameter domain must include `piEN = piEE = 0` so that H0 is nested inside H1.

DE diagnostics are stored separately under:

```text
_H1_global_DE/
    seed_<seed>/
        de_raw.npy
        trf_polish/
```

They are not automatically written into the ordinary H1 LRT columns.

##### LRT progress as of 2026-09-06

Completed:

- nested H0/H1 formulation;
- deterministic and paired noise realizations;
- H1 bounds including the H0 point;
- embedded-H0 initialization;
- bounded flux profiling;
- deterministic piE multistart;
- adaptive TRF polishing;
- strict DE diagnostic search;
- DE -> TRF optimizer benchmark;
- noise-independent pre-fit detectability;
- 5000-event detectability pilot;
- representative FAST-versus-DE validation.

Still required before quoting the final LRT threshold:

1. freeze the FAST production configuration;
2. generate a sufficiently large H0 Monte Carlo sample over detectable events;
3. determine empirical `T_alpha` for the chosen false-positive rate;
4. refine realizations close to `T_alpha` with DE+TRF where necessary;
5. recompute the final threshold;
6. apply the calibrated threshold to H1 simulations and measure power.

The scientific question remains the original one: can a Rubin light curve generated by an FSPL+parallax event be distinguished from the corresponding FSPL model without parallax?


##### Final pre-production integration and timeout policy

A final integration test was run on 50 physical catalogue events using the same
FAST production path intended for the full catalogue.

The test generated 100 logical datasets (H0 and H1 for each physical event).
Eighteen physical events passed the noise-independent detectability gate and 32
were rejected before fitting. H0/H1 pairing was exact for both noise seeds and
detectability status (50/50 pairs), and no negative LRT statistics were found.

For the 36 fitted logical datasets, the total wall-time distribution was
approximately:

- median: 91.85 s
- 95th percentile: 153.75 s
- maximum: 248.03 s

The slowest logical tasks were not dominated by the final H0/H1 TRF optimizer;
most of their excess wall time occurred in the broader additional-fit workflow.

For the initial full-catalogue FAST pass, a post-detectability wall-time limit
of 600 s per logical dataset is therefore adopted. This is deliberately
conservative relative to the observed timing distribution (~3.9 x q95 and
~2.4 x the observed maximum).

The timeout starts only after an event passes the pre-fit detectability gate.
A timed-out realization is recorded as `fit_timeout` with `needs_refit = true`.
It is never classified as a non-detection. Reproducibility information
(catalogue row, truth case, realization id, simulation seed, noise seed,
configuration and timeout metadata) is retained and timed-out realizations are
collected in `laggards.parquet` for a later dedicated refit pass.

The preliminary H0 sample from this integration test contained only 18
realizations (median T=2.16, q95=7.69, max=8.13) and is used only as a sanity
check. It is explicitly not the final calibration of T_alpha. The full
detectable H0 population will be used for that calibration.

A detailed record of the pre-production validation is stored in
`validation/results/preproduction_LRT_validation_20260906.md`.



###### Full-production storage policy

Full-catalogue production retains the complete scientific event products while
avoiding millions of persistent small files.

During execution, each chunk uses the standard per-event `fits/`, `models/`,
`results/`, and log layout. After the runner completes successfully, these
trees are collected into one uncompressed TAR archive for the chunk. The
archive is checked for readability and assigned a SHA256 checksum before any
source tree is deleted. A JSON manifest records the archive, row interval,
frozen configuration checksum, workers, source roots, size, and checksum.

Population-level products remain directly accessible outside the archive:
`run_summary.parquet`, `run_summary.csv`, `laggards.parquet`,
`laggards.csv`, the frozen configuration, and event-task tables.

The archived event products retain simulated light curves, truth parameters,
final H0/H1 fits, multistart diagnostics, and per-event logs. Therefore events
selected later from the empirical H0/H1 distributions can be extracted and
replotted without rerunning their simulations.

The production configuration checkpoints the population summary every 50
logical datasets instead of rewriting it after every completed realization.

A 10-event smoke test (SLURM job 103112) reduced the completed chunk to 14
persistent files while preserving all event artifacts. Comparison with the
pre-archive integration showed identical status/seeds/detectability and no
differences across 81 checked scientific numerical summary columns.


<!-- END HIDDEN_PARALLAX_LRT_STATUS -->

### Validation utilities

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/README.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/`. Added 2026-09-06.*

#### Validation utilities

Numerical and statistical validation experiments used to justify choices in the hidden-parallax pipeline.

- `detectability/`: Rubin pre-fit detectability audits.
- `lrt/`: LRT Monte Carlo and FAST-versus-DE validation.
- `optimizer/`: optimizer and parameter-bound sensitivity tests.

These are validation tools, not ordinary catalogue-production entry points. See the repository-level `README.md`.

### Final pre-production LRT validation

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/results/preproduction_LRT_validation_20260906.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/results/`. Added 2026-09-06.*

#### Final pre-production LRT validation

Date: 2026-09-06/07

##### Integration test

- 50 physical catalogue events.
- 1 paired noise realization per truth case.
- 100 logical H0/H1 datasets.
- 18/50 physical events passed pre-fit detectability.
- 32/50 were rejected before fitting.
- 36 logical datasets completed the FAST fits.
- H0/H1 noise-seed pairing: 50/50.
- H0/H1 detectability-status pairing: 50/50.
- Negative LRT statistics: 0.

Preliminary H0 LRT distribution (18 realizations):
- median T = 2.163316
- q95 T = 7.685363
- max T = 8.131761

These 18 H0 realizations are a validation sample only and are NOT used to define the final T_alpha.

Preliminary H1 distribution:
- median T = 153.443427
- min T = 2.338039
- max T = 712448.121722

Timing for successful logical datasets:
- median total wall time = 91.85 s
- q95 total wall time = 153.75 s
- maximum total wall time = 248.03 s

The slowest cases were not dominated by the final H0/H1 TRF optimizer. Most of the excess wall time occurred in the broader additional-fit workflow.

##### Timeout decision

A post-detectability timeout of 600 s per logical dataset is adopted for the first full FAST production pass.

Rationale:
- 600 s is about 3.9 times the observed q95.
- 600 s is about 2.4 times the observed maximum in the 50-event integration test.
- the timeout therefore targets pathological stragglers rather than normal FAST fits.
- the timeout starts only after pre-fit detectability passes.
- timeout events are marked fit_timeout / needs_refit and are never treated as scientific non-detections.
- timed-out realizations are written to laggards.parquet and must be refitted before final scientific conclusions.

##### Optimizer strategy

FAST remains the default production optimizer.
Differential Evolution is not run for every event because the detectable-event benchmark showed only small FAST-to-DE corrections while DE was roughly an order of magnitude to tens of times slower.
DE+TRF will be reserved for realizations close enough to the empirically calibrated T_alpha that an optimizer correction could change classification.

##### Statistical strategy

The full production run first builds the empirical H0 distribution over detectable events.
T_alpha will be calibrated from that population for the selected false-positive rate.
The same threshold will then be applied to H1 simulations to estimate statistical power.

##### Chunk artifact archival validation

Before full production, per-event output storage was changed to a chunk-level archive strategy.

Motivation:
- The 50-event integration produced 732 individual files.
- Linear extrapolation to 966000 physical events would imply of order 14 million files.
- Disk volume itself was acceptable, but filesystem metadata pressure from millions of files was not.
- Scientific inspection requires retaining simulated light curves, truth parameters, final H0/H1 fits, and optimizer diagnostics.

Policy adopted:
- run_summary.parquet and run_summary.csv remain directly accessible.
- laggards.parquet and laggards.csv remain directly accessible.
- frozen configuration and event-task tables remain directly accessible.
- fits/, models/, results/, and per-event logs are collected into one uncompressed TAR archive per chunk.
- the archive is verified with tar before source deletion.
- a SHA256 checksum and JSON manifest are written.
- original per-event trees are deleted only after successful archive verification.
- the DONE marker is written only after runner completion and archive verification.

Smoke test job 103112:
- 10 physical events / 20 logical H0-H1 datasets.
- 16 rejected_detectability and 4 ok.
- job completed successfully with exit code 0.
- archive size: 4730880 bytes.
- final chunk directory contained 14 files.
- archive SHA256 verification passed.

Scientific equivalence test:
- status, simulation_seed, noise_seed, and detectability_pass were identical to the previous integration run.
- 81 scientific numerical summary columns were compared.
- no numerical differences were found.

Recovery test:
- event 6 was recovered from the archive.
- H0 and H1 HDF5 files retained time, flux, magnitude, uncertainty, photometric masks, and model light curves.
- truth, fit_rr, multi_fit, final H0/H1 fit files, multistart diagnostics, and per-event logs were retained.

## 4. Fit domain and bounds

### Fit bounds and initialization reference

*Source: `Parallax_LSST/lsstmonts_catalog_sedighe/README.md`, lines 432-731. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/`. Added 2026-09-24.*

<!-- BEGIN FIT_CONFIG_REFERENCE -->

##### Fit bounds and initialization reference

This section documents the configuration semantics used by the hidden-parallax
runner. The purpose is to make the fitting domain and initialization choices
explicit without requiring inspection of the runner source code.

###### Where bounds are defined

The configuration contains:

    fit.bounds
    fit.fits.H0.bounds
    fit.fits.H1.bounds

`fit.bounds` is the general/default bound configuration used by the runner and
legacy/single-fit paths.

For the named likelihood-ratio fits, the model-specific bounds are:

    fit.fits.H0.bounds
    fit.fits.H1.bounds

H0 and H1 should use the same domain for their shared nuisance parameters:

    t0, u0, tE, rho

H1 additionally contains:

    piEN, piEE

For a valid H0/H1 likelihood-ratio test, the H1 parallax domain must contain

    piEN = 0
    piEE = 0

so that H0 is nested inside H1.

When changing production bounds, keep `fit.bounds` and the corresponding
H0/H1 definitions consistent unless a validation experiment intentionally
requires otherwise.


###### Bound specifications

###### Explicit interval

A two-element list defines a fixed absolute fitting interval.

Example:

    "u0": [-2.0, 2.0]

means

    -2 <= u0 <= 2

Similarly,

    "tE": [0.1, 750.0]

defines a global domain independent of the individual simulated truth.

This is the preferred representation for truth-independent production bounds.


###### center_width with explicit center

Example:

    "piEN": {
        "type": "center_width",
        "center": 0.0,
        "half_width": 10.0
    }

defines

    center - half_width <= parameter <= center + half_width

and therefore gives

    -10 <= piEN <= 10

This representation is useful for symmetric zero-centered parallax bounds.


###### center_width without explicit center

Example:

    "t0": {
        "type": "center_width",
        "half_width": 30.0
    }

or

    "u0": {
        "type": "center_width",
        "half_width": 1.0
    }

uses an event-dependent reference value as the center.

In simulations where that reference comes from the generated event, this makes
the resulting fitting interval dependent on the event truth.

This is scientifically important for likelihood-ratio tests. A truth-dependent
bound changes the parameter space over which the minimum chi-square is found
and can therefore bias the LRT statistic.


###### relative

Example:

    "tE": {
        "type": "relative",
        "frac": 1.0,
        "lower": 0.1,
        "upper": 20000.0,
        "min_width": 0.1
    }

constructs an interval relative to an event reference value.

For a positive reference value p_ref, the nominal scale is approximately

    p_ref * (1 - frac)  to  p_ref * (1 + frac)

subject to the configured `lower`, `upper`, and `min_width` safeguards.

Thus, with `frac = 1`, the upper scale is approximately

    2 * p_ref

before application of the global safeguards.

If `p_ref` originates from the simulated truth, this bound is also
truth-dependent.


###### Scientific rule for the hidden-parallax LRT

The fitting domain and optimizer initialization are different choices.

For the final scientific LRT, the allowed fitting domain must not depend on the
individual event truth.

The statistic is

    Delta_chi2_LRT = chi2_H0_min - chi2_H1_min

and should compare minima over predefined H0 and H1 model spaces.

Truth-dependent bounds can prevent either model from reaching its actual
minimum and therefore bias Delta_chi2.

The bounds audit performed for this project showed that the previous
truth-dependent nuisance-parameter bounds could strongly penalize H0 and
inflate the inferred LRT statistic.


###### t0 bounds

A truth-independent t0 domain should preferably be derived from the timestamps
available to the fit, for example

    t_min <= t0 <= t_max

rather than from

    t0_true +/- constant

Increasing the width of a truth-centered interval does not remove the
truth dependence.


###### Initial guesses

The runner accepts

    "initial_guess": "truth"

for controlled validation experiments that deliberately initialize physical
parameters at their simulated values.

Using truth as an initial guess is conceptually different from using
truth-dependent bounds:

- an initial guess determines where the optimizer starts;
- a bound determines which parameter values are allowed in the statistical
  model.

Truth initialization can therefore be useful for optimizer validation while
the fitting domain itself remains truth-independent.


###### Embedded H0 initialization of H1

With

    "h1_initialization": "embedded_H0"
    "h1_embed_fluxes_from_H0": true

the best H0 solution is embedded into H1 with

    piEN = 0
    piEE = 0

and the H0 fitted flux solution is reused when requested.

This provides an explicit nested-model starting point for H1.


###### H1 parallax multistarts

The runner supports two multistart conventions.

###### Absolute parallax starts

Preferred for bounds-sensitivity experiments:

    "piEN_grid_values": [-0.99865, 0.0, 0.99865]
    "piEE_grid_values": [-1.100548, 0.0, 1.100548]

These are physical parallax values and are independent of the H1 bound width.

Both `piEN_grid_values` and `piEE_grid_values` must be supplied together.
Every grid value must lie inside the corresponding H1 fitting domain.

When absolute values are supplied, they take precedence over the legacy
fractional grid.


###### Legacy fractional parallax starts

The older configuration uses

    "piE_grid_fractions": [-0.5, 0.0, 0.5]

The physical starting values are obtained by multiplying these fractions by
the corresponding parallax-bound half-width.

For the previous production bounds

    piEN half-width = 1.9973
    piEE half-width = 2.201096

this produces

    piEN starts = -0.99865, 0, +0.99865
    piEE starts = -1.100548, 0, +1.100548

Therefore, changing the parallax bound while retaining
`piE_grid_fractions` also changes the optimizer starting positions.

This is undesirable for a bounds-convergence experiment because two things
would change simultaneously.

For bounds-convergence studies, use absolute `piEN_grid_values` and
`piEE_grid_values`.


###### Bounds-convergence validation

Before adopting a production domain, compare increasingly broad
truth-independent bounds while keeping fixed:

- simulated data;
- noise realization;
- optimizer;
- optimizer tolerances;
- physical initial guesses;
- H1 parallax multistarts;
- bounded flux profiling.

Only the fitting bounds should change.

For example, compare

    delta_chi2_H0 =
        chi2_H0_moderate - chi2_H0_stress

and

    delta_chi2_H1 =
        chi2_H1_moderate - chi2_H1_stress

A production domain is considered sufficiently broad when enlarging it further
does not materially change the relevant minima and the winning solutions are
not artificially pinned to a boundary.

Bounds-validation configurations are stored under

    configs/validation/bounds_convergence/

<!-- END FIT_CONFIG_REFERENCE -->

### Configuration files

*Source: `Parallax_LSST/lsstmonts_catalog_sedighe/configs/README.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/configs/`. Added 2026-09-24.*

#### Configuration files

Validation configurations are separated into:

- `validation/detectability/`
- `validation/lrt_benchmark/`
- `validation/lrt_history/`

`lrt_benchmark/FAST.json` and `GLOBAL.json` are frozen reference configurations.
Historical development configs under `lrt_history/` document optimizer development and are not the current production setup.

For a new experiment, copy a reference config rather than editing a frozen benchmark config in place.
See the main `README.md` for configuration usage and the current LRT workflow.

##### Bounds validation

Truth-independent fitting-domain and bounds-convergence configurations are
stored in:

    validation/bounds_convergence/

See the main project `README.md`, section
"Fit bounds and initialization reference", for the supported bound
specifications, initialization modes, and H1 parallax multistart conventions.

### Hidden-parallax fit-domain / bounds audit

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_audit/README.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_audit/`. Added 2026-09-09.*

#### Hidden-parallax fit-domain / bounds audit

##### Purpose

This validation tests whether the truth-dependent physical bounds used in the original hidden-parallax production artificially increase the LRT.

The validation sample contains 17 covariance-tail events and 17 matched controls.

Sample definition:
- data/refit_manifest.csv
- data/tail_control_combined.csv

##### Production parity

The refits reuse the exact photometric realizations from production. No events are resimulated.

The refits use the same flux treatment as production:
- telescopes_fluxes_method = polyfit
- exact bounded telescope-flux profile
- fsource >= 0
- ftotal >= 0
- fsource and ftotal bounded above by max observed flux
- Numerical Jacobian

The bounded flux profile is enabled with HIDDEN_PARALLAX_BOUNDED_PROFILE=1.

##### Truth-independent physical fit domain

t0: full time range of the fitted photometry
u0: [-5, 5]
tE: [0.1, 20000] days
rho: [1e-7, 10]

The same nuisance-parameter domain is used for H0 and H1.

##### Definitions

I0 = old_h0_chi2 - new_h0_chi2
I1 = old_h1_chi2 - new_h1_chi2
old_lrt = old_h0_chi2 - old_h1_chi2
new_lrt = new_h0_chi2 - new_h1_chi2
delta_lrt = new_lrt - old_lrt
fractional_lrt_reduction = 1 - new_lrt / old_lrt

##### Main scripts

run_bounds_audit_refit_core.py
Snapshot of the validated local refit runner.

run_bounds_audit_refit.py
Portable launcher for the audit runner.

run_refit_sample.sh
Runs all events in the 17+17 manifest.

collect_refit_results.py
Collects the per-event summary files into one table.

make_bounds_audit_figures.py
Regenerates the bounds-audit figures from the consolidated table.

##### Existing validated results

The completed 34-event refits are stored at:
~/Downloads/hidden_parallax/hidden_parallax_refit_test

To collect the existing results:

python validation/bounds_audit/collect_refit_results.py --work-root "$HOME/Downloads/hidden_parallax/hidden_parallax_refit_test"

Then regenerate the figures with:

python validation/bounds_audit/make_bounds_audit_figures.py

##### Scientific interpretation

The 17+17 matched audit shows that widening the physical fit domain can strongly improve H0 in both covariance tails and matched controls, while H1 is generally much more stable.

Therefore the effect is not specific to the covariance-tail selection.

The H5 photometric simulations remain valid. The population LRT should be recomputed using truth-independent physical bounds.

##### Reproducing the completed local audit

The validated 34-event work directory on the local machine is:

`$HOME/Downloads/hidden_parallax/hidden_parallax_refit_test`

Set:

```bash
export HIDDEN_PARALLAX_BOUNDS_AUDIT_ROOT="$HOME/Downloads/hidden_parallax/hidden_parallax_refit_test"
export ROMAN_RUBIN_DIR="$HOME/microlensing/simulation_Rubin/roman_rubin"
```

Collect the 34 completed fits with:

```bash
python validation/bounds_audit/collect_refit_results.py --work-root "$HIDDEN_PARALLAX_BOUNDS_AUDIT_ROOT"
```

Regenerate all bounds-audit figures with:

```bash
python validation/bounds_audit/make_bounds_audit_figures.py
```

### Hidden-parallax profile-likelihood validation

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/profile_likelihood/README.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/profile_likelihood/`. Added 2026-09-09.*

#### Hidden-parallax profile-likelihood validation

This directory contains the profile-likelihood diagnostics used to investigate
the local and global validity of the H1 covariance matrix.

The principal case studies were catalog rows 63218 and 72168.

The diagnostics showed that:

- the local quadratic covariance approximation can be accurate near an H1
  minimum;
- nuisance-parameter bounds, particularly rho in the original production
  domain, can invalidate an unconstrained covariance extrapolation;
- the global likelihood can contain substantially different valleys even when
  the local Hessian is well behaved.

These diagnostics motivated the subsequent `validation/bounds_audit/`
experiment.

The scripts stored here are snapshots of the scripts used during that
validation. Large H5 and NPY artifacts are intentionally not committed to Git.

### Hidden-parallax bounds convergence validation

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/README.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/`. Added 2026-09-11.*

#### Hidden-parallax bounds convergence validation

##### Scientific purpose

The final hidden-parallax analysis must support three related questions:

1. Detectability:
   Can annual parallax be distinguished from an FSPL model without parallax?

2. Confusion:
   If parallax is not detected, can a no-parallax FSPL model provide an
   acceptable fit while returning biased values of t0, u0, tE, or rho?

3. Characterization:
   When the event is fitted, how accurately and precisely are the physical
   microlensing parameters recovered?

The likelihood-ratio statistic is

    Delta chi2 = chi2_H0,min - chi2_H1,min

with

    H0 = FSPL without parallax
    H1 = FSPL with annual parallax.

For this statistic to be meaningful, both minima must be robust against
arbitrary truth-dependent fit bounds and against local optimizer basins.

##### Why this validation exists

The original production used truth-dependent bounds for the shared physical
parameters. The 34-event audit demonstrated that these bounds can artificially
increase chi2_H0 and therefore inflate the LRT.

Subsequent truth-independent tests compared the following domains:

candidate:
    u0  = [-2, 2]
    tE  = [0.1, 750] d
    rho = [1e-7, 2]
    piE components = [-10, 10]

stress:
    u0  = [-5, 5]
    tE  = [0.1, 2000] d
    rho = [1e-7, 5]
    piE components = [-20, 20]

historical audit:
    u0  = [-5, 5]
    tE  = [0.1, 20000] d
    rho = [1e-7, 10]

Pooling all already-known H0 solutions showed:

- candidate and stress differ because candidate excludes known minima in
  tE and rho for several events;
- stress and the historical audit agree for 33/34 events after pooling;
- the remaining event, catalog_row=83085, has a known H0 solution with
  tE ~ 2890.6 d, outside stress but well inside 5000 d.

Therefore the next validation reference domain is:

reference5000:
    t0  = full temporal range of the fitted Rubin photometry
    u0  = [-5, 5]
    tE  = [0.1, 5000] d
    rho = [1e-7, 5]
    piE components = [-20, 20] for this validation only

The piE limits above are NOT the final production H1 limits. Final H1 bounds
must later be checked against the full generating catalogue.

##### Cross-seeding

Independent TRF runs can converge to different local minima even when one
domain contains the other. Therefore domain convergence cannot be assessed
only by comparing independent optimizations.

For the 34-event validation sample we construct diagnostic H0 cross-seeds from
the best already-known H0 solutions in:

- historical audit
- candidate
- stress

Only seeds lying inside reference5000 are retained.

These cross-seeds are a validation device, not a production initialization
strategy. They are allowed to use previously discovered solutions because the
question being asked here is:

    Does the proposed parameter domain contain the relevant likelihood minima?

The final production initialization must remain truth-independent.

##### Acceptance criteria for reference5000

For each event:

1. The reference5000 H0 refit should reproduce or improve the best previously
   known H0 solution that lies inside reference5000.

2. We use a tolerance of

       Delta chi2 <= 0.1

   for the bounds-convergence diagnostic.

3. Pooling every known solution should not reveal a solution with lower chi2
   outside reference5000 by more than 0.1.

4. The winning solution should not be pinned to a physical bound.

If these criteria hold for the 34-event diagnostic sample, the next step is
to repeat the test on the pre-selected extreme-parameter sample.

##### Important distinction

Bounds convergence and optimizer convergence are separate questions.

This validation determines whether the likelihood domain is sufficiently
broad. It does not establish the final production multistart strategy.

After bounds are frozen, production initialization and optimizer robustness
will be validated separately using truth-independent starts.

##### Downstream science

Once bounds and optimization are frozen, the production must preserve enough
information for:

- empirical H0 LRT calibration;
- parallax detection power;
- hidden/confused-parallax classification;
- H0 bias and formal uncertainty in t0, u0, tE, rho;
- H1 bias and uncertainty in t0, u0, tE, rho, piEN, piEE;
- z-scores and empirical coverage;
- multimodality diagnostics from the multistart solutions;
- targeted profile likelihood analysis of problematic subsets.


##### Result: 34-event reference5000 validation

The cross-seeded reference5000 validation was completed on the original
34-event tail/control diagnostic sample.

Results:

- N events: 34
- reference5000 refits worse than the best previously known feasible
  H0 minimum by Delta chi2 > 0.1: 0/34
- maximum refit-minus-preexisting Delta chi2:
  1.09139364e-11
- events with a known better H0 solution outside reference5000 by
  Delta chi2 > 0.1: 0/34
- maximum pooled reference5000-minus-historical-domain Delta chi2: 0
- pooled H0 winners at or near a physical reference5000 bound: 0/34

The previously problematic event catalog_row=83085 recovers the known
historical H0 solution with tE approximately 2890.63 d inside the
reference5000 domain.

Conclusion:

    reference5000 is accepted as the shared-parameter reference domain
    for the 34-event bounds validation sample.

This does not yet establish final production bounds. The next required
test is the independently selected 100-event extreme-parameter sample.

The H1 optimization/bounds problem remains a separate validation task.
Several reference5000 runs found H1 minima below the original production
H1 minimum, which matters for both the LRT and parameter characterization.


##### Extreme100 shared H0-domain validation

After the 34-event reference5000 closure test, the shared H0 nuisance
domain is tested on an independent 100-event sample selected to stress:

- large tE;
- large rho;
- large u0;
- large piE;
- events just outside the original H1 piE box.

The sample contains 20 unique events from each category.

For this validation only, H0 is refitted. H1 is not rerun because the
question here is exclusively whether the shared nuisance domain
(t0, u0, tE, rho) is sufficiently broad.

The two nested H0 domains are:

reference5000:
    t0  = full observed Rubin time range
    u0  = [-5, 5]
    tE  = [0.1, 5000] d
    rho = [1e-7, 5]

control20000:
    t0  = full observed Rubin time range
    u0  = [-10, 10]
    tE  = [0.1, 20000] d
    rho = [1e-7, 10]

Because reference5000 is contained in control20000, the exact minima must
satisfy

    chi2_control <= chi2_reference.

Independent TRF runs need not respect this ordering because they may
converge to different basins. Therefore the analysis pools all successful
solutions from both domains and computes:

1. the best solution feasible in reference5000;
2. the best solution feasible in control20000.

The pooled difference

    Delta chi2_domain =
        chi2_pooled_reference5000
        - chi2_pooled_control20000

is non-negative by construction.

A value larger than 0.1 is treated as evidence that reference5000 excludes
a currently known better H0 solution.

Independent-run differences larger than 0.1 are treated as optimizer
diagnostics rather than bound evidence.

Events with a domain or optimizer discrepancy larger than 0.1 are then
cross-seeded in a second pass. Cross-seeding is a validation device only
and is not a proposed production initialization strategy.

##### Current validation checkpoint

The current H0/H1 fitter-validation state, including the validated
parameter domains, Gate-1 H0 results, Gate-2 H1 multistart results,
open decisions, and next validation step, is documented in:

- `VALIDATION_STATUS_2026-09-14.md`

This checkpoint should be read before modifying the current H0/H1
bounds, multistart strategies, coordinate parameterizations, or
nestedness handling.

### Hidden-parallax fitter validation status

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/VALIDATION_STATUS_2026-09-14.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/`. Added 2026-09-14.*

#### Hidden-parallax fitter validation status

**Date:** 2026-09-14

This document records the current validation state of the H0/H1 fitting
pipeline used for the LSST hidden-parallax experiment.

The purpose is to make the current scientific and numerical choices
reproducible without relying on conversation history.

---

##### 1. Scientific problem

We compare two finite-source microlensing models:

- **H0:** FSPL without annual parallax
- **H1:** FSPL with annual parallax

with nonlinear parameters

\[
H0 = (t_0,u_0,t_E,\rho)
\]

and

\[
H1 =
(t_0,u_0,t_E,\rho,\pi_{E,N},\pi_{E,E}).
\]

The likelihood-ratio statistic is

\[
\Delta\chi^2
=
\chi^2_{H0}
-
\chi^2_{H1}.
\]

Both models use the same finite-source treatment and the same
box-constrained weighted least-squares profiling of the flux parameters.

The validation has three distinct goals:

1. **Detection:** determine whether annual parallax is distinguishable
   from H0.
2. **Hidden-parallax / confusion:** determine whether H0 can provide an
   acceptable fit while biasing inferred microlensing parameters.
3. **Characterization:** determine how accurately the H1 parameters and
   uncertainties are recovered.

Detection and characterization are intentionally treated as different
questions.

---

##### 2. Important historical issue

The original production fits used truth-dependent and relatively narrow
bounds.

In particular, the old H1 parallax limits were approximately

\[
\pi_{E,N}\in[-1.9973,1.9973],
\qquad
\pi_{E,E}\in[-2.201096,2.201096].
\]

These limits exclude part of the simulated population and therefore the
old H1 fits cannot be used as final scientific measurements.

Old fits may still be used as **initial guesses / warm starts**, provided
that the fit is rerun with the new validated domain.

The old production chi2 values are diagnostic only.

---

##### 3. Current candidate parameter domain

The current profile used for the production-candidate validation is

`production_candidate`.

The shared H0/H1 nuisance-parameter bounds are

\[
u_0\in[-10,10],
\]

\[
t_E\in[0.1,500000]\ {\rm d},
\]

\[
\rho\in[10^{-7},10].
\]

For H1,

\[
\pi_{E,N}\in[-40,40],
\qquad
\pi_{E,E}\in[-40,40].
\]

The ±40 parallax domain was chosen to safely contain the support of the
full simulated catalogue, whose individual parallax components reach
approximately +32.

###### t0 domain

The default domain is data driven:

\[
t_0\in[t_{\min},t_{\max}],
\]

where the limits come from the finite Rubin time series for the event.

A global enlargement of this interval was tested and rejected because
it changed optimizer trajectories even for events whose final solution
remained inside the original interval.

The final Gate-1 policy is therefore adaptive:

1. fit with the base interval;
2. if the winning H0 solution has active `t0`,
   rerun the event using

\[
[t_{\min}-0.25T_{\rm obs},
 t_{\max}+0.25T_{\rm obs}];
\]

3. retain the better solution.

In the `extreme100` validation sample this rescue was triggered only for
catalog row `36103`.

For an LRT, H0 and H1 must use the same shared nuisance-parameter domain.
The Gate-2 H1 runs therefore read the event-specific `t0_margin_factor`
from the final H0 anchor manifest.

---

#### GATE 1 — H0 validation

##### 4. Gate-1 oracle

The broad H0 validation used four TRF coordinate systems:

- `physical`
- `log_te`
- `log_rho`
- `log_te_rho`

with 13 starts per coordinate system.

This gives a 52-fit validation oracle per event.

The coordinate transforms affect only the internal TRF coordinates.
Physical bounds, objective function, flux profiling, and reported
physical parameters remain unchanged.

No individual coordinate system reliably reproduced the four-mode
oracle.

Examples of large disagreements were found for catalog rows such as

- `62786`
- `71075`
- `82728`
- `578896`
- `52609`
- `577615`

which demonstrated that optimizer-basin effects are important for H0.

---

##### 5. H0 bounds validation

Using the four-mode oracle on `extreme100`, the winning H0 parameters
were comfortably inside

\[
u_0\in[-10,10],
\quad
t_E\in[0.1,500000],
\quad
\rho\in[10^{-7},10].
\]

The hardest event in the previous tE-bound analysis was row `577615`.

Its H0 solution stabilized only after allowing very large timescales:

- `tE_max = 5000 d`: boundary dominated
- `tE_max = 20000 d`: boundary dominated
- `tE_max = 50000 d`: boundary dominated
- `tE_max = 100000 d`: boundary dominated
- `tE_max = 500000 d`: interior solution
- `tE_max = 1000000 d`: consistent with the 500000 d result to much
  better than the adopted chi2 tolerance

The winning `extreme100` H0 solution for this event has approximately

\[
t_E \simeq 1.9\times10^5\ {\rm d},
\]

so the 500000 d limit is intentionally very broad.

---

##### 6. Final fixed H0 start set found in Gate 1

An exact set-cover analysis was performed over the 52
`(coordinate mode, start)` strategies.

The strict requirement was

\[
\chi^2_{\rm selected}
-
\chi^2_{\rm 52-fit\ oracle}
\leq0.1
\]

for every event in `extreme100`.

A fixed set of 18 strategies was sufficient.

The implemented `gate1_final18` semantic plan contains

- 3 `physical` starts
- 6 `log_te` starts
- 8 `log_rho` starts
- 1 `log_te_rho` start

for 18 H0 optimizations per ordinary event.

The adaptive t0 rescue reruns the same plan only if the winning H0
solution has active `t0`.

For `extreme100`, only row `36103` required this rescue.

The final adaptive result reproduced the Gate-1 reference oracle with

- `N(delta chi2 > 0.1) = 0`
- maximum delta chi2 approximately `0.02714`

and all final winning H0 solutions were interior to the final parameter
domain.

The exact 18-strategy solution is not unique. A later maximum-coverage
MILP found another 18-strategy set with the same strict coverage.
Therefore the robust result is the **required cardinality under this
fixed-strategy criterion**, not a claim that one particular list of 18
starts is uniquely preferred.

---

##### 7. Can H0 use only 1–3 starts?

An exhaustive ablation over the already-computed 52-fit oracle gave:

| H0 fits | Best fixed strategy result | N(delta>0.1) | N(delta>1) | N(delta>10) | max delta |
|---:|---|---:|---:|---:|---:|
| 1 | best single strategy | 51 | 37 | 24 | 120955 |
| 2 | best pair | 37 | 24 | 14 | 24837 |
| 3 | best triplet | 27 | 18 | 7 | 11778 |

Therefore 2–3 fixed H0 fits are not sufficiently reliable for the LRT.

This is especially important because an upward error in H0 chi2 enters
directly as an artificial increase in

\[
\Delta\chi^2_{\rm LRT}.
\]

A poor H0 minimum can therefore produce a false parallax detection.

---

##### 8. H0 fixed-strategy coverage curve

A maximum-coverage MILP was used to determine the best possible fixed
coverage at tolerance

\[
\Delta\chi^2\le0.1
\]

for each number of H0 strategies.

The number of failures was

| k | N(delta>0.1) |
|---:|---:|
| 1 | 51 |
| 2 | 37 |
| 3 | 27 |
| 4 | 21 |
| 5 | 17 |
| 6 | 14 |
| 7 | 12 |
| 8 | 10 |
| 9 | 9 |
| 10 | 8 |
| 11 | 7 |
| 12 | 6 |
| 13 | 5 |
| 14 | 4 |
| 15 | 3 |
| 16 | 2 |
| 17 | 1 |
| 18 | 0 |

Thus no small fixed multistart set reproduces the Gate-1 oracle at the
adopted tolerance.

This does **not** establish that production must always execute 18 H0
fits.

The next planned H0 optimization step is to investigate a sequential /
adaptive strategy:

- execute a small base set;
- use information available from those fits to detect unstable events;
- execute additional rescue starts only when needed.

No such trigger has yet been validated.

Optimizer `success`, active bounds, or optimality alone must not be
assumed to identify wrong basins: previous Gate-1 tests showed that
incorrect local minima can be interior and reported as successful.

---

#### GATE 2 — H1 validation

##### 9. Controlled H1 experiment

This is a controlled simulation.

The generating parameters are known, and using truth-assisted
initialization is intentional.

This is not intended to represent a blind observational-discovery
pipeline.

The H1 tests use

`production_candidate`

with

\[
u_0\in[-10,10],
\quad
t_E\in[0.1,500000],
\quad
\rho\in[10^{-7},10],
\]

and

\[
\pi_{E,N},\pi_{E,E}\in[-40,40].
\]

---

##### 10. Initial controlled4 strategy

The first reduced H1 multistart strategy used four starts:

1. `truth`
2. `H0_NESTED_piE_0`
3. `truth_half_piE`
4. `truth_mirror_u0_piEN`

The definitions are:

###### truth

Exact generating nonlinear parameters.

###### H0_NESTED_piE_0

The final validated H0 nonlinear solution with

\[
\pi_{E,N}=\pi_{E,E}=0.
\]

###### truth_half_piE

Truth parameters except

\[
\boldsymbol{\pi}_{E,\rm init}
=
0.5\boldsymbol{\pi}_{E,\rm true}.
\]

###### truth_mirror_u0_piEN

Truth parameters with

\[
u_0\rightarrow-u_0,
\qquad
\pi_{E,N}\rightarrow-\pi_{E,N},
\]

while keeping the remaining truth parameters unchanged.

All four are rerun with the new broad production-candidate bounds.

---

##### 11. controlled4 extreme100 result

All 100 `extreme100` events were fitted with the four H1 starts using
the physical parameterization.

The four starts all found useful minima in different events.

A comparison against historical H1 results showed three clear cases
where the old final solution pointed to a better basin than
`controlled4`:

- row `79700`
- row `85380`
- row `87786`

The old H1 solution was therefore tested as an additional **initial
guess only**.

It is not accepted as a final fit without rerunning the new fitter.

---

##### 12. old_final_reseed

The fifth H1 start is

`old_final_reseed`.

It uses the nonlinear solution from the historical final H1 fit as the
initial point, but reruns the current fitter using the broad new bounds.

For the three initially problematic events it recovered or improved the
old basin:

###### row 79700

`controlled4` best:

\[
\chi^2 \simeq133.91894
\]

`old_final_reseed`:

\[
\chi^2 \simeq132.94087.
\]

###### row 85380

`controlled4` best:

\[
\chi^2 \simeq95.49552
\]

`old_final_reseed`:

\[
\chi^2 \simeq91.98922.
\]

###### row 87786

`controlled4` best:

\[
\chi^2 \simeq269.34380
\]

`old_final_reseed`:

\[
\chi^2 \simeq266.73513.
\]

The `old_final_reseed` start was subsequently run once for all 100
events so that the five-start H1 ablation could be performed without
rerunning the original four fits.

---

##### 13. Five-start H1 oracle used for the current ablation

The current H1 validation reference is the minimum over

1. `truth`
2. `H0_NESTED_piE_0`
3. `truth_half_piE`
4. `truth_mirror_u0_piEN`
5. `old_final_reseed`

plus the exact already-computed H0 point when evaluating mathematical
nestedness.

Among the five H1 optimizations, the oracle winners in `extreme100`
were:

- `H0_NESTED_piE_0`: 30
- `old_final_reseed`: 25
- `truth_mirror_u0_piEN`: 17
- `truth`: 15
- `truth_half_piE`: 13

Thus each of the five tested H1 starts contributes useful minima for
some events.

---

##### 14. H1 start ablation

The best fixed strategies found for each number of H1 fits were:

| H1 fits | N(delta>0.1) | N(delta>1) | max delta |
|---:|---:|---:|---:|
| 1 | 48 | 26 | 195.9 |
| 2 | 19 | 9 | 4.25 |
| 3 | 10 | 5 | 3.66 |
| 4 | 4 | 3 | 3.66 |
| 5 | 0 | 0 | 0 |

The best four-fit subset excludes `truth`, but fails the 0.1 criterion
for four events:

- `35101`: delta approximately 3.659
- `81449`: delta approximately 1.311
- `579071`: delta approximately 0.215
- `579320`: delta approximately 2.873

In all four cases `truth` is the five-start oracle winner.

Therefore, under the current strict fixed-strategy criterion, all five
H1 starts are required on `extreme100`.

This is still only five H1 optimizations per event, rather than the
earlier experimental strategy that scaled the number of fits with the
number of historical piE basins.

---

##### 15. Nestedness

Mathematically,

\[
H0\subset H1
\]

because H0 corresponds to

\[
\pi_{E,N}=\pi_{E,E}=0.
\]

The exact final H0 solution should therefore always be considered an
allowed H1 point.

For scientific LRT construction the final H1 chi2 must satisfy

\[
\chi^2_{H1}
\leq
\chi^2_{H0}.
\]

The H0 nested point should be available explicitly rather than relying
on a TRF optimization started at H0 to return exactly the same objective
value.

The raw H1 optimizer result must nevertheless still be monitored.
Taking the minimum with the exact H0 point must not be used to hide
systematic optimizer failures.

A production implementation should therefore store both

- raw best H1 optimized chi2;
- exact embedded-H0 chi2;

and report whether the raw optimizer itself satisfies nestedness within
the adopted numerical tolerance.

---

##### 16. Important interpretation of old H1 fits

The old H1 fits were obtained with invalidly narrow parallax bounds and
must not be used as final measurements.

`old_final_reseed` is acceptable in the current controlled validation
only because:

1. it supplies an initial point;
2. the current optimizer is rerun;
3. the current broad bounds are used;
4. the resulting new fit, not the historical chi2, is evaluated.

A future self-contained fitter for entirely new events should not
depend on an old production result. If needed, this warm start will
eventually need to be replaced by an internally generated
initialization rule.

---

#### CURRENT STATUS

##### 17. What is currently validated

The following points have strong support from the `extreme100`
validation:

- broad shared domain:
  - `u0 = [-10,10]`
  - `tE = [0.1,500000] d`
  - `rho = [1e-7,10]`
- H1 parallax candidate domain:
  - `piEN = [-40,40]`
  - `piEE = [-40,40]`
- base data-driven t0 interval;
- adaptive `0.25*Tobs` t0 rescue for an active H0 t0 bound;
- the H0 problem has serious optimizer-basin structure;
- 2–3 fixed H0 starts are not adequate;
- 18 fixed H0 strategies reproduce the 52-fit Gate-1 oracle within
  delta chi2 <= 0.1 for `extreme100`;
- the reduced H1 problem can be handled with a small fixed multistart;
- among the five currently tested H1 starts, all five are needed to
  reproduce the current five-start oracle at delta chi2 <= 0.1 on
  `extreme100`.

---

##### 18. What is NOT yet frozen

The following decisions are still under validation:

- whether H0 can use a substantially cheaper **adaptive** strategy
  instead of 18 fixed fits;
- whether an observable trigger based on the first few H0 fits can
  reliably identify events requiring rescue;
- whether H1 needs any additional coordinate-system rescue beyond the
  current physical-coordinate five-start strategy;
- symmetric t0-domain handling if H1 itself reaches a t0 boundary;
- final production representation of the exact embedded H0 candidate;
- final uncertainty / covariance / multimodality treatment for H1;
- empirical H0 LRT threshold calibration.

The empirical null-LRT calibration must be performed only after the
fitter and configuration are frozen.

---

#### KEY REPOSITORY FILES

##### 19. Main fitter

- `validation/bounds_audit/run_bounds_audit_refit_core.py`
- `validation/bounds_audit/run_bounds_audit_refit.py`

The core currently contains validation switches for

- bounds profiles;
- TRF coordinate parameterization;
- t0 margin;
- H0 start plans;
- H1 start plans;
- exact H0 anchor manifest.

---

##### 20. Gate-1 analysis files

Important Gate-1 analysis/results include

- `results/gate1_all_start_fits.csv`
- `results/gate1_minimum_start_set.csv`
- `results/gate1_minimum_start_set_per_event.csv`
- `results/gate1_final_adaptive_t0.csv`
- `results/gate1_h0_small_start_ablation.csv`
- `results/gate1_h0_coverage_curve.csv`

and the corresponding analysis scripts in
`validation/bounds_convergence/`.

---

##### 21. Gate-2 files

Important Gate-2 files include

- `data/gate2_h0_anchor_manifest_extreme100.csv`
- `results/gate2_h1_dryrun_counts.csv`
- `results/gate2_start_ablation_per_event.csv`
- `results/gate2_start_ablation_summary.csv`
- `analyze_gate2_start_ablation.py`
- `build_gate2_h0_anchor_manifest.py`

Runtime fit directories under `~/Downloads/...` are validation working
directories and are not the canonical repository record.

The important derived results must therefore be stored as repository
CSVs and documented here.

---

#### NEXT STEP

##### 22. Immediate next validation task

Before changing the final production pipeline, investigate whether the
18-fit H0 strategy can be replaced by a cheaper **adaptive sequential
strategy**.

The first proposed diagnostic is to determine whether the spread among
the first few H0 minima,

\[
\Delta_{\rm spread}
=
\chi^2_{\rm second\ best}
-
\chi^2_{\rm best},
\]

or another quantity available from the initial fits can predict which
events remain more than 0.1 above the Gate-1 oracle.

No conclusion about such a trigger has yet been established.

Do not remove or reduce the current 18-fit H0 validation strategy until
that analysis is complete.

---

##### 23. Reproducibility note

The current validation is intentionally truth-assisted because it is a
controlled simulation study.

This must be stated explicitly in any later scientific description.

The final production fitter used for this simulation does not need to
behave like a blind fitting pipeline for real observational data, but
the use of truth information must remain transparent.

### Adaptive H0 start-strategy analysis — working log

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/ADAPTIVE_H0_ANALYSIS.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/bounds_convergence/`. Added 2026-09-14.*

#### Adaptive H0 start-strategy analysis — working log

**Status:** IN PROGRESS
**Started from checkpoint:** commit `9796d97`, tag
`validation-gates-1-2-2026-09-14`
**Relation to `VALIDATION_STATUS_2026-09-14.md`:** that document is the
historical Gate-1/Gate-2 checkpoint and is **not** edited retroactively
by this analysis. This document is the canonical, evolving record of
the H0 adaptive-strategy investigation that the checkpoint's §22
("Immediate next validation task") calls for. When a stage of this
analysis closes, its conclusion will be folded back into
`VALIDATION_STATUS_2026-09-14.md` or into a new, explicitly dated
checkpoint — never by silently rewriting the 2026-09-14 text.

This file must let another person or agent, with no access to prior
conversation, understand what was tried, what worked, what was
rejected and why, and what to do next.

---

##### 0. Inherited state (from checkpoint `9796d97`)

###### 0.1 What is validated

- Shared H0/H1 nuisance domain `production_candidate`:
  `u0=[-10,10]`, `tE=[0.1,500000] d`, `rho=[1e-7,10]`,
  `piEN,piEE=[-40,40]` for H1.
- Data-driven `t0` base interval with an adaptive `0.25*Tobs` rescue
  triggered when the winning H0 solution has an active `t0` bound
  (triggered once in `extreme100`, catalog row `36103`).
- H0 has strong optimizer-basin structure: 1-3 fixed starts are not
  reliable; the fixed 18-strategy plan `gate1_final18` (3 `physical`,
  6 `log_te`, 8 `log_rho`, 1 `log_te_rho`) reproduces the 52-fit
  4-coordinate oracle with `N(delta_chi2>0.1)=0` on `extreme100`
  (max delta approx `0.02714`).
- H1 controlled-simulation multistart (`truth`, `H0_NESTED_piE_0`,
  `truth_half_piE`, `truth_mirror_u0_piEN`, `old_final_reseed`)
  reproduces its own 5-start oracle with `N(delta_chi2>0.1)=0` on
  `extreme100`; 4 starts already lose 4 events (`35101`, `81449`,
  `579071`, `579320`), all requiring `truth`.
- Nestedness: the exact H0 solution must be inserted explicitly as an
  H1 candidate (`H0_NESTED_piE_0`), not assumed recoverable by TRF.

###### 0.2 What is explicitly NOT yet validated

- Whether an **adaptive/sequential** H0 strategy can replace the fixed
  18-fit plan at substantially lower mean cost while preserving
  `N(delta_chi2>0.1)=0` on `extreme100`.
- Whether any observable available during a real run (no oracle)
  reliably predicts that the current H0 minimum is still wrong.
- Whether the 18-strategy execution *order* used by `gate1_final18` is
  a good order for a sequential policy — it was selected as a
  fixed-cardinality **set-cover** solution, not to minimize the
  expected cost of a sequential stopping rule. **This must not be
  assumed.**
- Any H1 rescue beyond the current 5-start physical-coordinate plan.
- Empirical LRT threshold calibration (deliberately deferred until the
  fitter is frozen).

###### 0.3 Ground rule for this analysis

Every predictor, trigger, or policy studied here must be computable
from information available during a real run. The 52-fit and 5-fit
oracles are used **only** offline, to compute
`delta_chi2 = chi2_policy - chi2_oracle` for evaluating a candidate
policy after the fact. No oracle-derived quantity may be used as a
policy feature. This separation is tracked explicitly in every
experiment entry below (§ "Information allowed in production").

###### 0.4 Clarification: `gate1_final18_rescue_t0margin0.25` is a diagnostic run, not the validated production policy

`gate1_final18_rescue_t0margin0.25` (one of the three `source` values
aggregated in Experiment 0) contains 18 H0 fits for **all 100**
`extreme100` events at `t0_margin_factor=0.25`. This is a **global
diagnostic run**, executed to have the rescue-domain result available
for every event for validation purposes.

It does **not** represent what the validated production policy
actually does. The validated policy (checkpoint `9796d97`, §6) is:

1. run `gate1_final18` with `t0_margin_factor=0` (the base interval)
   for the event;
2. take the winner of that **full 18-fit** run;
3. only if that winner has an active `t0` bound, rerun the **same
   event** with `t0_margin_factor=0.25`;
4. keep the better of the two results.

In `extreme100` this condition was true for exactly one event,
`catalog_row=36103` (confirmed again in Experiment 0, §7: the
`gate1_final18_base_t0margin0` winner-level `t0_active_rate` is
`0.0100 = 1/100`, and it is row `36103`; for `gate1_oracle_52` the
same single-event result additionally matches the pre-existing,
independently computed `gate1_oracle_active_bounds.csv` on that one
count — see §7 for the exact scope of that comparison). The pipeline
therefore reruns 1/100 events at margin 0.25, not 100/100.

**Consequence for Phase A/B:** any policy that decides to fire the
`t0`-margin rescue based on the winner of a **partial** run (i.e.
after `k<18` starts, before the full `gate1_final18` plan has been
executed) is a genuinely new adaptive rule that has not been
validated and must not be presented as already covered by the
checkpoint's t0-rescue result. The checkpoint only validates
triggering the rescue from the **full-18-fit** winner. Testing an
earlier trigger point is an explicit, separate hypothesis for Phase
A/B to evaluate offline (against the oracle, never in production
without that offline evidence).

###### 0.4b `optimizer_success` in this dataset

`optimizer_success` is `True` for 100% of rows across all three
`source` values in `extreme100` (Experiment 0, §7). This means it has
**no discriminative power on this development sample** and is
excluded from the Phase A predictor list for that reason. This is
purely a statement about `extreme100`, not a statement about the
signal's general usefulness: `optimizer_success=False` must continue
to be treated as a failure/rescue condition in the fitter and in any
independent validation sample (Gate 3) or production run, where it
may occur even though it never did here.

###### 0.5 Explicitly out of scope for this analysis (do not modify)

- `validation/bounds_audit/run_bounds_audit_refit_core.py`
- `validation/bounds_audit/run_bounds_audit_refit.py`
- `run_lsstmonts_catalog_hidden_parallax.py`
- `production_candidate` bounds
- The H1 controlled-5 start plan
- LRT threshold calibration

Any future proposal to change one of these must first be written up
in this document (change, evidence, before/after behaviour) and
agreed before code is touched.

---

##### 1. Experiment log

###### Experiment 0 — Build and audit the per-start Gate-1 diagnostics table

**1. Question**

Is there a single, unambiguous, per-start table of H0 optimizer
diagnostics (chi2, status, optimizer success/optimality/active bounds)
for the three relevant Gate-1 runs, with a strategy key that is
provably stable **across events**, so that it can be used as the raw
input for the sequential/adaptive analysis without silently mixing
runs that are not scientifically equivalent? In particular: can a
canonical `strategy_id` be constructed for the 52-fit oracle so that
`(mode, strategy_id)` identifies one of the 52 strategies consistently
for every event, given that the raw `label` text is known to embed
per-event numeric values for some starts?

**2. Motivation**

The adaptive-strategy analysis (Phase A/B, below) needs per-start
optimizer diagnostics that are not present in the existing
`gate1_all_start_fits.csv` (which only carries `chi2`, the
already-matched oracle chi2, and their delta). It also must not treat
the 52-fit oracle, the base `gate1_final18` run, and its `t0`-rescue
rerun as three interchangeable "strategies" — they are three distinct
runs with different start-plans and, for the rescue run, a different
`t0` domain.

**3. Inputs**

- `aggregate_gate1_oracle_diagnostics.py` (pre-existing in the working
  tree at the start of this session, authored to support exactly this
  need; verified and documented here, not rewritten).
- Local per-event `all_refits.csv` files under three root families on
  this machine (paths recorded inside the script's `ROOTS` dict):
  - `~/Downloads/hidden_parallax/production_validation/gate1_coordinates`
    (the 4x13 = 52-strategy oracle, `HIDDEN_PARALLAX_H0_START_PLAN=all`)
  - `~/Downloads/hidden_parallax/production_validation/gate1B_final18_t0base`
    (`gate1_final18` plan, `HIDDEN_PARALLAX_T0_MARGIN_FACTOR=0`)
  - `~/Downloads/hidden_parallax/production_validation/gate1B_final18`
    (`gate1_final18` plan, `HIDDEN_PARALLAX_T0_MARGIN_FACTOR=0.25`,
    i.e. the adaptive t0-rescue rerun)
- New audit script written in this session:
  `audit_gate1_oracle_diagnostics.py`.

**4. Method**

`aggregate_gate1_oracle_diagnostics.py` reads every event's
`all_refits.csv` under each root/mode, in on-disk row order (the
execution order of that call), and:

- tags each row with `source` (one of the three run names above),
  `root`, `h0_start_plan`, `t0_margin_factor`, `mode`, `catalog_row`;
- assigns `start_slot = 1..N` as the row's position within that
  specific `(source, mode, catalog_row)` call — **not** a property of
  the fitter itself, purely an on-disk ordering label, retained as
  provenance only;
- assigns a canonical `strategy_id`:
  - for `gate1_final18` sources: `strategy_id = label` (already
    event-independent by construction — see §7 below);
  - for `gate1_oracle_52` (`h0_start_plan="all"`): `strategy_id` is
    reconstructed from `start_slot` via a fixed 13-entry lookup table
    (`GATE1_ORACLE_52_SLOT_STRATEGY_ID`) transcribed directly from
    the start-construction loop in `run_bounds_audit_refit_core.py`
    (`h0_anchor_vectors` = `[("old_H0", ...), ("truth", ...)]`
    crossed with `unique_rhos([v[3], truth_rho, *RHO_GRID])`, lines
    2436-2492, with `RHO_GRID = [1e-6,1e-4,1e-2,1e-1,1.0]` at
    lines 1489-1495), giving:

    | slot | strategy_id | meaning |
    |---:|---|---|
    | 1 | `old_H0/rho_from_old_H0` | anchor=old_H0, rho=that anchor's own rho |
    | 2 | `old_H0/truth_rho` | anchor=old_H0, rho=this event's truth rho |
    | 3-7 | `old_H0/1e-06` ... `old_H0/1` | anchor=old_H0, rho=fixed grid value |
    | 8 | `truth/truth_rho` | anchor=truth, rho=that anchor's own (=truth) rho |
    | 9-13 | `truth/1e-06` ... `truth/1` | anchor=truth, rho=fixed grid value |

    This mapping is guarded, not assumed: it is applied only when a
    `(mode, catalog_row)` call has exactly 13 rows, and raises a
    `RuntimeError` naming the offending event/mode otherwise (a
    `unique_rhos()` dedup could in principle collapse a slot for some
    event and shift the positional mapping — this guard exists so
    such a case fails loudly instead of being silently mislabeled).
  - keeps a fixed column subset (see schema, §2 below) plus a
    wall-clock time table keyed by `(source, mode, catalog_row)`.

It performs no fitting; it is a pure re-aggregation of already-computed
local results into two repository-tracked CSVs. Root directories are
resolvable via `--root SOURCE=PATH` (repeatable) or
`GATE1_DIAG_ROOT_<SOURCE_UPPER>` environment variables, instead of
only via in-file edits to `ROOTS`.

`audit_gate1_oracle_diagnostics.py` then computes, purely from that
aggregated table, per `source`:

- row and event counts;
- number of distinct `(mode, label)` pairs **and** number of distinct
  `(mode, strategy_id)` pairs, compared against the expected plan
  size (52 for `gate1_oracle_52`, 18 for each `gate1_final18` source);
- whether every `(mode, strategy_id)` pair covers all events in its
  source (no event silently missing a strategy);
- whether `(mode, start_slot) -> label` is a function (single label
  per slot) across all 100 events, checked by literally grouping on
  `(source, mode, start_slot)` and counting distinct labels observed
  — not assumed;
- duplicate `(mode, catalog_row, start_slot)` / `(mode, catalog_row,
  label)` / `(mode, catalog_row, strategy_id)` keys, and
  `(mode, catalog_row)` combinations whose row count is short of,
  over, or entirely missing relative to the expected count for that
  source;
- `optimizer_success` rate and `optimizer_active_mask` component-wise
  active-bound rate (t0, u0, tE, rho), parsed from the stringified
  4-vector scipy writes, reported **separately** as:
  - `per_fit_*` — over every individual H0 start;
  - `winner_*` — over only the per-`(source, catalog_row)`
    minimum-chi2 row, i.e. one row per event (this is the winner
    *within that source's own starts*, not the cross-source oracle).

`audit_gate1_oracle_diagnostics.py` additionally runs a **hard**
integrity check (`audit_integrity`), per source, that RAISES
`RuntimeError` (not merely prints) on any violation of:
- `hypothesis` is `"H0"` for every row;
- `status` is `"success"` for every row counted as usable, and
  `chi2`/`t0`/`u0`/`tE`/`rho` are finite (`np.isfinite`) on every
  `status=="success"` row;
- `h0_start_plan` equals the source's own declared plan
  (`"all"` for `gate1_oracle_52`, `"gate1_final18"` for both
  `gate1_final18` sources) for every row;
- `t0_margin_factor` equals the source's own declared value
  (`0.0`, `0.0`, `0.25` respectively) for every row, to floating-point
  tolerance;
- the set of `catalog_row` values for that source is exactly the
  100-event `extreme100` reference set read from
  `data/extreme100_refit_manifest.csv` (no extra events, none
  missing).

This check was manually verified to actually raise (not silently
pass) by re-running it in this session against three deliberately
corrupted copies of the table (one bad `t0_margin_factor` value, one
event dropped from `gate1_final18_base_t0margin0`, one `NaN` `chi2`
on a `status=="success"` row) — each raised the expected
`RuntimeError` naming the violation; the unmodified table raises
nothing.

**5. Information allowed in production**

This is a data-integrity audit, not a policy. `gate1_oracle_diagnostics.csv`
itself contains only per-start fields that a real run already produces
(`status, chi2, t0,u0,tE,rho, optimizer_success, optimizer_optimality,
optimizer_active_mask`), plus run-identifying metadata
(`source, root, h0_start_plan, t0_margin_factor, mode, catalog_row,
start_slot, label, strategy_id`) that describes *which validation run*
a row came from and *which canonical strategy* it corresponds to —
this metadata is a property of the offline experiment design and of
the fitter's own start-construction code, not of the online fit
result, and must not be treated as a fit feature. `strategy_id` in
particular is derived only from which anchor/rho rule a given slot
uses (visible before the fit runs), never from any fit's outcome. The
table does **not** contain any oracle chi2 column; oracle comparison
happens only in downstream analysis scripts that explicitly join
against `gate1_all_start_fits.csv` / `gate1B_final18_per_event.csv`
(pre-existing checkpoint results, which already store the 52-fit
oracle winner per event).

**6. Metrics**

Structural/audit metrics only (see method above); no `delta_chi2`,
no cost/coverage metrics at this stage.

**7. Result**

Re-ran `aggregate_gate1_oracle_diagnostics.py` fresh in this session
(all three local root families still present on this machine):
`missing files: 0`, `row-count mismatches: 0`, `8800` fit rows,
`1200` call rows written, `strategy_id` column added without error
(the 13-row guard in `_gate1_oracle_52_strategy_id` never fired,
i.e. every `gate1_oracle_52` (mode, catalog_row) call had exactly the
assumed 13 rows) — confirming the repo-tracked
`gate1_oracle_diagnostics.csv` matches its declared local sources.

`audit_gate1_oracle_diagnostics.py` output (full text also
reproducible by re-running the script; summary CSVs listed in §2).

**Hard integrity check result — all three sources passed with zero
violations** (`audit_integrity`, part of the same script run):

| source | hypothesis | status | n_nonfinite (chi2/t0/u0/tE/rho) | h0_start_plan mismatches | t0_margin_factor mismatches | catalog_row set vs. reference |
|---|---|---|---|---:|---:|---|
| `gate1_oracle_52` | `['H0']` | `{success: 5200}` | 0/0/0/0/0 | 0 | 0 | exact match (100/100, 0 extra, 0 missing) |
| `gate1_final18_base_t0margin0` | `['H0']` | `{success: 1800}` | 0/0/0/0/0 | 0 | 0 | exact match (100/100, 0 extra, 0 missing) |
| `gate1_final18_rescue_t0margin0.25` | `['H0']` | `{success: 1800}` | 0/0/0/0/0 | 0 | 0 | exact match (100/100, 0 extra, 0 missing) |

Structural/strategy counts (same run):

| source | n_rows | n_events | n (mode,label) | n (mode,strategy_id) | strategy_id covers all events? | start_slot→label constant? | duplicates | short/over/absent (mode,row) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `gate1_oracle_52` | 5200 | 100 | 1184 | **52** (expected 52, OK) | YES — 52/52 | **NO** — 40/52 constant | 0 | 0/0/0 |
| `gate1_final18_base_t0margin0` | 1800 | 100 | 18 | **18** (expected 18, OK) | YES — 18/18 | YES — 18/18 | 0 | 0/0/0 |
| `gate1_final18_rescue_t0margin0.25` | 1800 | 100 | 18 | **18** (expected 18, OK) | YES — 18/18 | YES — 18/18 | 0 | 0/0/0 |

No duplicate `(mode, catalog_row, start_slot)` / `(mode, catalog_row,
label)` / `(mode, catalog_row, strategy_id)` keys in any source; every
`(mode, catalog_row)` cell has exactly the expected number of rows.
`strategy_id` gives `gate1_oracle_52` exactly the 52 expected
canonical strategies, each covering all 100 events — the raw
1184-label count is now understood and superseded, not treated as the
true strategy count.

Root cause of the `gate1_oracle_52` **label** instability (checked
directly, not inferred; this motivated building `strategy_id` rather
than trusting label): for every mode, exactly 3 of the 13 slots embed
a per-event numeric rho — slot 1 (`old_H0/rho_from_old_H0`), slot 2
(`old_H0/truth_rho`), and slot 8 (`truth/truth_rho`). These three
slots' *rule* is constant across events, but the resulting numeric
rho differs per event, so the raw label (e.g.
`old_H0_rho_1.0001e-07`) differs too, while `strategy_id` (e.g.
`old_H0/rho_from_old_H0`) does not. The other 10/13 slots per mode use
a fixed rho grid value and were already label-stable; `strategy_id`
is a distinct string spelling for those too (`old_H0/1e-06` vs. raw
label `old_H0_rho_1e-06`) but encodes the same strategy.

Component-wise active-bound rate (of the 4-parameter H0 mask,
`t0,u0,tE,rho`), reported both ways as required:

| source | per_fit t0/u0/tE/rho | winner t0/u0/tE/rho | winner success rate |
|---|---|---|---:|
| `gate1_oracle_52` | 0.0013 / 0.0000 / 0.0000 / 0.0650 | **0.0100 / 0.0000 / 0.0000 / 0.0000** | 1.0000 |
| `gate1_final18_base_t0margin0` | 0.0028 / 0.0000 / 0.0000 / 0.0194 | **0.0100 / 0.0000 / 0.0000 / 0.0000** | 1.0000 |
| `gate1_final18_rescue_t0margin0.25` | 0.0000 / 0.0000 / 0.0000 / 0.0233 | **0.0000 / 0.0000 / 0.0000 / 0.0000** | 1.0000 |

`results/gate1_oracle_active_bounds.csv` is the pre-existing,
independently computed winner-level active-bound audit for the
`gate1_oracle_52` winners only (built earlier by
`analyze_gate1_oracle_active_bounds.py`). This session's new
`winner_t0_active_rate = 0.0100 = 1/100` for `gate1_oracle_52`
reproduces that file's `t0_active` sum on the single point actually
compared: both identify the same one event, `catalog_row=36103`, as
the only `gate1_oracle_52` winner with an active `t0` bound. This is
a match on that specific count/event, not a full-table comparison of
every column or every event between the two files — no broader
row-by-row equivalence between `gate1_oracle_active_bounds.csv` and
the new audit output was checked. Separately (not a cross-check
against that pre-existing file, which only covers `gate1_oracle_52`),
the new audit finds the same event, `catalog_row=36103`, as the sole
`t0`-active winner for `gate1_final18_base_t0margin0` too — consistent
with, and using the same underlying data as, the checkpoint's
statement (§6) that row `36103` was the only `extreme100` event
requiring the t0 rescue.

`optimizer_success` is `True` for 100% of rows and 100% of winners in
all three sources — see §0.4b: excluded as a Phase A predictor for
lack of variation on this development sample, but this is **not** a
recommendation to drop the check in production or in an independent
sample.

**8. Interpretation**

- The three `source` values are not interchangeable "strategies" of
  one bigger multistart pool: `gate1_oracle_52` is a different,
  4x-larger, `t0_margin_factor=0` plan; the two `gate1_final18` runs
  share the same 18-strategy plan but differ only in `t0_margin_factor`
  (0 vs 0.25), and `gate1_final18_rescue_t0margin0.25` is a **global
  diagnostic run**, not a claim that production reruns all 100 events
  at margin 0.25 — see §0.4 for the exact validated policy (only
  `catalog_row=36103` is actually rescued).
- `(mode, strategy_id)` is the canonical semantic strategy key,
  proven stable **within and across all 100 events**, for all three
  sources (52/18/18 pairs, full coverage). It should be used in place
  of raw `label` for any cross-event grouping or matching in Phase
  A/B, because it expresses the semantics (anchor + rho rule)
  directly and does not implicitly rely on a fixed execution order
  being preserved.
- Precise three-way distinction (corrected from an earlier overly
  broad statement in this document that called `start_slot` "unsafe"
  for 3/13 slots — that conflated `start_slot` with raw `label`):
  - **raw `label`** is event-dependent, hence NOT a valid cross-event
    key, for exactly 3/13 slots per mode of `gate1_oracle_52` (the
    slots whose rho rule embeds a per-event numeric value: slots 1,
    2, 8 — see §7). It is fully stable for the other 10/13 slots and
    for all 18 slots of both `gate1_final18` sources.
  - **`start_slot`** IS a stable positional key for all 13/13 slots
    per mode of `gate1_oracle_52`, *given* the verified invariant
    that every `gate1_oracle_52` (mode, catalog_row) call produced
    exactly 13 rows in the fixed construction order (checked, not
    assumed — see §7 and the guard in
    `_gate1_oracle_52_strategy_id`). Under that invariant,
    `(mode, start_slot) -> (mode, strategy_id)` is constant across
    all 52 cases, including the 3 slots where raw `label` is not.
    `start_slot` is likewise stable for both `gate1_final18` sources.
  - **`strategy_id`** remains the preferred canonical key for Phase
    A/B regardless, because it is semantically self-describing and
    does not depend on an implicit ordering guarantee holding for
    every future run (a new run where `unique_rhos()` happens to
    collapse a slot for some event would silently break a
    `start_slot`-based join, while `strategy_id` is computed with an
    explicit guard that fails loudly instead — see
    `_gate1_oracle_52_strategy_id`).
- `optimizer_success` must be excluded as a standalone Phase A trigger
  feature (no variation on `extreme100`), but is retained as a
  pipeline sanity check to be exercised again on the Gate-3
  independent sample and in production.
- **Per-fit vs. winner active-bound rates tell different stories, and
  must not be conflated.** The per-fit `rho_active_rate` of 6.5%
  (`gate1_oracle_52`) / 2-2.3% (`gate1_final18` sources) reflects that
  some individual *exploratory* starts land on the rho bound; the
  winner-level `rho_active_rate` is **0.0000** in all three sources —
  no event's actually-selected H0 solution sits on a rho bound. This
  is exactly the distinction the checkpoint's separate active-bounds
  audit (`gate1_oracle_active_bounds.csv`) already captured for
  `gate1_oracle_52` winners, now reproduced independently and
  extended to the two `gate1_final18` sources. A high per-fit
  active-bound rate is therefore diagnostic of individual starts
  probing near a boundary, not evidence that the current `rho` domain
  is insufficient at the winner level; it does not by itself justify
  widening `rho` bounds (which remains out of scope, §0.5). `t0` is
  the only component with a nonzero winner-level active rate
  (`0.0100`, i.e. row `36103`), and it is already handled by the
  validated, full-18-fit-winner-triggered rescue.

**9. Decision**

**ACCEPTED** as the input table for Experiment/Phase A. Acceptance
rests on two independent results: (a) the hard integrity check passed
with zero violations for all three sources (hypothesis, status,
finiteness, `h0_start_plan`, `t0_margin_factor`, and the exact
100-event `catalog_row` set), so the table's basic contents are
trustworthy; and (b) the caveats below are treated as binding
constraints on how the table may be joined and grouped: use
`(source, mode, strategy_id)` as the strategy key (not raw `label`;
`start_slot` is also valid within `gate1_oracle_52`, per §8, but
`strategy_id` remains preferred); never pool `source` values as
equivalent strategies; treat `gate1_final18_rescue_t0margin0.25`
strictly as the diagnostic all-events rescue-domain run, not the
production policy itself.

**10. Consequence**

- Phase A's sequential-execution simulation must be built from the two
  `gate1_final18` sources specifically (`t0_margin0` as the base
  sequence, `t0_margin0.25` only for the one event where the existing,
  full-18-fit-winner-triggered t0-rescue is validated to apply), using
  `(mode, strategy_id)` in the plan's own fixed order — not from
  `gate1_oracle_52`.
- `gate1_oracle_52` remains reserved for two roles only: (a) the
  offline oracle chi2 per event (already available via
  `gate1_all_start_fits.csv` / `gate1B_final18_per_event.csv`), and
  (b) in Phase B, a candidate pool of additional
  `(mode, strategy_id)` strategies to test in a redesigned
  sequence/order.
- `optimizer_success` is dropped from the candidate-predictor list for
  Phase A (documented here so it is not re-tested from scratch later)
  but is NOT removed as a pipeline-level check going forward (§0.4b).
- `optimizer_active_mask` is retained as a Phase A candidate, but any
  trigger built on it must be evaluated, and reported, separately at
  the per-fit level and at the running-winner level, since they
  disagree sharply here (rho: 6.5% per-fit vs. 0% winner).
- Any Phase A/B proposal to trigger the `t0`-margin rescue from a
  **partial** (`k<18`) winner is explicitly flagged as a new,
  not-yet-validated policy (§0.4), to be evaluated against the oracle
  like any other candidate trigger — never presented as inheriting the
  checkpoint's existing t0-rescue validation.

**11. Next step**

Experiment A1 (Phase A), to be run as a **DIAGNOSTIC BASELINE** (its
purpose is to understand which observables predict
`delta_chi2_vs_oracle > 0.1`, not to propose a production sequence):
simulate the sequential execution of `gate1_final18` in its current
per-mode `(mode, strategy_id)` order (`gate1_final18_base_t0margin0`,
falling back to `gate1_final18_rescue_t0margin0.25` only for row
`36103`, per the validated full-winner t0 rule — see §0.4), and
compute, after each step, `Delta_spread`, running best-chi2
trajectory, cross-mode agreement in `(t0,u0,tE,rho)`, and
`optimizer_active_mask`-derived flags (kept separate from any
winner-level-only reasoning), then measure
`P(delta_chi2_vs_oracle > 0.1 | predictor)` empirically, without
presupposing the sign or threshold of any predictor, and without
presupposing that `gate1_final18`'s current order is a good order for
a sequential policy (that redesign is explicitly deferred to Phase
B, which may draw on all 52 `gate1_oracle_52` `(mode, strategy_id)`
candidates).

---

###### Experiment A1 — Sequential H0 stopping diagnostics (DIAGNOSTIC BASELINE)

**Status: DIAGNOSTIC BASELINE.** This experiment characterizes
predictors; it does not propose or freeze any production stopping
rule or rescue trigger. No conclusion here authorizes reducing the
18-fit `gate1_final18` plan.

**1. Question**

Using only observables available from a sequential run of
`gate1_final18`'s own fixed 18-start plan, which predictors,
computed after each partial step k=1..18, are associated with the
running-best H0 solution still being more than 0.1 above the Gate-1
oracle? Separately: does operationalizing the checkpoint's validated
t0-rescue rule directly from the full-18-fit winner's own
`optimizer_active_mask` (rather than from a hardcoded event id)
correctly reproduce the checkpoint's result that only one
`extreme100` event needed it?

**2. Motivation**

This is the concrete first step toward a cheaper adaptive H0
strategy (checkpoint §22 / this document §0.2): before designing any
trigger, characterize empirically which signals available mid-run
actually correlate with "still wrong", without presupposing the
answer, and without smuggling in any oracle-derived or per-event
hardcoded information.

**3. Inputs**

- `results/gate1_oracle_diagnostics.csv`, sources
  `gate1_final18_base_t0margin0`, `gate1_final18_rescue_t0margin0.25`
  (both from Experiment 0, unmodified) and `gate1_oracle_52` (used
  only for offline labeling — see §5).
- New script:
  `validation/bounds_convergence/analyze_a1_sequential_h0_diagnostics.py`.

**4. Method**

*Sequence order (a stated A1 convention, not a validated production
order):* `gate1_final18` was historically run as four independent
per-mode multistarts, not one interleaved sequence. A1 concatenates
the four modes in the fixed order `physical, log_te, log_rho,
log_te_rho` and, within each mode, uses that mode's own `start_slot`
order — giving a global `sequence_index` 1..18 that is identical for
every event (guaranteed by the Experiment-0 result that
`(mode, start_slot) -> strategy_id` is constant across all 100 events
for this source). This is an explicit, documented choice for A1, not
a claim that this is the best order — Phase B is free to study
others.

*Per-step predictors (k=1..18, using only fits 1..k):* running best
chi2 (`chi2_best_k`), `delta_spread_k = chi2_second_best_k -
chi2_best_k` (undefined at k=1), `n_modes_seen_k`,
`n_modes_agreeing_k` (number of modes whose own best-so-far chi2 is
within 0.1 of the global best-so-far — a cross-coordinate-system
agreement proxy), `steps_since_improvement_k` (how many consecutive
recent steps failed to lower the running best), the winning row's
`optimizer_active_mask` split into `t0/u0/tE/rho_active_k`, its
`optimizer_success_k` / `optimizer_optimality_k`, and best-vs-second-best
parameter differences (`diff_t0_best2nd_k`, `diff_u0_best2nd_k`,
`absdiff_log10_tE_best2nd_k`, `absdiff_log10_rho_best2nd_k`).

*Offline-only labels:* `chi2_oracle_52` (pooled minimum over the
52-fit oracle for that event), `delta_chi2_vs_oracle_k = chi2_best_k
- chi2_oracle_52`, `fail_k = delta_chi2_vs_oracle_k > 0.1`. These are
never inputs to any predictor computation.

*Full-18 policy, rescue operationalized from active_mask:* for each
event, take the winner of all 18 base-plan fits; parse ITS
`optimizer_active_mask`; if and only if its `t0` component is active,
look up that same event's `gate1_final18_rescue_t0margin0.25` 18
fits, take their winner, and set the policy chi2 to the minimum of
the two winners (else the policy chi2 is just the base-18 winner).
Per the explicit instruction for this experiment, **the rescue is
applied only at the full k=18 boundary** — no rescue of any kind is
applied for k<18, even if a partial winner already shows an active
t0 bound; testing an earlier trigger point is explicitly left to
Phase B as a new, separately-evaluated policy.

**5. Information allowed in production**

Per-step predictors use only fields already present in
`gate1_oracle_diagnostics.csv` for fits 1..k of the event's own base
run (chi2, t0/u0/tE/rho, `optimizer_success`, `optimizer_optimality`,
`optimizer_active_mask`, mode) — exactly what a real sequential run
would have on hand after k starts. `catalog_row` is read only to
group rows by event and to join the rescue table; it is never used
as a condition in the rescue rule or in any predictor (in particular,
`catalog_row==36103` never appears as a rule anywhere in the script —
the single rescued event emerges from the active-mask condition, see
§7). `chi2_oracle_52` and everything derived from it
(`delta_chi2_vs_oracle_k`, `fail_k`) are strictly offline-only
evaluation labels.

**Terminology: two distinct reference objects, never call both
"the oracle" unqualified.**

1. **Base-domain oracle, `chi2_oracle_52`.** The pooled minimum over
   the 52-fit oracle, all of it computed at `t0_margin_factor=0`. This
   is the correct and only reference for evaluating the k=1..18 base
   sequence (`delta_chi2_vs_oracle_k`, `fail_k`, the `N(fail_k)` by k
   table), because every one of those base-plan fits also shares
   `t0_margin_factor=0` — comparing like domains to like domains.
2. **Final validated H0 reference (the policy itself, not a wider
   oracle).** The base-18 winner, with the checkpoint's t0 rescue
   applied on top of it when that winner's own `active_mask` shows
   `t0` active (§4, operationalized from `optimizer_active_mask`, not
   from `catalog_row`). This reference can legitimately explore
   `t0_margin_factor=0.25` for the one event it rescues.
   `delta_chi2_vs_oracle_final` therefore compares object 2 (the final
   policy, domain-mixed by construction for the rescued event) against
   object 1 (the base-domain oracle, always `t0_margin_factor=0`). For
   `catalog_row=36103` this is precisely why
   `delta_chi2_vs_oracle_final < 0` is expected and correct, not an
   inconsistency: the final policy is allowed to use a strictly wider
   `t0` domain than `chi2_oracle_52` was ever computed in, for that
   one event. `chi2_oracle_52` is not, and was never intended to be, a
   `t0_margin=0.25` oracle. **Phase B must keep these two references
   separate**: any k=1..18 per-step predictor analysis must compare
   against the base-domain oracle only (object 1); only a genuine
   final-policy comparison (object 2, after any rescue this
   experiment or Phase B applies) may legitimately see negative
   deltas for rescued events.

**6. Metrics**

`N(fail_k)` by k; empirical `P(fail_k | predictor bucket)` per
predictor (pooled over all 1800 `(catalog_row, k)` pairs); the
full-18-policy `N(fail_final)`, max `delta_chi2_vs_oracle_final`, and
the identity/count of rescued events (checked against, not derived
from, the checkpoint's `catalog_row=36103` statement).

**7. Result**

Ran `analyze_a1_sequential_h0_diagnostics.py` (100 events x 18 steps
= 1800 per-step rows).

*Full-18 policy, rescue from active_mask alone:* exactly **1** event
had an active `t0` bound on its base-18 winner —
`catalog_row=36103` — matching the checkpoint's statement (§6 of
`VALIDATION_STATUS_2026-09-14.md`) without that event id ever being
read by the script. After applying the rescue for that one event,
`N(fail_final, delta>0.1) = 0` and `max(delta_chi2_vs_oracle_final) =
0.0271387`, reproducing the checkpoint's Gate-1 result. This does
**not** mean `delta_chi2_vs_oracle_final` is exactly `0` for all 100
events — full distribution, read directly from
`a1_sequential_h0_full18_policy.csv`:

| min | median | max | N(delta>0) | N(delta>1e-6) | N(delta>0.01) | N(delta>0.1) |
|---:|---:|---:|---:|---:|---:|---:|
| -6.586858 | 0.000000 | 0.027139 | 22 | 20 | 5 | **0** |

The minimum is negative (`catalog_row=36103`, the rescued event) by
construction, per the base-domain-oracle vs. final-policy distinction
in §5 above: its `t0_margin=0.25` rescue chi2 is compared against
`chi2_oracle_52`, the **base-domain** (`t0_margin_factor=0`) oracle,
which never explored the wider rescue domain for that event — a
negative delta here reflects the final policy legitimately using a
wider `t0` domain than the base-domain oracle, not an error, and not
evidence that `chi2_oracle_52` is somehow wrong. The 5 events with
`delta_chi2_vs_oracle_final > 0.01` (all still `< 0.1`, so all still
pass the adopted tolerance) are:

| catalog_row | chi2_policy_final | chi2_oracle_52 | delta |
|---:|---:|---:|---:|
| 71949 | 1486.571357 | 1486.554579 | 0.016777 |
| 81185 | 3289.732938 | 3289.722289 | 0.010648 |
| 81449 | 397.352111 | 397.332558 | 0.019553 |
| 557806 | 447.776362 | 447.755102 | 0.021261 |
| 567691 | 324.894979 | 324.867840 | 0.027139 |

The correct summary is therefore **0 events with `delta_chi2 > 0.1`
but `max delta_chi2 ≈ 0.0271387` (not 0)**. The breakdown behind
`N(delta>0)=22`: for the 99 non-rescued events, `chi2_policy_final =
chi2_base18_winner ≥ chi2_oracle_52` by construction (the 18-strategy
plan is a subset of the same-domain 52-strategy oracle), so their
delta is always `≥ 0`; 77 of those 99 match the oracle exactly
(`delta = 0`) and the remaining 22 have small positive delta, up to
`0.027139`, still below the `0.1` tolerance. The 1 rescued event
(`catalog_row=36103`) is the sole negative-delta case (explained
above), giving `100 - 22 = 78` events with `delta ≤ 0` overall
(77 exact ties + 1 negative). "0 failures at the 0.1 tolerance" must
not be read as "delta is 0 for every event".

Separately: `N(fail)` at k=18 **without** any rescue was already 0 —
the t0-active condition triggered the rescue for row 36103 even
though its un-rescued delta was already ≤0.1; the rescue rule is a
conservative boundary-condition trigger, not one calibrated to fire
exactly when `delta_chi2>0.1` would otherwise occur, and the two
criteria are not the same thing.

*`N(fail_k)` by k* (pure running-min over the stated sequence order,
no rescue applied at any k):

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N(fail) | 54 | 38 | 29 | 25 | 24 | 22 | 21 | 18 | 16 | 14 | 13 | 10 | 9 | 8 | 7 | 4 | 1 | 0 |

For context only (not a claim of equivalence: the checkpoint's
coverage curve, §8, is the *best possible* fixed subset of size k
chosen by MILP over the full 52-strategy oracle, while this row is
one specific fixed *prefix* of `gate1_final18`'s own particular
18-of-52 selection and order): checkpoint coverage-curve N(delta>0.1)
at the same k values is `51, 37, 27, 21, 17, 14, 12, 10, 9, 8, 7, 6,
5, 4, 3, 2, 1, 0`. The two tracks are close at every k (this
particular sequence is not badly inefficient), with the MILP-optimal
subset consistently at or below the sequential prefix, as expected
since it is chosen with full hindsight over all 52 strategies rather
than following one fixed plan's order. The single k=17 failure
(`N(fail)=1`) is `catalog_row=578896` — one of the checkpoint's own
named examples of large cross-mode disagreement (§4) — resolved only
by the 18th, single `log_te_rho` start.

*Empirical `P(fail_k | predictor bucket)`, pooled over all 1800
`(catalog_row, k)` rows* (full table in
`results/a1_predictor_vs_failure.csv`):

| predictor | bucket | n_obs | fail_rate |
|---|---|---:|---:|
| `n_modes_agreeing_k` | 1 mode | 1041 | 0.249 |
| `n_modes_agreeing_k` | 2 modes | 470 | 0.072 |
| `n_modes_agreeing_k` | 3 modes | 283 | 0.071 |
| `n_modes_agreeing_k` | 4 modes | 6 | 0.000 |
| `steps_since_improvement_k` | 0 | 306 | 0.366 |
| `steps_since_improvement_k` | 1-2 | 394 | 0.236 |
| `steps_since_improvement_k` | 3-5 | 395 | 0.152 |
| `steps_since_improvement_k` | 6+ | 705 | 0.068 |
| `delta_spread_k` | [0, 0.01] | 776 | 0.075 |
| `delta_spread_k` | (0.01, 0.1] | 331 | 0.109 |
| `delta_spread_k` | (0.1, 1] | 195 | 0.159 |
| `delta_spread_k` | (1, 10] | 152 | 0.178 |
| `delta_spread_k` | (10, 100] | 118 | 0.432 |
| `delta_spread_k` | (100, inf) | 128 | 0.438 |
| `delta_spread_k` | NA (k=1) | 100 | 0.540 |
| `winner_t0_active_k` | 0 | 1782 | 0.175 |
| `winner_t0_active_k` | 1 | 18 | 0.056 |
| `winner_rho_active_k` | 0 (always) | 1800 | 0.174 |
| `winner_optimizer_success_k` | True (always) | 1800 | 0.174 |

**8. Interpretation**

**Overarching methodological warning (applies to every predictor
below, not just `delta_spread_k`): all three of `delta_spread_k`,
`n_modes_agreeing_k`, and `steps_since_improvement_k` are confounded
with `k` itself AND with the fixed, mode-blocked execution order
defined in §4 (`physical`(3) → `log_te`(6) → `log_rho`(8) →
`log_te_rho`(1)).** Because the sequence is not an interleaving of
modes but four contiguous blocks, `n_modes_seen_k` (and therefore
`n_modes_agreeing_k`) can only step from 1→2→3→4 at the fixed block
boundaries `k=4, 10, 18` — it is mechanically impossible to "see" a
second mode before `k=4` under this order, regardless of how the
first mode's fits actually behaved. Likewise `steps_since_improvement_k`
and `delta_spread_k` both trend with `k` simply because more fits have
had a chance to find or confirm the running best. None of the three
pooled associations reported below has been shown to carry
information beyond "how far into this particular fixed order are we,
and which block boundary have we crossed" — this has **not** been
tested at fixed cost, nor under an alternative order or start subset.
A1 is **diagnostic / hypothesis-generating only**; establishing
genuine, order-independent predictive power is explicitly deferred to
Phase B, which must evaluate these (and other) predictors at matched
`k`/cost across alternative orders or start sets before any of them
can be treated as informative in their own right.

- `n_modes_agreeing_k` and `steps_since_improvement_k` show the
  strongest, most monotonic association with failure, in the
  *expected* direction (more independent agreement, or more
  repeated confirmation without improvement, associates with lower
  failure): both are genuine hypotheses worth carrying into Phase B,
  not yet validated triggers, and both are subject to the k/block-order
  confound above. **This is a marginal, pooled association, not a
  per-event rule**: `catalog_row=578896` (the single k=17 failure,
  §7) is a direct counterexample — `n_modes_agreeing_k` stays at
  exactly 1 for all 18 steps (the other discovered modes' own best
  chi2 never comes within 0.1 of the running best), yet the event
  still resolves correctly at k=18, because the single `log_te_rho`
  start lands on a materially better minimum on its first and only
  try, not because multiple coordinate systems converged to
  agreement. A future trigger built on `n_modes_agreeing_k` alone
  would need a fallback for exactly this kind of case.
- `delta_spread_k` also increases with failure rate, but is heavily
  confounded with `k` itself (both shrink as more fits accumulate;
  `NA (k=1)` alone has fail_rate 0.540, matching `N(fail_k=1)=54`
  exactly). Its apparent predictive power in this pooled, marginal
  table has **not** been separated from a pure "more fits done so
  far" effect — this must be checked (e.g. conditioning on k, or a
  multivariate model) before treating `delta_spread_k` as informative
  beyond what `k` alone already tells you. No claim is made here
  about `delta_spread_k` having power independent of `k`.
- `winner_t0_active_k` shows a **lower**, not higher, failure rate
  when active (0.056 vs 0.175) — the opposite of a naive "active
  bound implies bad fit" prior, and consistent with §7's finding that
  the checkpoint's t0-rescue trigger is a conservative
  boundary-condition safeguard rather than a `delta_chi2>0.1`
  predictor. This is exactly the kind of non-presupposed-direction
  result the experiment was designed to surface, and it is a caution
  against using "active bound therefore untrustworthy" as an
  unexamined heuristic for any parameter.
- `winner_rho_active_k` is 0 for every one of the 1800 rows: within
  `gate1_final18_base_t0margin0`'s own running-best solution, `rho`
  is never at a bound at any step — consistent with Experiment 0's
  winner-level finding (§7-§8) and reinforcing that the per-fit rho
  active rate (individual exploratory starts) is not informative
  about the winner.
- `winner_optimizer_success_k` is constant `True`; it carries no
  information in this dataset (consistent with Experiment 0, §0.4b)
  and is not a usable Phase-A predictor here either, for the same
  reason: no variation to learn from on `extreme100`.
- Operationalizing the t0-rescue rule purely from the k=18 winner's
  own `active_mask` reproduced the checkpoint's single-event result
  (`catalog_row=36103`) without reading any event id — this is a
  successful reproducibility check on the *existing validated* rule,
  not a new result about adaptivity.

**9. Decision**

**DIAGNOSTIC ONLY / hypothesis-generating.** No predictor here is
accepted, rejected, or frozen as a trigger, and none of them —
including `n_modes_agreeing_k` and `steps_since_improvement_k` — has
demonstrated predictive power independent of `k` and the fixed
mode-blocked order (§8's overarching warning). `n_modes_agreeing_k`
and `steps_since_improvement_k` are the most promising *candidates*
to carry into Phase B precisely because of this experiment; they are
not validated triggers. `delta_spread_k` additionally needs
deconfounding from `k` before its apparent signal can be trusted at
all; `winner_t0_active_k` (at partial k) and
`winner_optimizer_success_k` are not usable as early-stopping signals
on this evidence. The full-18 active-mask-triggered rescue rule is
CONFIRMED to reproduce the checkpoint's validated result (§7,
including the base-domain-oracle-vs-final-policy distinction in §5)
and is safe to keep exactly as specified (applied only at k=18).

**10. Consequence**

- No change to the current 18-fit `gate1_final18` production-candidate
  plan. It remains the validated baseline.
- Phase B must treat `n_modes_agreeing_k` and
  `steps_since_improvement_k` as candidate predictors ONLY, and must
  test whether either carries predictive power independent of `k` and
  of this particular mode-blocked order — e.g. by evaluating them at
  fixed `k`/cost under a different order or a different start subset,
  or with an explicit multivariate model that includes `k` (and, for
  `n_modes_agreeing_k`, block position) as a control variable — before
  either is treated as informative on its own. The same applies, more
  strongly, to `delta_spread_k`, which must additionally be
  deconfounded from `k` before its apparent signal can be trusted at
  all. None of these three may be reused as-is from this pooled
  marginal table as evidence of standalone predictive value.
- Any proposal to fire the t0 rescue (or any new rescue) before k=18
  must be written up and evaluated against the oracle as an
  explicitly new policy — this experiment deliberately did not do
  that, per instruction.
- Phase B evaluation must keep the two references from §5 separate:
  compare candidate sequential policies' intermediate steps against
  the base-domain oracle (`chi2_oracle_52`), and only compare a
  policy's final, possibly-rescued result against a like-for-like
  final reference — never mix the two under one unqualified "oracle".

**11. Next step**

Phase B: design candidate sequential policies (start order,
stopping rule, rescue conditions) using `n_modes_agreeing_k` and
`steps_since_improvement_k` as candidate hypotheses to test — not
pre-validated triggers — explicitly checking for the k/block-order
confound identified in §8 (e.g. by testing them at matched cost under
an alternative order or start subset drawn from the 52-strategy
pool), deconfound `delta_spread_k` from `k` before deciding whether to
include it, evaluate candidates against the base-domain 52-fit oracle
for intermediate steps and against the final validated H0 reference
for policy-level results (§5 terminology), with the full metric set
requested (mean/percentile `N_fits`, `N(delta>0.1/1/10)`, max delta,
false/missed-rescue rate), and only then compare cost/robustness
against the fixed 18-fit baseline.

---

###### Experiment B1 — Fixed-budget base sets and fixed-cost predictors (DIAGNOSTIC / CANDIDATE GENERATION)

**Status: DIAGNOSTIC / CANDIDATE GENERATION**, with one component
(`diff_u0_signed`, and the always-zero-variance `winner_u0/tE/rho_active`
predictors) **REJECTED** as fixed-cost predictors on the evidence
below. This experiment does not select, tune, or freeze any
stopping/rescue policy. `extreme100` remains the development sample;
nothing here is claimed to generalize without Gate 3.

**1. Question**

At a fixed H0 fit budget `k` (k=2..6), (a) which small sets of the 52
canonical `(mode, strategy_id)` strategies come closest to the
base-domain oracle, across the full severity profile
(`N(delta>0.1)`, `N(delta>1)`, `N(delta>10)`, `max delta`) rather than
`N(delta>0.1)` alone; and (b) holding that budget (and, per candidate,
its exact composition) fixed, do observables computable only from
that budget's own fits carry information about whether the resulting
event is still `>0.1` from the base-domain oracle — beyond what
Experiment A1 already showed is confounded with `k` and with A1's
particular mode-blocked order?

**2. Motivation**

Direct continuation of the Phase-B mandate (§0.2, Experiment A1 §9):
before any adaptive/sequential policy can be designed (Phase B2), we
need (a) a small pool of genuinely competitive fixed-size candidate
sets — not assumed to be `gate1_final18`'s own prefixes — and (b)
predictors whose apparent power survives being evaluated at constant
cost, since A1 explicitly could not separate predictor signal from
"how many fits have we done" for its own sequential design.

**3. Inputs**

- `results/gate1_oracle_diagnostics.csv`, `source=="gate1_oracle_52"`
  (Experiment 0's canonical, integrity-checked table; not modified).
- `results/gate1_h0_coverage_curve.csv` (pre-existing exact-MILP
  maximum-coverage-at-0.1 result, k=1..18, used only as an
  independent cross-check — not re-derived, not blindly trusted
  either).
- New scripts:
  `validation/bounds_convergence/analyze_b1_fixed_budget_base_sets.py`
  and
  `validation/bounds_convergence/analyze_b1_fixed_cost_predictors.py`.

**4. Method**

*B1a — fixed-budget base-set search.* For each `k` in `{2,3,4,5,6}`,
**full exhaustive** enumeration of every `C(52,k)` subset (no MILP, no
heuristic, no early stopping, for any `k` studied — see script
docstring for the two-pass vectorized implementation that keeps this
cheap even at `C(52,6)=20,358,520`; measured wall time on this
machine: pass 1 (primary objective only) 22.3s at k=6, pass 2 (full
metrics on the top 300 candidates) 2.9s at k=6, well under a second
for k≤5). Candidates are ranked **lexicographically**, exactly per
the requested correction: primary `N(delta>0.1)` (minimize), then
among primary-tied subsets, secondary `N(delta>1)`, tertiary
`N(delta>10)`, quaternary `max delta`, quinary summed positive excess
— never calling the primary-only winner "the best set" unqualified.
Per `k`, the script saves every exactly lexicographic-tied-optimal
subset plus up to 5 additional near-optimal subsets that introduce a
mode-composition signature (e.g. `{physical:2}` vs
`{log_rho:1, physical:1}`) not already saved, so that predictor
stability can be checked across different compositions, not just at
one arbitrary optimal point (§7-§8).

Selecting these fixed sets from `chi2_oracle_52` is a **design-time,
offline** choice (§5) — legitimate under the same logic already
established for `gate1_final18` itself.

*B1b — fixed-cost predictors.* For every saved `(k, candidate_rank)`
set and every event, using ONLY that candidate's own `k` fits for
that event: `chi2_best`, `chi2_second_best`, `delta_spread`, `chi2`
dispersion (`std`, `range`) among the `k` fits, `n_modes_in_set`,
`n_modes_agreeing` (modes whose own best-within-set chi2 is within
0.1 of the overall best-within-set chi2 — same definition as A1's
`n_modes_agreeing_k`, now evaluated on a fixed unordered set instead
of an incrementally-revealed sequence), the winning row's
`optimizer_active_mask` (split into t0/u0/tE/rho active),
`optimizer_optimality`, `optimizer_success`, and best-vs-second-best
parameter agreement using **physically-motivated, degeneracy-aware**
diagnostics per the explicit correction — not raw differences alone:
`diff_abs_u0 = ||u0_best|-|u0_2nd||` (insensitive to the `u0 -> -u0`
mirror degeneracy) alongside the raw signed `diff_u0_signed`;
`abs_log_ratio_tE = |log(tE_best/tE_2nd)|` and
`abs_log_ratio_rho = |log(rho_best/rho_2nd)|` (log-ratio, since `tE`
and `rho` are strictly positive and span orders of magnitude);
`diff_t0_raw` and `diff_t0_norm_by_tE = diff_t0_raw / tE_best`
(t0 offsets are only meaningful relative to the event's own
timescale). `steps_since_improvement` is explicitly **not** computed
here — B1's sets are evaluated as unordered batches, and this
predictor requires an execution order that only Phase B2 will define.

For every predictor, safe (`delta<=0.1`) vs unsafe (`delta>0.1`)
distributions are compared **within one fixed `(k, candidate_rank)`**
— never pooled across `k` the way A1's marginal tables were. Bucketed
predictors (integer/binary) get a frequency table
(`n_obs, n_safe, n_unsafe, unsafe_rate`); continuous predictors get
group means/medians plus a rank-based separation score
(`auc_unsafe_gt_safe`, the Mann-Whitney probability that a random
unsafe-event value exceeds a random safe-event value; `0.5` = no
separation). `N_safe`/`N_unsafe` are reported on every single row of
`b1_predictor_vs_failure_fixed_k.csv`, per instruction — no bare rate
without its denominators. No threshold is fit or proposed anywhere in
this step.

**5. Information allowed in production**

Every B1b predictor is a function only of the `k` fits belonging to
one fixed, pre-chosen candidate set, for one event — exactly what a
production run using that fixed set would have on hand (no
`catalog_row`-based branching, no oracle access at decision time).
`chi2_oracle_52` is read only to build the offline `safe`/`unsafe`
label. Choosing WHICH fixed set of `k` strategies to use at all
(B1a) is a design-time decision made once, offline, on the
development sample — it is not a per-event runtime decision and does
not leak the oracle into any simulated production choice. This
remains `extreme100` development-set analysis throughout; nothing
here is validated for generalization.

**6. Metrics**

B1a: `N(delta>0.1/1/10)`, `max delta`, summed/mean positive excess,
per candidate; agreement with the pre-existing MILP coverage curve at
the primary objective. B1b: `N_safe`, `N_unsafe`, unsafe-rate per
bucket, and `auc_unsafe_gt_safe` for continuous predictors, per fixed
`(k, candidate_rank)`; residual-failing-event counts and per-strategy
rescue rates from the rescue matrix.

**7. Results**

*B1a.* Every `k`'s lexicographic-optimal primary value (`N(delta>0.1)`)
**exactly matched** the pre-existing `gate1_h0_coverage_curve.csv`
MILP result (37, 27, 21, 17, 14 for k=2..6) — this exhaustive,
independently-implemented search agrees exactly with the earlier,
differently-computed MILP on every `k` tested.

| k | lex-optimal set (mode/strategy_id) | N(>0.1) | N(>1) | N(>10) | max delta | range across the 6 saved candidates (N(>0.1)) |
|---|---|---:|---:|---:|---:|---|
| 2 | physical/truth/0.1 + physical/truth/1 | 37 | 24 | 14 | 24836.8 | 37–46 |
| 3 | log_rho/truth/1 + physical/old_H0/1 + physical/truth/0.1 | 27 | 18 | 7 | 11777.6 | 27–31 |
| 4 | log_rho/truth/0.1 + log_rho/truth/1 + physical/old_H0/1 + physical/truth/0.1 | 21 | 14 | 5 | 969.6 | 21–24 |
| 5 | + log_te/truth/0.01 (5-strategy set) | 17 | 10 | 3 | 969.6 | 17–19 |
| 6 | + log_te/old_H0/truth_rho (6-strategy set) | 14 | 9 | 4 | 969.6 | 14–16 |

(Full sets, all 30 saved candidates with exact strategy lists and
severity metrics: `results/b1_fixed_budget_candidate_sets.csv`.) The
5 alternative compositions saved per `k` are close but strictly worse
on the primary objective (e.g. k=4: 21 vs 22–24) — no alternative
composition ties the lexicographic optimum at any `k` here, but they
remain useful as a composition-diversity contrast set for B1b (below).

Residual-failing-event counts under the lexicographic-optimal
candidates equal their `N(delta>0.1)` exactly (e.g. 21/100 events for
k=4), confirming `b1_residual_failing_events.csv` is internally
consistent with `b1_fixed_budget_candidate_sets.csv`.

That every one of those 21 residual events can be rescued by adding
*some* single strategy from the remaining 48 is **not itself an
empirical finding** — it follows directly from the definition of
`chi2_oracle_52` as the pooled minimum over all 52 strategies: if a
21-of-52 result differs from that pooled minimum, the strategy (or
strategies) achieving the minimum necessarily lies outside the
21-set and, added back in, necessarily reproduces it. The informative
result from `b1_rescue_matrix.csv` (`results/b1_rescue_strategy_summary.csv`
for the per-strategy counts) is the **distribution** of that
rescuability, not its mere existence: for k=4's optimal set, **no
single additional strategy rescues more than 4/21≈19%** of the 21
residual events (top two: `log_te/truth/1` and `log_te/truth/0.01`,
each rescuing 4/21) — i.e. the 21 residual events do not cluster
around one dominant fix; different events need different additional
strategies. This is what tells us a single fixed fallback strategy is
unlikely to be a competitive rescue design, and it is the direct
input B2 needs to design a rescue SET (covering the full spread of
residual events) rather than one fallback fit — the coverage
distribution itself, in `b1_rescue_strategy_summary.csv`, is what B2
should consult, not just this one summary statistic.

*B1b — predictors at fixed k, for the lexicographic-optimal candidate
of each k* (full table, all 6 candidates x 5 k values:
`results/b1_predictor_vs_failure_fixed_k.csv`):

| predictor | AUC(unsafe>safe), k=2..6 | direction |
|---|---|---|
| `abs_log_ratio_tE` | 0.591, 0.751, 0.778, 0.734, 0.762 | consistently >0.5; the most promising and comparatively stable candidate here |
| `delta_spread` | 0.627, 0.730, 0.725, 0.669, 0.746 | consistently >0.5; moderate and comparatively stable |
| `abs_log_ratio_rho` | 0.526, 0.711, 0.703, 0.681, 0.689 | >0.5 for k≥3, weak at k=2 |
| `diff_t0_raw` | 0.580, 0.704, 0.708, 0.687, 0.710 | consistently >0.5, moderate |
| `diff_t0_norm_by_tE` | 0.591, 0.655, 0.638, 0.594, 0.623 | consistently >0.5, weaker |
| `chi2_std_among_set` | 0.627, 0.595, 0.540, 0.523, 0.590 | weak, fading toward k=5 |
| `chi2_range_among_set` | 0.627, 0.599, 0.545, 0.527, 0.586 | weak, fading toward k=5 |
| `diff_abs_u0` | 0.531, 0.609, 0.600, 0.616, 0.614 | weak but consistently >0.5 |
| `winner_optimizer_optimality` | 0.616, 0.527, 0.561, 0.544, 0.644 | unstable, no consistent direction |
| `diff_u0_signed` | 0.387, 0.511, 0.512, 0.525, 0.368 | **no signal / not consistently >0.5** |

**Statistical caution on the AUC values above**: `n_unsafe` shrinks
from 37 (k=2) to 14 (k=6), so every AUC at higher `k` is estimated
from a small sample and carries a correspondingly wide uncertainty;
none of these AUC values should be read as a precise, stable estimate
of separation power, only as a same-direction, order-of-magnitude
signal across `k`. No predictor here is described as "strong" for
this reason — see §9 for the qualified language used in the decision.

Bucketed `n_modes_agreeing` (lexicographic-optimal candidate): unsafe
rate drops sharply with more agreeing modes at every k — e.g. k=4:
30.5% (1 mode) → 7.3% (2 modes); k=6: 20.0% (1) → 17.9% (2) → **0.0%**
(3, n=27). `winner_t0_active`: only 1/100 events per `k` (always the
same structural rarity as Experiment 0/A1), and that one event is
always safe — too sparse to conclude anything, consistent with A1's
counter-intuitive finding. `winner_u0_active`, `winner_tE_active`,
`winner_rho_active`: **zero variance** across all 3000
`(k, candidate_rank, event)` rows — the winner never sits on those
bounds regardless of which fixed set is used. `winner_optimizer_success`:
constant `True` throughout, as in every prior experiment.

*Composition-dependence check* (per instruction, point 3): comparing
`abs_log_ratio_tE` and `delta_spread` AUC across all 6 candidates at
k=4 shows both stay in a fairly narrow band (0.68–0.78 and 0.67–0.75
respectively) regardless of composition — comparatively stable, not
described here as "robust" given the small-sample caution above.
`n_modes_agreeing`, by contrast, is **not** stable
across compositions at k=4: candidate 1 (optimal) shows a clean
monotonic drop (30.5%→7.3%), candidate 3 is much weaker
(23.8%→18.8%), and candidate 4 actually **reverses** at its
3-mode-agreement bucket (22.4%→21.1%→40.0%, though that last bucket
has only n=5 — likely noise, but not demonstrated to be noise here).

**8. Interpretation**

- `abs_log_ratio_tE` and `delta_spread` are the most promising /
  moderate and comparatively stable fixed-cost predictor candidates
  identified so far — not "strong predictors": their separation is
  not an artifact of `k` (by construction, `k` is fixed within each
  comparison) and is reasonably stable across different set
  compositions at a given `k`, which is a methodologically cleaner
  result than A1's pooled, k-confounded association for
  `delta_spread`, but the AUC values themselves are small-sample
  estimates (§7) and B1 remains DIAGNOSTIC / CANDIDATE GENERATION —
  no trigger is validated here.
- `n_modes_agreeing` (bucketed) shows the sharpest unsafe-rate
  contrast of any predictor tested, but its stability across
  different compositions of the same `k` is NOT established here —
  it works cleanly for some sets and only weakly, or with a reversal
  in a small bucket, for others. This must not be read as a validated
  trigger; it needs testing across more/different compositions in
  B2 before being trusted the way `abs_log_ratio_tE`/`delta_spread`
  currently can be.
- `diff_u0_signed` (AUC clustering around/below 0.5, including two
  values `<0.5`) shows **no usable signal**, while the
  degeneracy-aware `diff_abs_u0` shows a weak but consistently `>0.5`
  signal — direct empirical confirmation that the raw signed
  difference was the wrong quantity to use, exactly the failure mode
  the instruction anticipated.
- `winner_u0_active`, `winner_tE_active`, `winner_rho_active` carry
  zero information (no variance) at any tested `k` or composition —
  consistent with, and now extended from, Experiment 0/A1's
  winner-level finding that these bounds are essentially never active
  for the winning H0 solution in `extreme100`.
- `winner_optimizer_success` remains constant `True` in every
  experiment run so far on `extreme100` (Experiment 0, A1, B1) — it
  is not a usable development-sample predictor, but per §0.4b it must
  remain a pipeline sanity check for Gate 3 / production, where it
  may actually vary.
- The rescue-matrix **distribution** (no single strategy rescues more
  than ~19% of a candidate's residual events, not merely "some
  strategy always exists" — which is definitional, see §7) is an
  important input for B2 design: a fixed small base set plus a single
  fixed fallback strategy is unlikely to be competitive; B2 will
  likely need either a small rescue SET or an event-conditional choice
  among rescue candidates, driven by an actually-validated predictor
  (not yet available at that confidence level here).

**9. Decision**

**DIAGNOSTIC / CANDIDATE GENERATION** for the base-set search (B1a)
and for `abs_log_ratio_tE`, `delta_spread`, `abs_log_ratio_rho`,
`diff_t0_raw`, `diff_t0_norm_by_tE`, `diff_abs_u0`, and bucketed
`n_modes_agreeing` (all show `>0.5` separation at fixed cost, none
validated as a threshold or trigger). **REJECTED** as fixed-cost
predictors: `diff_u0_signed` (no consistent signal; superseded by
`diff_abs_u0`), `winner_u0_active`/`winner_tE_active`/`winner_rho_active`
(zero variance), and `winner_optimizer_success` (zero variance on
this development sample; retained only as a pipeline sanity check,
not a predictor). `winner_optimizer_optimality` and
`chi2_std/range_among_set` are **INCONCLUSIVE** — weak and
k-unstable, not clearly usable but not cleanly rejected either.

**10. Consequence**

- B2 should prioritize `abs_log_ratio_tE` and `delta_spread` as the
  leading fixed-cost trigger candidates, given their AUC stability
  across both `k` and composition.
- B2 may still consider `n_modes_agreeing` but must test its
  stability more broadly (more compositions, and eventually the
  independent Gate-3 sample) before relying on it alone.
- B2's rescue-set design must account for the finding that no single
  additional strategy rescues most residual events under a small base
  set — `results/b1_rescue_matrix.csv` /
  `results/b1_rescue_strategy_summary.csv` are the direct input for
  choosing a rescue SET (or an event-conditional rescue choice) rather
  than one fixed fallback strategy.
- `diff_u0_signed` should be dropped from further predictor
  candidate lists; `diff_abs_u0` may replace it if a u0-based
  predictor is wanted at all (it is currently weak either way).
- No change to `gate1_final18` or any production/fitter code. This
  remains entirely offline, development-set (`extreme100`) evidence.

**11. Next step**

Phase B2: design candidate sequential/adaptive policies that combine
a small fixed base set (from `b1_fixed_budget_candidate_sets.csv`, k
in the 4–6 range looks most promising given its severity profile) with
a stopping/rescue decision built on `abs_log_ratio_tE` and/or
`delta_spread` (and, cautiously, `n_modes_agreeing`), plus the
existing validated full-set-winner t0 rescue rule (§0.4, unchanged),
and a rescue set informed by `b1_rescue_strategy_summary.csv` for
whichever events remain hard. Every B2 policy must be evaluated with
the full metric set already specified (mean/percentile `N_fits`,
`N(delta>0.1/1/10)`, max delta, false/missed-rescue rate) against the
base-domain oracle for intermediate steps and the final validated H0
reference for policy-level results (§5 terminology from Experiment
A1), and no threshold may be selected by looking only at the mean.

---

###### Experiment B1c — Simulation-aware event difficulty (DIAGNOSTIC / CANDIDATE GENERATION)

**Status: DIAGNOSTIC / CANDIDATE GENERATION**, with an explicit
**REJECTED** finding for one specific claim (pre-H0 simulation
features alone, or combined with B1's fit diagnostics, as a useful
exploratory classifier at N=100 — see §9). `extreme100` remains the
development sample; nothing here authorizes a production policy or
Phase B2 design decision by itself.

**1. Question**

Do truth/simulation properties and generated-light-curve properties —
all available in memory after simulating an event and *before* any H0
fit runs — predict (a) whether Experiment B1's small fixed H0 base
sets already reach the base-domain oracle within 0.1, (b) which
coordinate-mode family of additional strategy would rescue the event
if not, and (c) whether this "pre-H0" information adds anything beyond
what Experiment B1's own fixed-cost fit diagnostics already show once
the small base set has actually been run?

**2. Motivation**

This project optimizes a Monte Carlo simulation pipeline for parallax
detectability, not a fitter for real survey data. In that setting,
truth and generated-data properties are not "leakage" in the
production-relevant sense — the outcome we must never use as a
feature is the exhaustive/oracle result itself (§0.3, reaffirmed
below). If simulation-aware information can cheaply route an event to
an appropriate H0 strategy *before* spending any fits, that is a
genuinely different, and potentially much cheaper, kind of adaptive
policy than the fit-sequential ideas from Experiment A1/B1.

**3. Inputs**

- Local, not repository-tracked (same class of dependency as the
  Gate-1 raw fit directories already used by
  `aggregate_gate1_oracle_diagnostics.py`): per-event `Event_*.h5`
  (generated light curves, one group per band with `time, mag,
  err_mag, flux, err_flux, photometry_keep, ...`) and
  `true_rr_manual_*.parquet` (truth + simulation/survey metadata),
  under
  `~/Downloads/hidden_parallax/hidden_parallax_refit_test/artifacts/extreme100/<catalog_row>/...`
  (configurable via `--root` / `B1C_ARTIFACTS_ROOT`). Verified present
  for all 100 `extreme100` events (0 missing, 0 extra) before use.
- `validation/bounds_convergence/data/extreme100_refit_manifest.csv`
  (canonical truth `u0/tE/rho/piEN/piEE` — the same values the fitter
  itself uses as its "truth" anchor).
- `results/b1_predictors_per_event.csv`, `b1_fixed_budget_candidate_sets.csv`,
  `b1_rescue_matrix.csv` (Experiment B1, unmodified) — read only to
  build offline labels and, for Phase F scenario B/C, B1's own
  fixed-cost fit diagnostics.
- New script:
  `validation/bounds_convergence/analyze_b1c_simulation_difficulty.py`.

**4. Method**

*Leakage boundary, traced from code, not assumed.* Read
`validation/bounds_audit/run_bounds_audit_refit_core.py`'s
`load_case()` (loads the H5 via `load_h5_lightcurves()`, lines
1540-1606, and the truth parquet) and its `DATA-DRIVEN t0 BOUND` block
(lines ~2091-2168): `Tobs` is computed from `meta["curves"]`
*before* any H0 bounds/starts/optimizer setup, and `meta["curves"]` is
passed to the fit call (lines ~2246-2264) **unmodified** — no
additional filtering between load and fit. This is direct, in-repo
evidence that Tobs, Ndata, per-band counts, sampling and
photometric-precision quantities derived from the same arrays are
genuinely pre-H0, not merely plausible-sounding proxies.

*`Ndata_H0_input` — resolved, not assumed.* Defined as
`Σ_band len(meta["curves"][band])`, i.e. exactly
`load_h5_lightcurves`'s own filter
(`photometry_keep & isfinite(t,mag,err_mag) & err_mag>0`), replicated
read-only in the new script (not imported from core, to keep this
script fully decoupled from any production code path). Verified
against the truth parquet's `fit_n_points_total` for **all 100/100
events: exact match, 0 mismatches** (audit output, §7) — resolving the
earlier open question: `n_data_true` is a *different*, occasionally
diverging quantity from an earlier/external simulation stage (not
traceable further, since it originates outside this repository) and
is **not** used as a sampling feature anywhere in this experiment.

*Feature set — core vs. exploratory, deliberately small given N=100*
(see module docstring for exact derivations):
- **Core truth/geometry (5):** `log10_tE_true, log10_rho_true,
  abs_u0_true, abs_u0_over_rho (= abs_u0_true/rho_true, not the
  signed ratio), piE_true`.
- **Core sampling (9), computed from the H5, per-band first and then
  aggregated (never concatenating interleaved-band timestamps):**
  `Tobs_over_tE, Ndata_H0_input, n_filters_H0, frac_within_0p5_tE,
  frac_within_1_tE, frac_within_2_tE, pre_post_imbalance,
  median_cadence_across_bands` (median of each band's own median
  cadence), `max_gap_within_1tE_across_bands` (max of each band's own
  max gap inside `±tE_true`).
- **Core photometry (2):** `median_err_mag` (photometric precision,
  median-of-per-band-medians), `median_abs_flux_over_err_flux`
  (`|flux|/err_flux` per point, median-of-per-band-medians — an
  explicit **flux-precision proxy, not a microlensing-signal or
  parallax-detection S/N**, and not called "S/N" anywhere in outputs).
- **Core brightness/blending (4):** `brightest_source_mag,
  median_source_mag_visible, min_source_fraction_visible,
  median_source_fraction_visible`, all aggregated only over bands
  actually present in that event's H5 (not the parquet's static
  6-band columns, several of which are `NaN` per event).
- **Exploratory (10, kept in `b1c_event_features.csv` but not fed to
  Phase D/F models):** `lens_mass_msun, D_L, D_S, mu_rel, thetaE_mas,
  source_radius_rsun_catalog, l_deg, b_deg, piEN_true, piEE_true`.
- **Raw audit columns** (also in `b1c_event_features.csv`, to let the
  derivations above be independently reproduced/verified):
  `t0_true, tE_true, rho_true, u0_true, piEN_true, piEE_true,
  Tobs_global, Ndata_<band>` (7 bands), `fit_n_points_total_parquet`,
  `ndata_h0_input_matches_fit_n_points_total`, `ndata_mismatch_abs`.
- `delta_chi2_catalog` remains **excluded** (§7 of the prior planning
  turn): its provenance relative to this repo's own H0 input is
  unresolved (it may or may not require an auxiliary fit upstream),
  so it is not treated as a free pre-H0 quantity here.

*Labels (offline only, never features):* `unsafe_k{4,5,6}` and
`delta_vs_oracle_k{4,5,6}` read directly from
`b1_predictors_per_event.csv` (`candidate_rank==1`, i.e. each k's own
lexicographic-optimal candidate from Experiment B1 — reused, not
recomputed). `min_candidate_budget_reaching_tol` = smallest
k∈{2,3,4,5,6} whose **own independently-optimized** candidate already
has `delta<=0.1` for that event; **the k=2..6 candidates are not
nested**, so this characterizes B1's specific candidate policies, not
an intrinsic "minimum starts truly required" property of the event.
Rescue-family labels (`rescued_by_{physical,log_te,log_rho,log_te_rho}`,
`n_rescuing_strategies_<mode>`, `n_rescuing_modes`) are multilabel, built
from `b1_rescue_matrix.csv` at `k=4, candidate_rank=1`, grouping
`remaining_strategy` by its `mode` — no forced single "preferred
rescue" class.

*Analysis order, exactly as specified:* Phase A (build + hard-audit
the event table) → Phase B (univariate association of every feature
vs. `unsafe_k{4,5,6}`: AUC, medians/quartiles, `n_safe`/`n_unsafe`
always shown; Spearman rho of the feature vs. continuous
`delta_vs_oracle_k`) → Phase C (the same table's rows for the 6
declared scientific-risk variables — `tE_true, piE_true, rho_true,
abs_u0_true`, brightness, blending — examined explicitly, regardless
of whether they turn out predictive) → Phase D (logistic regression +
shallow decision tree only, repeated stratified CV, ROC AUC / PR AUC,
class sizes and fold-to-fold variability reported; no random
forest/boosting used, since nothing in the descriptive phases
justified adding non-interpretable models) → Phase E (rescue-family
associations, `INCONCLUSIVE` when a mode's rescued/not-rescued class
has `<3` residual events) → Phase F (three feature scenarios — A:
core pre-H0 only, B: B1's fixed-cost fit diagnostics only, C:
combined — compared via the same CV machinery as Phase D; these rows
live inside `b1c_difficulty_models_cv.csv`, tagged by
`feature_scenario`, rather than a separate combined-models file, since
a separate file would duplicate the same table with no new
information).

**5. Information allowed in "simulation-aware" policy design**

Every core/exploratory feature is a function only of the truth
parquet and the H5 light curve for that event — available before any
H0 fit, per the traced leakage boundary (§4). `catalog_row` is used
only to join tables, never as a feature or as a special-case
condition. `chi2_oracle_52` and everything derived from it
(`unsafe_k*, delta_vs_oracle_k*, min_candidate_budget_reaching_tol`,
rescue-family labels) are read **only** to build offline evaluation
labels in Phase A's label-loading step — Phase A's feature-building
step (`build_event_features`) never touches them. B1's fixed-cost fit
diagnostics (Phase F scenario B/C) are explicitly **not** pre-H0 —
they require the small base set to have already run — and are kept in
a separate, clearly-labeled block, never merged into the "core"
feature set silently.

**6. Metrics**

Phase A: row/uniqueness counts, `Ndata_H0_input` vs.
`fit_n_points_total` match rate, per-feature missingness. Phase
B/C: `n_safe`, `n_unsafe`, medians, IQR, `auc_unsafe_gt_safe`
(Mann-Whitney), Spearman rho/p vs. continuous delta. Phase D/F: ROC
AUC, PR AUC (mean ± std over repeated-CV folds), class sizes, number
of fold evaluations. Phase E: `n_rescued`, `n_not_rescued`, medians,
AUC, explicit `INCONCLUSIVE` marking.

**7. Results**

*Phase A audit* (`analyze_b1c_simulation_difficulty.py` run in this
session): 100/100 rows, 100/100 distinct `catalog_row`, no
duplicates. **`Ndata_H0_input` matched `fit_n_points_total` for
100/100 events, 0 mismatches** — the H5-derived definition is not
just consistent with the parquet's own recorded fit-input count in
the 4 events spot-checked during planning, it holds for the entire
sample. No missing/non-finite values in any core or exploratory
feature for any event.

*Label cross-check:* `unsafe_k4/k5/k6` counts from this table (21,
17, 14) reproduce Experiment B1's own `N(delta>0.1)` for the k=4/5/6
lexicographic-optimal candidates exactly — confirms the label-loading
path is wired correctly. `min_candidate_budget_reaching_tol`: 63
events already safe at k=2, 13 more first safe at k=3, 5 at k=4, 4 at
k=5, 4 at k=6, and **11/100 events are not reached by any of the five
independently-optimized k=2..6 candidates** (consistent with
non-nestedness — a larger k's own candidate is not guaranteed to be a
superset of a smaller k's).

*Phase B/C — univariate, k=4* (full table, all k and all features:
`results/b1c_feature_vs_difficulty.csv`): every single feature's
`auc_unsafe_gt_safe` falls in **0.42-0.63** — i.e. no feature shows
anything beyond weak separation on its own. The largest: `piEN_true`
(exploratory) 0.629, `abs_u0_true` (core, scientific-risk) 0.596,
`max_gap_within_1tE_across_bands` 0.574, `frac_within_1_tE` 0.565.
`median_source_fraction_visible` is **constant at 1.0 for all 100
events** (Spearman/AUC undefined, `NaN`) — this simulated catalog has
essentially no blending at the median-band level; `min_source_fraction_visible`
is not constant but is saturated at 1.0 for 75% of events (weak signal,
AUC 0.458, i.e. not even in the expected direction).

*Phase C — scientific-risk stratification* (mandatory regardless of
predictive value): of the 6 declared risk variables, `piE_true`,
`log10_tE_true`, `log10_rho_true`, and `median_source_mag_visible`
(brightness) are all within AUC≈0.48-0.58 at every k — **no strong
concentration of `unsafe` events detected in high-piE, long-tE,
small-rho, or bright-source regions within `extreme100`.**
`abs_u0_true` shows a consistent, mild/moderate signal across all
three k (AUC 0.596-0.619; unsafe events have larger median
`|u0_true|` — e.g. k=4: 0.744 unsafe vs. 0.460 safe) — flagged to
monitor, not alarming at this AUC. **Blending
(`median_source_fraction_visible`) cannot be assessed at all: it is
constant at 1.0 for all 100 events, and `min_source_fraction_visible`
is saturated at 1.0 for 75/100 — `extreme100` simply does not contain
the strongly-blended regime this risk check would need to be
informative.** This is a statement about the development sample's
coverage, not a (positive or negative) finding about blending itself.

*CV pipeline audit (before trusting Phase D/F's ROC AUC<0.5 cells).*
Verified explicitly in this session, on the actual fitted objects
(not by inspection alone):
- **positive class is `unsafe==True`**: `y = unsafe_k{k}.astype(int)`,
  confirmed `sum(y)` equals the known `unsafe_k{k}` count (e.g. 21 for
  k=4) for every k;
- **the score used is `P(class==1)`**, read via
  `predict_proba(...)[:, positive_col]` with `positive_col` located
  from `model.classes_ == 1` rather than assumed to be column 1 —
  confirmed `classes_ == [0, 1]` for every fitted model, so column 1
  was already correct, but the code no longer assumes it;
- **logistic regression is scaled** (`StandardScaler`), fit on the
  training fold and applied to the test fold, inside the CV loop --
  confirmed in code;
- **imputation was fit on the full dataset before the CV split** in
  the first version of this script -- a genuine leakage bug in
  general, but empirically inert here: `n_nan_total == 0` for every
  one of the 9 (k, scenario) combinations (core, B1-diagnostics, and
  combined feature matrices all have zero missing values for these
  100 events), confirmed by direct inspection and now also printed by
  the script itself. The code was corrected to fit imputation inside
  the training fold regardless, so it cannot become a live leakage
  path if a future re-run (e.g. on a Gate-3 sample) does have missing
  values. Re-running after the fix reproduced **byte-identical**
  `roc_auc_mean`/`pr_auc_mean` values to the pre-fix run for every
  row, confirming the fix changed nothing here;
- no label/score inversion found anywhere in the pipeline.

Per-cell audit printout (prevalence = fraction unsafe = the PR-AUC
random-classifier baseline):

| k | model | scenario | prevalence | roc_auc | pr_auc | pr_auc baseline |
|---|---|---|---:|---:|---:|---:|
| 4 | logistic | A | 0.210 | 0.417 | 0.295 | 0.210 |
| 4 | tree | A | 0.210 | 0.531 | 0.246 | 0.210 |
| 6 | logistic | A | 0.140 | 0.321 | 0.146 | 0.140 |
| 6 | tree | A | 0.140 | 0.441 | 0.172 | 0.140 |

(full 18-row table with every k/model/scenario:
`results/b1c_difficulty_models_cv.csv`, now including explicit
`prevalence_unsafe` and `pr_auc_baseline_prevalence` columns). **The
reported B1c CV metrics were unaffected by the latent
imputation-leakage bug because all evaluated feature matrices
contained zero missing values. After moving imputation inside each
training fold, all ROC-AUC and PR-AUC results were reproduced
exactly. The remaining ROC-AUC < 0.5 cells (worst: 0.321 at k=6,
scenario A, logistic regression) therefore reflect poor out-of-sample
generalization of the tested model/feature set, not score inversion
or CV leakage.**

*Phase D/F — exploratory CV models* (`results/b1c_difficulty_models_cv.csv`,
repeated stratified CV, up to 5-fold x 10 repeats): **scenario A (core pre-H0 features only)
gives ROC AUC 0.32-0.53 across k=4/5/6 and both models — at or below
chance in most cells, including 0.32 (worse than random) for logistic
regression at k=6.** Scenario B (B1's 5 fixed-cost fit diagnostics
only) gives ROC AUC 0.61-0.72, consistent with Experiment B1's own
marginal AUCs. **Scenario C (combined) gives ROC AUC 0.49-0.56 —
worse than scenario B alone at every k**, consistent with adding 14
weak/noisy core features diluting or overfitting relative to B1's
already-moderate 5-feature signal at N=100.

*Phase E — rescue-family associations* (`results/b1c_rescue_family_associations.csv`,
21 residual k=4 events): 60/80 (feature, mode) combinations were
`DIAGNOSTIC`, 20/80 `INCONCLUSIVE` (all involving `log_te_rho`, whose
residual-event count in either class is `<3` for every feature — too
few to say anything). Among `DIAGNOSTIC` rows, the strongest are for
`mode=physical` (only 4/21 residual events rescued by physical,
**very small sample**): `Tobs_over_tE` AUC 0.838 (rescued events have
much larger `Tobs_over_tE`, median 60 vs. 30) and `log10_rho_true`
AUC 0.750. `mode=log_te` (12 rescued / 9 not, better balanced) shows
moderate associations with `median_err_mag` (0.685) and
`abs_u0_over_rho` (0.667). `mode=log_rho` (7/14) shows weaker,
scattered associations (max 0.663).

**8. Interpretation**

- The Ndata/leakage-boundary work (§4, §7) is a clean, fully verified
  methodological result independent of everything else: pre-H0
  sampling features are exactly reconstructible from local artifacts,
  and `Ndata_H0_input` is now unambiguous and repo-code-verified.
- Pre-H0 simulation/truth features, **alone**, do not show useful
  out-of-sample predictive power for `unsafe_k` at N=100 (Phase D
  scenario A). This is a materially different, and more informative,
  result than "no strong univariate signal" (Phase B) — it shows the
  weak marginal associations do not combine into anything usable
  multivariately at this sample size, most likely because 14
  core features chasing 14-21 positive cases overfits badly under CV.
- Combining pre-H0 features with B1's fixed-cost fit diagnostics
  **hurts** performance relative to fit diagnostics alone at this N
  (scenario C < scenario B). This is a genuine, not-hypothesized,
  negative finding: at N=100, a simulation-aware layer does not
  currently earn its complexity on top of what Experiment B1 already
  extracts from a small executed base set.
- The rescue-family results are the most interesting exploratory
  finding (§7), but rest on very small samples (as few as 4 rescued
  events for `physical`) — real signal is plausible (e.g. `physical`-mode
  rescues concentrating in large-`Tobs_over_tE`, large-`rho_true`
  events is physically not unreasonable) but cannot be distinguished
  from noise at this N. `log_te_rho` cannot be assessed at all here.
- The scientific-risk stratification (§7, Phase C) is reassuring: no
  strong evidence that this line of computational optimization would
  concentrate errors in the high-piE / long-tE / small-rho regime that
  matters most for the detectability science question. The one caveat
  (`abs_u0_true`, moderate) should be re-examined once/if a
  simulation-aware policy is ever designed, not ignored.

**9. Decision**

**DIAGNOSTIC / CANDIDATE GENERATION** overall. Specifically:
- Phase A event table: **ACCEPTED** as a reproducible, audited
  artifact (100/100 rows, 0 duplicates, 0 Ndata mismatches, full
  feature coverage).
- Pre-H0 features as a **standalone** difficulty classifier at N=100:
  **REJECTED** (Phase D scenario A, ROC AUC at/below chance across
  k=4/5/6/both models tested) — this is a claim about *this*
  exploratory attempt at *this* sample size, not a claim that no
  pre-H0 signal can ever exist.
- Pre-H0 features **combined** with B1's fit diagnostics at N=100:
  **REJECTED** (scenario C consistently worse than scenario B alone).
- B1's fixed-cost fit diagnostics, reproduced here as scenario B:
  status unchanged from Experiment B1 (DIAGNOSTIC / CANDIDATE
  GENERATION, `abs_log_ratio_tE`/`delta_spread` the leading
  candidates).
- Rescue-family associations (Phase E): **DIAGNOSTIC / CANDIDATE
  GENERATION**. The single strongest cell (`physical` mode x
  `Tobs_over_tE`, AUC≈0.838) is specifically tagged **CANDIDATE
  HYPOTHESIS — NOT VALIDATED**: it comes from only 4 rescued events
  and is the best of 60 inspected (feature x mode) `DIAGNOSTIC`
  cells, so it is exactly the kind of result likely to look stronger
  than it is. `log_te_rho` is **INCONCLUSIVE** throughout (too few
  residual events rescued by it in either class, for every feature).
- Scientific-risk stratification (Phase C): **ACCEPTED as a risk
  read** for `extreme100` on `piE_true, tE_true, rho_true,` and
  brightness — no strong concentration detected. `abs_u0_true`:
  **mild/moderate concentration, monitor.** Blending: **INCONCLUSIVE
  / NOT ASSESSABLE** — `extreme100` has essentially no variation in
  `source_fraction` (constant 1.0 at the median, saturated at 1.0 for
  75/100 at the minimum), so this check has no power to detect a
  blending-driven risk even if one existed; it is not evidence that
  none exists.

**10. Consequence**

- **B2 should use B1's fixed-cost fit diagnostics
  (`abs_log_ratio_tE`, `delta_spread`) as its primary evidence for
  adaptive routing.** B1c does not justify adding a standalone
  pre-H0 simulation-aware classifier at N=100: the tested core
  feature block, evaluated on its own (scenario A) or added en bloc
  to B1's diagnostics (scenario C), did not improve on B1's own
  diagnostic model and degraded CV performance at N=100 (scenario C <
  scenario B at every k tested). This is a statement about the
  specific feature block and models tested here, at this sample size
  — it does not claim that no individual pre-H0 simulation feature
  could add value under a different design, a different feature
  selection, or a larger sample; that has not been tested, and this
  experiment deliberately does not re-search `extreme100` for a
  better-performing subset (that would be retuning on the development
  set, not evidence).
- The `physical`-mode rescue association (`Tobs_over_tE` AUC≈0.838,
  `log10_rho_true` AUC≈0.750) is a **CANDIDATE HYPOTHESIS — NOT
  VALIDATED**, not a rule: it rests on only 4 rescued events out of 21
  residual events, and it is the strongest result among many
  (feature x mode) combinations inspected (60 `DIAGNOSTIC` cells in
  `b1c_rescue_family_associations.csv`), which is exactly the setting
  where the single best-looking cell is expected to look better than
  it is. **B2 must not adopt it automatically as a tie-breaker or
  routing rule from this result alone** — it may be worth testing
  explicitly in B2 as one candidate among others, evaluated against
  the oracle like any other trigger. `log_te_rho` remains
  **INCONCLUSIVE** (too few residual events rescued by it to assess
  at all).
- No production, core-fitter, or SLURM changes result from this
  experiment. It remains fully offline, `extreme100` development-set
  evidence.
- This negative result should not be silently dropped if B2 or a
  later Gate 3 sample is examined: a genuinely larger sample (Gate 3's
  200-500 events) may reveal pre-H0 signal that N=100 cannot resolve,
  particularly for the rescue-family question, whose classes are
  currently too small to test at all for `log_te_rho` and barely
  testable for `physical`.

**11. Next step**

Proceed to Phase B2 design using B1's fixed-cost diagnostics as the
primary basis (per Experiment B1's own §11), not a simulation-aware
front-end. If Gate 3's independent sample is later assembled, re-run
this same B1c pipeline on it (same script, `--root` pointed at the new
sample's local artifacts) before deciding whether simulation-aware
routing deserves a second look — do not re-tune B1c's features on
`extreme100` in the meantime.

---

###### Experiment B2 — Minimal conservative H0 adaptive-policy closure (CANDIDATE — FROZEN FOR INDEPENDENT VALIDATION)

**Status: CANDIDATE — FROZEN FOR INDEPENDENT VALIDATION.** A single,
minimal policy is identified that achieves zero false-safe on
`extreme100` with a modest (not large) reduction in mean H0 cost. The
exact policy (§4, §9) is now frozen -- Gate 3 evaluates it as-is, and
does not retune it (see §10 for exactly what "frozen" requires if
Gate 3 finds a failure). The threshold is fit exactly to the hardest
development-set case (§7-§8) and could plausibly fail on new data;
that is precisely what Gate 3 must test.

**Exact frozen policy (full precision; every other occurrence of this
number in this document is rounded for readability):**

```
k = 6
base set = results/b1_fixed_budget_candidate_sets.csv, k=6, candidate_rank=1
predictor = abs_log_ratio_tE  (computed from the k=6 base set's own fits)
rule: if abs_log_ratio_tE >= 0.0004123330728713: complete gate1_final18
                                                  (+ validated t0 rescue
                                                   when triggered)
      else: STOP, report the k=6 base set's own winner
```

This exact triple `(k=6, abs_log_ratio_tE, 0.0004123330728713)` is
pinned in code as `FROZEN_B2_POLICY_*` in
`analyze_b2_h0_policy.py`, with a consistency check
(`assert_frozen_policy_matches_computed_threshold`) that fails loudly
if it ever stops matching a fresh computation from the same inputs,
rather than silently drifting.

**1. Question**

Does a small fixed H0 base set (k=4, 5, or 6, from Experiment B1's
own `candidate_rank==1` sets, not re-optimized) plus a simple
threshold rule on Experiment B1's fixed-cost fit diagnostics
reproduce the validated H0 reference (`gate1_final18` + validated t0
rescue) within `delta_opt<=0.1` for every `extreme100` event, at a
lower mean H0-fit cost than always running the full 18-strategy plan?

**2. Motivation**

Direct continuation of Phase B (Experiment A1 §9, Experiment B1 §11):
this is the first concrete attempt at an actual policy, deliberately
scoped as a single, minimal, conservative iteration so that H0 can be
frozen and the project can move to H1/Gate 3/production without
another open-ended exploratory phase.

**3. Inputs**

- `results/b1_predictors_per_event.csv` (Experiment B1;
  `candidate_rank==1`, k∈{4,5,6} only: `chi2_best`,
  `abs_log_ratio_tE`, `delta_spread`, plus `chi2_std_among_set`,
  `chi2_range_among_set`, `n_modes_agreeing` inspected only as a
  clear-improvement check, not a new search).
- `results/b1_fixed_budget_candidate_sets.csv` (Experiment B1; to
  confirm, not re-derive, that each k's candidate is a subset of
  `gate1_final18`).
- `results/a1_sequential_h0_full18_policy.csv` (Experiment A1;
  `chi2_policy_final` — the validated reference this policy tries to
  reproduce cheaply — and `rescue_applied`, for N_fits accounting).
- New script:
  `validation/bounds_convergence/analyze_b2_h0_policy.py`.

**4. Method**

*Reference, precisely.* `chi2_policy_final` from Experiment A1 — the
`gate1_final18` full-18 winner, with the already-validated t0 rescue
applied when (and only when) that winner's own `active_mask` shows
`t0` active. This is **not** `chi2_oracle_52`; per Experiment A1 §5,
the two references must not be conflated.

*N_fits accounting, verified not assumed.* Confirmed in this session,
programmatically, that every one of the k=4/5/6 `candidate_rank==1`
strategy sets is a **subset** of `gate1_final18`'s own 18 strategies
(`analyze_b2_h0_policy.py:verify_subset_of_final18`, run against the
actual candidate lists — 4/4, 5/5, 6/6 members found in
`gate1_final18`). Therefore a SAFE decision costs `k` fits; an
ESCALATE decision costs `18` fits total (the `k` already spent are
reused, not duplicated), plus `18` more for the one `extreme100`
event whose full-18 winner triggers the t0 rescue (`catalog_row
36103`, per Experiment A1). Because escalation always completes the
exact validated reference procedure, an escalated event's resulting
`delta_opt` is `0` by construction — `N(delta_opt>0.1)` after a
policy is applied equals exactly that policy's `N_false_safe`, with
no additional failure mode from escalation itself.

*Threshold selection (design-time use of the reference, never a
runtime feature).* For each predictor P found positively associated
with risk (`delta_spread`, `abs_log_ratio_tE` — the two mandated
predictors — plus `chi2_std_among_set`, `chi2_range_among_set`,
`n_modes_agreeing`, checked only for a clear improvement), the
minimal zero-false-safe threshold is `t* = min(P over
delta_vs_reference>0.1 events)`, rule "escalate if `P >= t*`". This
is the cheapest single-threshold rule that catches every
development-set risky event; also tested, the simple OR of the two
primary predictors' individual thresholds. No joint/grid optimization
beyond this was performed (per instruction, to keep the rule
auditable and avoid a new open search).

**5. Information allowed in the policy**

Every rule's "escalate" condition is a function only of the k base
fits already run (`abs_log_ratio_tE`, `delta_spread`, etc., all
already validated in Experiment B1 as computable from a fixed
candidate set's own fits). `chi2_policy_final` / `chi2_oracle_52` /
`catalog_row` are used only to (a) select the threshold at design
time and (b) evaluate the resulting policy offline — never inside a
rule's escalate condition.

**6. Metrics**

Per policy: `frac_stopped_at_base`, `frac_escalated`, `n_false_safe`,
`N(delta_opt>0.1/1/10)`, `max_delta_opt`, `mean/p50/p90/max N_fits`,
exact rule text.

**7. Results**

*Verification:* k=4 (4 strategies), k=5 (5), k=6 (6) candidates are
each fully contained in `gate1_final18`'s 18 — confirmed
programmatically, not assumed.

*Threshold search* (`results/b2_policy_threshold_search.csv`): for
**every** predictor tested, at **every** k, the minimal zero-false-safe
threshold is forced down to a near-numerical-floor value by a single
recurring event, **`catalog_row=35927`**: at k=4/5/6 its
`delta_vs_reference` is a constant `0.343` (its winning candidate
strategy does not change as k grows from 4 to 6), while its
`delta_spread` (`0.000676`) and `abs_log_ratio_tE` (`0.000412`) are
10-100x smaller than the next-smallest risky event's — i.e. multiple
strategies in its own candidate set converge to the *same*,
slightly-wrong local minimum, so the fit "looks" fully converged and
confident despite being `0.34` above the reference. Because of this
single case, achieving zero false-safe forces large escalation
fractions for every tested predictor (**thresholds below are rounded
for display**; full precision is in
`results/b2_policy_threshold_search.csv` and, for the frozen k=6
policy specifically, in the exact box above):

| k | predictor | min-risky threshold | n_escalate/100 |
|---|---|---:|---:|
| 4 | `abs_log_ratio_tE` | 0.000412 | 81 |
| 4 | `delta_spread` | 0.000676 | 87 |
| 4 | `chi2_std_among_set` | 0.021 | 99 |
| 4 | `chi2_range_among_set` | 0.055 | 99 |
| 4 | `n_modes_agreeing` | 1 | 100 |
| 6 | `abs_log_ratio_tE` | 0.000412 | 75 |
| 6 | `delta_spread` | 0.000676 | 82 |

`n_modes_agreeing`, `chi2_std_among_set`, `chi2_range_among_set` are
all **worse** than the two mandated predictors (97-100% escalation) —
no clear improvement found among the additionally-inspected B1
diagnostics.

*Policy comparison* (`results/b2_policy_comparison.csv`, full 19-row
table):

| policy | k | rule | frac stopped | mean N_fits | p50/p90/max N_fits | N(delta_opt>0.1) | max delta_opt |
|---|---|---|---:|---:|---|---:|---:|
| fixed baseline | — | always run gate1_final18 (+t0 rescue) | 0.00 | **18.18** | 18/18/36 | 0 | 0 |
| best single, k=4 | 4 | `abs_log_ratio_tE >= 0.000412` | 0.19 | 15.52 | 18/18/36 | 0 | 0.030 |
| best single, k=5 | 5 | `abs_log_ratio_tE >= 0.000412` | 0.20 | 15.58 | 18/18/36 | 0 | 0.030 |
| **best single, k=6** | **6** | **`abs_log_ratio_tE >= 0.000412`** | **0.25** | **15.18** | 18/18/36 | **0** | **0.021** |
| OR rule, k=6 | 6 | `abs_log_ratio_tE>=0.000412 OR delta_spread>=0.000676` | 0.12 | 16.74 | 18/18/36 | 0 | 0.00003 |

The OR rule is **strictly worse** (higher mean N_fits) than
`abs_log_ratio_tE` alone at every k tested — `delta_spread`'s
threshold adds escalations without catching any risky event
`abs_log_ratio_tE` did not already catch. `N(delta_opt>1)` and
`N(delta_opt>10)` are `0` for every policy in the table (full table:
`results/b2_policy_comparison.csv`). Every policy's `p50`/`p90`/`max
N_fits` are unchanged from the fixed baseline (`18`/`18`/`36`) —
escalation dominates the majority of events for every rule tested;
only the mean shifts, and only modestly.

**8. Interpretation**

- The best closeable policy found is **k=6 base set, escalate if
  `abs_log_ratio_tE >= 0.000412`**: mean N_fits `15.18` vs. `18.18`
  fixed — a **16.5% reduction**, not the larger (5-8 mean fits)
  reduction hypothesized at the start of Phase B. This is a real, but
  modest, saving.
- The saving is concentrated in the minority (25%) of events that
  stop at the 6-fit base set; the majority still escalate to the full
  18(+18) procedure. Median cost is unchanged.
- The threshold is set **exactly** at `catalog_row=35927`'s observed
  diagnostic value — the smallest margin possible while still
  catching it. This is expected behavior for a min-over-risky
  threshold rule, but it means the policy is tuned to the single
  hardest case *in this specific 100-event sample*; a new sample
  (Gate 3) could contain a different event whose diagnostics are even
  smaller while still being risky, which would silently reintroduce a
  false-safe failure. This is a real risk to test, not yet resolved.
- Combining predictors (OR) does not help here: both mandated
  predictors are forced to their respective floors by the *same*
  event, so OR-ing them only adds each rule's independent false
  alarms without any additional true-risk coverage.

**9. Decision**

**CANDIDATE — FROZEN FOR INDEPENDENT VALIDATION**: *k=6 base set +
escalate if `abs_log_ratio_tE >= 0.0004123330728713` (else stop)*
(exact value; rounded to `0.000412` elsewhere in prose), with
escalation always completing `gate1_final18` and its validated t0
rescue exactly as today. Zero false-safe and zero
`N(delta_opt>0.1/1/10)` on `extreme100`; mean N_fits `15.18` vs.
`18.18` fixed (16.5% reduction, i.e. roughly 3 fewer H0 optimizations
per event — at production scale (e.g. ~300k events) this is on the
order of ~10^6 optimizations avoided, which is why this modest
percentage is still worth an independent-sample test). This satisfies
the stated lexicographic priority (zero false-safe → simplicity →
lower `E[N_fits]`) better than any other rule tested, including the
OR combination. **This is not yet a validated production policy** —
it is frozen exactly as stated, for Gate 3 to evaluate, not to retune.

**10. Consequence**

- This policy is **frozen, not adopted**: it is a candidate for Gate
  3 to test as-is. Nothing about it (the base set, the predictor, or
  the threshold `0.0004123330728713`) may be changed before or during
  Gate 3 without that action itself invalidating Gate 3 as an
  independent test (see below).
- **If Gate 3 finds a false-safe case for this policy, while the
  `gate1_final18 + validated t0 rescue` reference itself remains
  correct for that event:** the conservative default is to **abandon
  this adaptive policy** for production and produce with the fixed
  `gate1_final18` (+ t0 rescue) reference, which does not depend on
  this threshold at all.
- **If instead we choose to modify the threshold (or any other part
  of this policy) using what Gate 3 revealed:** Gate 3 has, by that
  choice, been converted into development data — it no longer counts
  as the independent validation this policy needs. The modified
  policy must then be evaluated on a **new, independent sample** before
  any production use. Retuning silently on Gate 3 and treating that
  same run as having validated the retuned policy is not acceptable
  and must not be done.
- The modest size of the saving (16.5%, concentrated in 25% of
  events) should be weighed against Gate 3B's not-yet-measured
  per-fit wall time (§5 of this document): if per-fit cost is small
  relative to fixed overhead, this saving may not be worth the added
  policy complexity in production; that trade-off cannot be resolved
  until Gate 3B actually measures wall time.
- No production, core-fitter, or SLURM change is made by this
  experiment. H1 is untouched (`controlled5` unchanged).

**11. Next step**

Per the project's stated path: H0 candidate policy proposed above →
final H1 audit (winner bounds, t0/piE, nestedness bookkeeping, per
checkpoint §Gate-2-pendiente) → Gate 3 independent validation
(200-500 events, testing this exact frozen policy without retuning)
→ Gate 3B cluster profiling → empirical H0/null LRT calibration →
staged production.

---

##### 2. Reference: `gate1_oracle_diagnostics.csv` schema

Regenerated by `aggregate_gate1_oracle_diagnostics.py` (re-run,
verified in Experiment 0; not modified this session). Not committed
until reviewed together.

**Row meaning:** one row = one H0 optimization (one TRF start) for one
`(source, mode, catalog_row)` call.

**Keys:**
- **Canonical semantic key: `(mode, strategy_id)`.** Proven stable and
  fully event-covering for all three sources (52/18/18 distinct pairs;
  see Experiment 0, §7). Use this, not raw `label`, for any grouping
  or matching across events.
- Provenance fields, not the preferred grouping key:
  - `label`: raw fitter output; event-dependent (NOT usable as a
    cross-event key) for exactly 3/13 slots per mode in
    `gate1_oracle_52` (see Experiment 0), fully stable otherwise.
  - `start_slot`: on-disk execution order. Unlike `label`, it IS a
    stable positional key for all 13/13 slots of `gate1_oracle_52`
    (and for both `gate1_final18` sources), given the verified
    invariant that every `gate1_oracle_52` call has exactly 13 rows
    in the fixed construction order (see Experiment 0, §7-§8). It is
    still not the preferred key: `strategy_id` is semantically
    explicit and does not rely on that ordering invariant continuing
    to hold in future runs.
- Row-uniqueness key: `(source, mode, catalog_row, start_slot)`,
  equivalently `(source, mode, catalog_row, label)` or
  `(source, mode, catalog_row, strategy_id)` (all three verified
  duplicate-free in Experiment 0).

**Runs combined (`source` values), from `ROOTS` in
`aggregate_gate1_oracle_diagnostics.py`:**

| `source` | plan | `t0_margin_factor` | starts/event | expected rows (100 events) |
|---|---|---:|---:|---:|
| `gate1_oracle_52` | `HIDDEN_PARALLAX_H0_START_PLAN=all` (4 coords x 13 starts) | 0.0 | 52 | 5200 |
| `gate1_final18_base_t0margin0` | `gate1_final18` | 0.0 | 18 | 1800 |
| `gate1_final18_rescue_t0margin0.25` (**diagnostic run, all 100 events — see §0.4; NOT the validated per-event rescue policy**) | `gate1_final18` | 0.25 | 18 | 1800 |

**Columns directly from the fitter's per-fit record** (written by
`run_bounds_audit_refit_core.py`, unchanged by aggregation):
`hypothesis, label, status, chi2, t0, u0, tE, rho, optimizer_success,
optimizer_optimality, optimizer_active_mask, log`.

**Columns added by `aggregate_gate1_oracle_diagnostics.py`** (run
identity / derived, not part of the fitter's own output):
`source, root, h0_start_plan, t0_margin_factor, mode, catalog_row,
start_slot, strategy_id`. `strategy_id` is derived from `label`
directly for the `gate1_final18` sources, and from a fixed
`start_slot -> strategy_id` lookup table (transcribed from the
fitter's own start-construction code) for `gate1_oracle_52` — see
Experiment 0, §4, and the module docstring of
`aggregate_gate1_oracle_diagnostics.py` for the full derivation.

**Verified counts (this session, re-aggregated from local disk):**
8800 total rows = 5200 + 1800 + 1800; 100 events in every source;
0 missing files, 0 row-count mismatches; 52/18/18 distinct
`(mode, strategy_id)` pairs per source, each covering all 100 events.
Companion file `gate1_oracle_call_wall_times.csv`: 1200 rows = 100
events x (4 modes x 1 for `gate1_oracle_52` + ... ), one row per
`(source, mode, catalog_row)` call, `wall_seconds_call` plus a
**naive, call-level average** `wall_seconds_per_start_avg` — per the
cost-methodology note (§3 below), this average must not be read as a
true per-start runtime.

**Audit outputs (this session, `audit_gate1_oracle_diagnostics.py`):**
- `results/gate1_oracle_diagnostics_audit_by_source.csv` — one row per
  `source` with the counts in Experiment 0 §7: the hard integrity
  check's counters (hypothesis/status/finiteness/h0_start_plan/
  t0_margin_factor/catalog_row-set), strategy/label counts, and both
  `per_fit_*` and `winner_*` optimizer diagnostics.
- `results/gate1_oracle_diagnostics_audit_start_slot_map.csv` — one
  row per `(source, mode, start_slot)` with the distinct labels
  observed at that slot across all 100 events.
- `results/gate1_oracle_diagnostics_audit_strategy_id_coverage.csv` —
  one row per `(source, mode, strategy_id)` with the number of events
  that strategy_id is observed for in that source, and whether that
  equals the source's total event count.

---

##### 3. Cost-accounting note

`wall_seconds_call / n_starts_in_call` in
`gate1_oracle_call_wall_times.csv` is a coarse, call-level estimator
(all starts in one mode's call share one measured wall time). It is
**not** a true per-start runtime and must only be reported as a
secondary/approximate cost metric, explicitly labelled as such. `N_fits`
(count of H0 optimizations run) is the primary cost metric for Phase
A/B until Gate 3B (§5 below) adds real per-fit timing (and, if
feasible, `nfev`/`njev`) to the fitter itself, on the machine/cluster
production will actually run on.

---

##### 4. Validation-sample discipline

`extreme100` is the **development** sample for the adaptive H0 policy.
`N(delta_chi2>0.1)=0` on `extreme100` is a necessary condition to
freeze a candidate policy, not sufficient to call it validated for
production. Once a policy is selected on `extreme100`, it must be
frozen (no further threshold tuning) and re-evaluated on an
independent 200-500 event sample — this is Gate 3 and has not started.

---

##### 5. Cluster-production reproducibility and profiling status

**This section is a status/limitation statement, not an experiment.**
No profiling is run here; it records what is and is not currently
known about production runtime, and defers the actual measurement to
an explicitly named future gate.

###### 5.1 What the current wall-time numbers are, and are not

Every wall-time number referenced anywhere in this document or in
`gate1_oracle_call_wall_times.csv` (and the `wall_*` columns derived
from it, e.g. in `gate1B_final18_per_event.csv`) is a **historical,
approximate diagnostic**, not a characterization of the production
fitter:

- it was measured on whatever local machine happened to run each
  Gate-1 validation call (see `ROOTS` in
  `aggregate_gate1_oracle_diagnostics.py` — local `~/Downloads/...`
  directories), not on the cluster hardware production will actually
  run on;
- it is call-level, not per-fit/per-start (§3);
- part of the historical CHE profiling this project has referenced in
  the past corresponds to **earlier versions of the pipeline** (prior
  bounds, prior start plans, prior coordinate/x_scale handling) and
  must **not** be read as profiling of the H0/H1 fitter configuration
  this document is currently validating. Any number carried over from
  that earlier profiling is diagnostic-only context, never a
  production benchmark.

**There is currently no final characterization of the runtime of the
production fitter.** In particular, none of the following are known
with production-grade confidence yet: wall time per event at
production scale, cluster throughput, total wall-clock time for the
full simulated population, or how runtime scales with the number of
concurrent workers.

###### 5.2 Why profiling must be repeated, and when

Cluster profiling is only meaningful once it measures the fitter
configuration that will actually ship. Every one of the following is
still an open decision in this document (§0.2, §18 of
`VALIDATION_STATUS_2026-09-14.md`) and each one can change the number
and cost of fits per event, so profiling done before all of them are
frozen would have to be redone anyway:

- the H0 adaptive policy (Phase A/B of this document — not yet
  designed);
- the H1 start strategy (currently 5 fixed starts, §0.1, but not
  frozen against further evidence);
- nested-H0-in-H1 handling / how the embedded-H0 candidate is stored
  and reported (§0.1, §15 of the checkpoint);
- the shared and H1-specific bounds (`production_candidate`, §0.1);
- the final production outputs/diagnostics the fitter writes per
  event (raw vs. nested H1 chi2, optimizer diagnostics kept, etc.).

**No final decision about production compute resources, wall-clock
budget, or total expected production duration may be made from the
historical profiling data currently in this repository.** Any such
statement made informally in discussion (e.g. rough past estimates
from CHE runs) is provisional context only, not a commitment.

###### 5.3 GATE 3B — Production profiling (not started)

A dedicated profiling gate, run only after the fitter configuration
above is frozen (i.e. after Phase A/B conclude and are accepted, and
the resulting policy is written into the actual production code
path — not just validated offline). This is distinct from Gate 3
(§4), which re-validates scientific correctness (`delta_chi2`
coverage) on an independent 200-500 event sample; Gate 3B measures
**operational cost**, not scientific correctness, though it should
reuse the same frozen fitter and, where practical, the same
independent sample.

Gate 3B must measure, on the actual cluster/hardware production will
run on:

- wall time per event (end-to-end, including all H0 and H1 starts and
  any rescue);
- wall time per fit/start, individually, if the fitter can be
  instrumented to record it (current per-call-only timing, §3, is not
  sufficient for this);
- `N_fits` actually executed per event, separately for H0 and H1
  (including rescues);
- runtime distribution: p50 / p90 / p95 / p99, not just the mean;
- CPU usage per event/worker;
- peak memory usage;
- I/O (read of photometry/catalog inputs, write of per-event outputs);
- `nfev` / `njev` (function/Jacobian evaluation counts) from the
  optimizer, if obtainable, as a hardware-independent complement to
  wall time;
- how runtime varies with event type/difficulty (e.g. large tE, large
  rho, events that trigger the t0 rescue or any future H0 rescue);
- scaling of throughput with number of concurrent workers;
- resulting throughput in events/hour at the chosen worker count;
- an estimate of total wall-clock time for the full production
  population, derived from the above, not from historical numbers.

**Status: NOT STARTED.** This section documents Gate 3B as a required
future stage; it does not run any profiling itself. Do not treat the
existing `gate1_oracle_call_wall_times.csv` numbers, or any prior CHE
profiling of earlier pipeline versions, as a substitute for it.

---

##### 6. Final H1 Audit — `controlled5` freeze decision (Gate 2 closure)

**Scope note:** this document's title and Experiment log (§1) are
H0-specific; this section is the one exception, added here (rather
than in a new file) because it is the direct next step after
Experiment B2 and closes the same overall Phase-B-to-Gate-3 arc. It
audits H1's already-run `controlled5` fits (checkpoint
`VALIDATION_STATUS_2026-09-14.md` §9-16); it proposes no new H1
search.

**Status: CANDIDATE — FROZEN FOR INDEPENDENT VALIDATION** for
`H1 = controlled5 + shared-domain t0 rescue when the H1 winner's own
t0 bound is active`. §6.1-6.9 record the initial audit and the
resulting `PENDING` state (one material t0 truncation found,
`catalog_row=565924`, §6.5-6.6); §6.10 records the shared-domain
rescue design, its Step 1-3 closure, and the final decision. §6.1-6.9
are kept exactly as originally written -- the `PENDING` conclusion
they reached was correct at the time and is not retroactively
edited; §6.10 supersedes only the open decision in §6.7, not the
facts in §6.5-6.6.

###### 6.1 Question

Can `controlled5` (the 5-start H1 plan: `truth`,
`H0_NESTED_piE_0`, `truth_half_piE`, `truth_mirror_u0_piEN`,
`old_final_reseed`) be frozen as the H1 strategy for Gate 3, or does
a winner-bound / t0 / piE / nestedness audit reveal a structural
problem that must be fixed first?

###### 6.2 Inputs

- `~/Downloads/hidden_parallax/production_validation/gate2_controlled4_extreme100/...all_refits.csv`
  (4 starts: `truth`, `H0_NESTED_piE_0`, `truth_half_piE`,
  `truth_mirror_u0_piEN`) and
  `gate2_oldfinal_extreme100/...all_refits.csv` (1 start:
  `old_final_reseed`) — local, not repository-tracked, same class of
  dependency as the Gate-1 raw fit directories.
- `~/Downloads/hidden_parallax/hidden_parallax_refit_test/artifacts/extreme100/<catalog_row>/models/*/*/Event_*.h5`
  — read-only, only for the pooled time arrays needed to reconstruct
  each event's data-driven t0 domain (same artifact tree Experiment
  B1c already used).
- `validation/bounds_convergence/data/gate2_h0_anchor_manifest_extreme100.csv`
  — the exact embedded-H0 reference per event (`chi2_h0`,
  `t0_margin_factor`, `rescue_triggered`). Verified in this session:
  for `catalog_row=36103`, `chi2_h0=178.6896431771567` matches
  Experiment A1's `chi2_policy_final` for that event exactly — i.e.
  this manifest already encodes the validated t0-rescue-adjusted H0
  reference, not a plain unrescued value.
- `results/b2_policy_comparison.csv` (Experiment B2; read only for
  the frozen H0 policy's `mean_n_fits`, for the cost section).
- New script: `validation/bounds_convergence/analyze_h1_final_audit.py`.
- **One authorized, minimal, targeted diagnostic run** (not a new
  start search): after confirming no existing local output covers
  `catalog_row=565924` at a widened t0 domain (searched
  `~/Downloads/hidden_parallax/production_validation/` and
  `hidden_parallax_refit_test/` broadly; only H0-only runs and an
  unrelated 3-event `controlled5_problem3` directory exist there, none
  matching), ran the existing, unmodified
  `validation/bounds_audit/run_bounds_audit_refit.py` /
  `run_bounds_audit_refit_core.py` for exactly this one event, H1
  only (`--fit-scope h1`, so 0 H0 fits executed), `controlled5` starts
  (`HIDDEN_PARALLAX_H1_START_PLAN=controlled5`), same
  `production_candidate` bounds, `HIDDEN_PARALLAX_T0_MARGIN_FACTOR=0.25`.
  The core script's own built-in consistency guard requires the H0
  anchor manifest's recorded `t0_margin_factor` to match the H1
  env var exactly (enforcing shared H0/H1 nuisance domain for a valid
  LRT); satisfied here with a scratch copy of
  `gate2_h0_anchor_manifest_extreme100.csv` with only that one row's
  `t0_margin_factor` set to `0.25` (not committed; the repo-tracked
  manifest is unchanged). Output written to a new, separate, local
  (not repository-tracked) directory,
  `gate2_t0margin025_565924_diag/`, isolated from all other runs.
  Exactly 5 H1 fits were executed, nothing else. The raw
  `all_refits.csv` from that one run is copied into
  `results/h1_t0margin025_565924_diagnostic.csv` (repository-tracked)
  so this result does not depend on the local scratch directory
  persisting. Exact reproduction command:
  ```
  HIDDEN_PARALLAX_H1_START_PLAN=controlled5 \
  HIDDEN_PARALLAX_H0_ANCHOR_MANIFEST=<scratch copy of gate2_h0_anchor_manifest_extreme100.csv with catalog_row=565924's t0_margin_factor set to 0.25> \
  HIDDEN_PARALLAX_T0_MARGIN_FACTOR=0.25 \
  python3 validation/bounds_audit/run_bounds_audit_refit.py \
    --catalog-row 565924 \
    --manifest validation/bounds_convergence/data/extreme100_refit_manifest.csv \
    --bounds-profile production_candidate \
    --fit-scope h1 \
    --work-root ~/Downloads/hidden_parallax/production_validation/gate2_t0margin025_565924_diag \
    --force
  ```

###### 6.3 Method

Aggregated the two local H1 run roots into one canonical,
integrity-checked table (`gate2_controlled5_diagnostics.csv`, 100
events x 5 starts = 500 rows), hard-audited the same way as
Experiment 0 (row/event counts, exactly the 5 expected start labels
per event, `hypothesis=="H1"` throughout, `status=="success"`
throughout, all params finite, no duplicate `(catalog_row,label)`
rows — every check passed, 0 violations). Determined the
`controlled5` winner per event (`argmin chi2` over the 5 starts) —
this raw winner chi2 is `chi2_h1_raw_optimized`, never floored before
being reported.

*Winner-bound audit:* for each winner, read its 6-element
`optimizer_active_mask` (order `t0,u0,tE,rho,piEN,piEE`) and computed
distance-to-bound for the four fixed shared bounds
(`u0,tE,rho,piEN,piEE`) plus the event-specific, data-driven t0
domain (reconstructed from the H5, `t0_margin_factor` from the anchor
manifest — same construction as the core fitter's own `DATA-DRIVEN
t0 BOUND` block, read-only here). **`tE` and `rho` distances are
computed in log10 space**, not linear — their bounds span 6-7 orders
of magnitude, so a linear fraction-of-range is not physically
meaningful (an early linear-scale run of this audit spuriously
flagged 98/100 events as "near" the `tE` bound purely because the
range is huge in linear units, despite 0 of them showing an active
`tE` mask; switching to log-scale reproduced the mask-based result
exactly, 0/100, and was kept as the corrected method — this
correction is recorded here rather than silently applied).

*Nestedness audit:* compared each event's `chi2_h1_raw_optimized`
against that event's `chi2_h0` (the anchor manifest's exact embedded
value, itself already t0-rescue-adjusted), **before** any
`min(...)` floor, reporting the raw difference.

*Cost:* `controlled5` is fixed at 5 H1 fits/event; combined with
Experiment B2's frozen H0 policy mean.

###### 6.4 Information allowed

This is a pure audit of already-run, already-committed fits; it reads
no new features and proposes no new H1 starts. `chi2_h0` is used only
as (a) the historical input to `H0_NESTED_piE_0` (already baked into
the fits being audited) and (b) the nestedness comparison target —
never as a criterion for selecting among the 5 `controlled5` starts.

###### 6.5 Results

**Winner-bound audit** (`results/h1_final_audit_winner_bounds.csv`,
100 rows):

| param | n_active_mask | n_near_bound (log-scale for tE/rho, linear else, ≤1% of range) |
|---|---:|---:|
| t0 | 1/100 | 3/100 |
| u0 | 0/100 | 0/100 |
| tE | 0/100 | 0/100 |
| rho | 10/100 | 10/100 |
| piEN | 0/100 | 0/100 |
| piEE | 0/100 | 0/100 |

`u0`, `tE`, `piEN`, `piEE`: **no winner anywhere near any bound.**
Max `|piEN|`/`|piEE|` among winners: `10.74`/`7.86` (bound `±40`);
even pooling **all 500** individual H1 fits (every start, every
event, not just winners), the most extreme values found are
`|piEN|=20.81`, `|piEE|=21.20` — still barely half the `±40` bound.
**No evidence of piE bound truncation anywhere in the H1 fit
population, winners or not.**

`rho`: 10/100 winners sit at the **lower** floor (`rho≈1e-7`,
`active_mask` confirms exactly these 10, log-scale distance agrees);
**none** approach the upper bound (`rho=10`; max winner `rho=4.14`).
Full list (all 10, `results/h1_final_audit_winner_bounds.csv` joined
with `extreme100_refit_manifest.csv`'s `true_rho`):

| catalog_row | fitted rho | side | true_rho | winner start | chi2 |
|---:|---:|---|---:|---|---:|
| 64956 | 1.026e-7 | lower | 0.000264 | old_final_reseed | 132.15 |
| 79853 | 1.001e-7 | lower | 0.061391 | old_final_reseed | 111.28 |
| 85380 | 1.005e-7 | lower | 0.000053 | old_final_reseed | 91.99 |
| 86451 | 1.000e-7 | lower | 0.000059 | old_final_reseed | 301.23 |
| 87786 | 1.000e-7 | lower | 0.000211 | old_final_reseed | 266.74 |
| 557860 | 1.000e-7 | lower | 0.000008 | truth_mirror_u0_piEN | 288.75 |
| 562093 | 1.000e-7 | lower | 0.000166 | old_final_reseed | 232.52 |
| 565924 | 1.000e-7 | lower | 0.000101 | truth_mirror_u0_piEN | 111.21 |
| 572190 | 1.000e-7 | lower | 0.000524 | old_final_reseed | 520.43 |
| 578896 | 1.001e-7 | lower | 0.000078 | old_final_reseed | 521.31 |

**All 10/10 are lower-bound, 0/10 upper-bound — confirmed explicitly,
not assumed.** Every one of these events also has a tiny `true_rho`
(`8e-6` to `0.061`, all well below `1`) — i.e. the winner is
correctly recovering that the *true* finite-source signal is itself
close to the point-source limit for exactly these events; the data
cannot resolve `rho` below the floor, which is the expected numerical
signature of a real `rho→0` degeneracy, not a sign that a better,
larger-`rho` minimum exists beyond the bound. No rho ladder or new
fits are warranted by this. This is the well-known point-source
degeneracy (`rho→0` is consistent with "not distinguishable from a
point source" given the data, a genuine physical result at this
bound's floor, which is
itself a physically motivated limit, not an arbitrary cutoff) — not
evidence of upper-bound truncation.

`t0`: **1/100** winners exactly active (`catalog_row=565924`, at the
domain's upper edge, distance `4.7e-10` days — effectively exact).
Two more (`75965`, `80852`) are within 1% of the domain span without
being flagged active by the optimizer (`0.83%` and `0.45%` from the
nearest edge respectively) — close but not pinned.

**`catalog_row=565924`, targeted t0-widening diagnostic (5 H1 fits,
`t0_margin=0.25`, this event only — see §6.2/§6.3 for exactly how):**

| | base (`t0_margin=0`, current `controlled5`) | widened (`t0_margin=0.25`, diagnostic) |
|---|---|---|
| winner start | `truth_mirror_u0_piEN` | `truth_mirror_u0_piEN` |
| chi2 | `111.209716` | `109.846734` |
| t0 | at domain upper edge (active) | `2464680.07` (interior; new domain `[2460531.95, 2465709.36]`) |
| tE | `137.1` d | `861.1` d |
| u0 | `0.974` | `0.516` |
| rho | `1.0e-7` (floor) | `1.0e-7` (floor) |
| active_mask | `t0` active | `rho` only (lower) |

**`delta_chi2 = chi2_current - chi2_wider_t0 = 111.209716 - 109.846734
= 1.362982`** — **material**, not negligible (more than 10x the
`delta_opt<=0.1` development-set acceptance criterion Experiment
A1/B1/B2 used for the H0 policy; that criterion does not itself apply
to H1, but its scale is the only calibrated reference point available
for judging "material" here). The wider-domain winner is not a
small perturbation of the current one: `tE` moves from `137` to
`861` days, and `t0` becomes fully interior (no longer active) — this
is a genuinely different, better-fitting solution that the current
`t0_margin=0` domain cannot reach for this one event. Per instruction,
this result is reported here and NOT converted into a rescue policy;
see §6.7 for the decision this leaves open.

**Nestedness audit** (`results/h1_final_audit_nestedness.csv`, 100
rows): **`N(chi2_H1_raw > chi2_H0_exact) = 0/100`.** Every single
event's raw, unfloored `chi2_h1_raw_optimized` is already `<=
chi2_h0`. The closest raw nestedness margin is `-0.0163`: still on
the correct side of zero, with no raw nestedness violations. The
median margin is `-47.8`, and the minimum (most negative, i.e.
furthest from zero) is `-99625`. (This margin is a separate quantity
from the `delta_opt=0.1` tolerance used to validate the H0
optimizer elsewhere in this project; no comparison to that tolerance
is implied or needed for nestedness.)

**Cost:** `controlled5` = 5 H1 fits/event (fixed). Combined with
Experiment B2's frozen H0 policy (`mean_n_fits=15.18`): **expected
combined H0+H1 cost ≈ 20.18 fits/event** in development.

###### 6.6 Interpretation

- No shared-bound truncation evidence anywhere: `u0`, `tE`, `piEN`,
  `piEE` winners are comfortably interior for all 100 events, and
  `piE` stays far from `±40` even across all 500 individual fits, not
  just winners.
- The 10/100 `rho` lower-bound hits are the expected point-source
  degeneracy, not a bounds problem — confirmed explicitly (§6.5): all
  10 are lower-bound, 0 upper-bound, and all 10 have a tiny
  `true_rho`, consistent with a genuine `rho→0` degeneracy rather than
  a truncated, larger-`rho` minimum. No event approaches the upper
  bound, so widening `rho`'s range would not be justified by this
  data, and narrowing the lower floor is a separate physical/numerical
  question outside this audit's scope. No rho ladder was run, per
  instruction, since this is exactly the case where one is not
  warranted.
- **The single `t0`-active event (`565924`) is NOT merely an isolated
  cosmetic boundary touch — it is a confirmed, material truncation.**
  The targeted diagnostic (§6.5) shows the current `controlled5`
  (`t0_margin=0`) result for this event is `1.36` chi2 worse than a
  reachable, materially different solution (`tE` `137d → 861d`) that
  only becomes visible once the t0 domain is widened. This is the H1
  analogue of H0's `36103` case, but unlike H0 (which has a validated,
  already-frozen t0-rescue mechanism, Experiment A1 §0.4), **H1
  currently has no equivalent rescue** — `controlled5` as specified
  does not know to widen t0 for this event. Per instruction, no rescue
  policy is proposed here; this is reported as an open finding.
- Nestedness holds with a comfortable margin for all 100 events — no
  numerical borderline case, let alone a real optimizer failure (this
  holds using the *current*, `t0_margin=0`, `chi2_h1_raw_optimized`
  for `565924`; the wider-domain diagnostic value, `109.85`, is even
  further from `chi2_h0=454.55`, so nestedness is not put at risk by
  the t0 finding either way). The raw-vs-floored bookkeeping principle
  (§0.1, §15 of the checkpoint) is upheld: this audit reports
  `chi2_h1_raw_optimized` directly, with no floor applied before
  checking it.
- `controlled5` continues to reproduce the best known H1 result on
  `extreme100` for 99/100 events (checkpoint §13-14; this audit did
  not re-run the ablation, only the winner/bound/nestedness properties
  of the already-established winners) — the t0 finding affects exactly
  one event out of 100 in this sample.

###### 6.7 Decision

**PENDING — not yet frozen.** Three of the four checks (winner-bound
for `u0/tE/piEN/piEE`, piE, nestedness) found no structural problem.
The t0 check found one **material**, not negligible, truncation
(`catalog_row=565924`, `delta_chi2=1.36`, §6.5-6.6). Per the
conditions set for this audit, that rules out an unconditional
"no problem found, freeze as-is" close. This leaves an explicit choice
that this document does not make unilaterally:

- **(a) Freeze `controlled5` exactly as specified**, documenting the
  `565924` truncation as a known, quantified, single-event
  (1/100 in `extreme100`) gap, and let Gate 3 reveal whether it recurs
  at a similar rate in an independent sample before deciding whether
  H1 needs a rescue mechanism at all; or
- **(b) Design and validate an H1 t0-rescue mechanism** (structurally
  analogous to H0's already-frozen one, Experiment A1 §0.4) before
  freezing `H1`, so that Gate 3 evaluates a policy that already
  handles this case.

Both preserve everything else already audited clean in §6.5-6.6
unchanged; neither has been chosen here.

###### 6.8 Consequence

- No `H1` freeze decision is recorded until §6.7 is resolved by
  explicit instruction.
- The 10/100 `rho`-floor population is confirmed benign (§6.5-6.6)
  and needs no further action regardless of how §6.7 is resolved.
- Combined expected per-event cost entering Gate 3 (unaffected by the
  §6.7 choice, since it only concerns one event's H1 result, not the
  fit count): `H0(B2, mean 15.18) + H1(controlled5, fixed 5) ≈ 20.18`
  H0/H1 fits per event — this is the number to carry into Gate 3B's
  eventual wall-time-based production budget estimate (§5), once real
  per-fit timing exists.
- No production, core-fitter, or SLURM change is made by this audit.
  The one diagnostic run (§6.2-6.3) used the existing, unmodified
  fitter for exactly 5 fits on one event and is not itself a change to
  any frozen policy.

###### 6.9 Next step

Resolve §6.7 (a) vs (b) by explicit instruction. If (a): `H1 =
controlled5` is frozen as **CANDIDATE — FROZEN FOR INDEPENDENT
VALIDATION** (matching Experiment B2's status for H0) with the
`565924` finding documented as a known gap, and the project proceeds
directly to Gate 3. If (b): design the minimal H1 t0-rescue mechanism
first (a new, small, explicitly scoped task, not opened here), then
re-run this same audit's t0 check before freezing. Either way, H0
(Experiment B2) is unaffected and remains frozen as already decided.

---

###### 6.10 Shared-domain t0 rescue — design and closure (resolves §6.7 option (b))

**Resolution of §6.7:** option **(b)** was chosen. This section
designs the minimal shared-domain t0 rescue, closes it with Steps 1-3
below, and records the final freeze decision.

**Design principle (as specified):** never run H1 alone at a t0
domain different from H0's — the core fitter's own consistency guard
already enforces this (Experiment A1 §0.4; triggered directly by this
session's diagnostic run, §6.2, before the correct anchor-manifest
override was used). The rescue is:

1. run the base domain per the frozen policies (H0: Experiment B2;
   H1: `controlled5`);
2. **if the H1 `controlled5` winner's own `t0` component of
   `optimizer_active_mask` is active**, promote that event to
   `t0_margin=0.25`, and re-evaluate **both** H0 (`gate1_final18`) and
   H1 (`controlled5`) in that shared, widened domain;
3. use the widened-domain results for that event's LRT.

This complements, and does not replace, the existing validated
H0-only t0 rescue (Experiment A1 §0.4, triggered by the H0 winner's
own `t0` active flag, independently). The new trigger reads only
`winner_H1_t0_active` (from `h1_final_audit_winner_bounds.csv`'s
`t0_active` column) — no `catalog_row` appears in the trigger logic
anywhere in `analyze_h1_final_audit.py`.

**Step 1 — `565924` case study** (`results/h1_t0_rescue_565924_case_study.csv`,
built entirely from already-existing tables: H0 base/wide from
`gate1_oracle_diagnostics.csv`'s `gate1_final18_base_t0margin0` /
`gate1_final18_rescue_t0margin0.25` sources — no new H0 fits were
needed, that global t0=0.25 diagnostic already covers all 100 events
— and H1 wide from this session's one 5-fit diagnostic, §6.5):

| quantity | value |
|---|---:|
| `chi2_H0_base` | 454.550938 |
| `chi2_H1_base` | 111.209716 |
| `DeltaChi2_LRT_base` | 343.341221 |
| `chi2_H0_wide` | 454.500884 |
| `chi2_H1_wide` | 109.846734 |
| `DeltaChi2_LRT_wide` | 344.654150 |
| change in H0 | `-0.050054` (negligible — H0 was never t0-bound for this event) |
| change in H1 | `-1.362982` (material, §6.5) |
| **change in LRT** | **`+1.312928`** |
| nestedness raw, widened (`chi2_H1_wide - chi2_H0_wide`) | `-344.654150` (no violation, comfortable margin) |
| H1 wide winner active_mask | `[0,0,0,-1,0,0]` (t0 resolved; `rho` still at its lower floor, consistent with this event's tiny `true_rho`, §6.5) |
| H1 base winner active_mask | `[1,0,0,-1,0,0]` (t0 **and** rho both active at base — the rescue resolves t0 only, as expected; the rho floor is the already-understood, benign point-source degeneracy, §6.5-6.6) |

Widening the shared domain for this event changes the **LRT by
+1.31**, driven almost entirely by H1's improvement (H0 barely
moves). This is a real, if modest, change to a real quantity used for
parallax detection — exactly the kind of case this rescue exists to
catch.

**Step 2 — trigger verification on extreme100**
(`results/h1_t0_rescue_extreme100_trigger_check.csv`, computed from
`h1_final_audit_winner_bounds.csv`'s `t0_active` column and
`gate2_h0_anchor_manifest_extreme100.csv`'s `rescue_triggered` column
only — no new fits, no hardcoded rows):

- `n_h1_winner_t0_active = 1/100` → row `565924` (this is *found*,
  not assumed — the same number already reported in §6.5).
- `n_h0_rescue_triggered` (existing, validated H0-only rescue) `=
  1/100` → row `36103`.
- `n_triggering_both = 0` — **the two rescues are disjoint in
  extreme100**: no event requires both simultaneously. (Nothing
  prevents an event from doing so in principle — the two triggers are
  independent conditions — this is simply what is observed here.)

**Step 3 — cost** (`analyze_h1_final_audit.py`, cost section, no new
thresholds or optimization):

- Conservative, non-optimized cost when the new rescue fires: complete
  `gate1_final18` (18 H0 fits, widened; no credit taken for any
  base-domain fits that might be reusable at the wider bound) + rerun
  `controlled5` (5 H1 fits, widened) = **23 extra fits**, upper-bound,
  not tuned.
- Triggers on `1/100 = 1.0%` of extreme100 events →
  **expected overhead = 0.01 x 23 = 0.230 fits/event.**
- Combined expected cost entering Gate 3:
  `H0(B2, 15.18) + H1(controlled5, 5) + shared-domain-rescue overhead
  (0.23) ≈ 20.41 fits/event` (vs. `20.18` without the new rescue) —
  small, as expected for a ~1%-triggered rescue.

**Combined H0+H1 t0-domain precedence — exact control flow for Gate 3.**
extreme100 happens to show the H0-only rescue (`36103`) and the new
H1-triggered rescue (`565924`) as disjoint (§6.10 Step 2), but Gate 3
could produce an event where they interact. The combined policy is
defined unambiguously as follows, so Gate 3 can implement it exactly,
with no ambiguity about precedence or which domain the final LRT
uses:

1. Run H0 per the frozen Experiment B2 policy (base `k=6`; escalate to
   complete `gate1_final18` only if B2's own `abs_log_ratio_tE`
   trigger fires). The validated H0-only t0 rescue (Experiment A1
   §0.4) can only be evaluated once `gate1_final18`'s full winner
   exists — i.e. only for events where B2 already escalated to
   completion; this is pre-existing B2/A1 behavior, unchanged here.
2. `shared_t0_margin := 0.0`. If the validated H0-only t0 rescue
   triggers (the `gate1_final18` winner's own `t0` component of
   `optimizer_active_mask` is active), set
   `shared_t0_margin := 0.25`.
3. Run H1 `controlled5` using `shared_t0_margin` as set by step 2 —
   i.e. if H0's own rescue already widened the domain, H1's *first*
   run already uses the widened domain, not the base one.
4. **Only if `shared_t0_margin` is still `0.0`** after step 3, and the
   H1 `controlled5` winner's own `t0` component of
   `optimizer_active_mask` is active: set
   `shared_t0_margin := 0.25`; re-run H0 robust (`gate1_final18`, full
   18 strategies) at `t0_margin=0.25`; re-run H1 `controlled5` at
   `t0_margin=0.25`; use these two widened results for the event's
   final LRT. (This is exactly the `565924` case, §6.10 Steps 1-3.)
5. **If, after `shared_t0_margin` is already `0.25`** (from step 2 or
   step 4), the H1 winner's `t0` is *still* active: **do not widen
   again and do not invent a new rule now.** Record this as a policy
   anomaly/failure for Gate 3 to report explicitly (event id, both
   chi2 values, both active masks) — it is evidence the frozen policy
   is insufficient for that event, to be evaluated after Gate 3, not
   patched during it.

**Invariant, enforced by construction in every branch above: the H0
and H1 chi2 values that enter the final LRT for an event must always
come from the identical `shared_t0_margin` for that event** — never
H0 at one t0 domain and H1 at another. Every condition above reads
only `optimizer_active_mask` (H0's or H1's own winner); **`catalog_row`
never appears in any runtime condition** of this combined policy, in
this document or in `analyze_h1_final_audit.py`. No result already
computed for `extreme100` (§6.1-6.10 above) changes under this
precedence definition — it is a restatement of exactly what Steps
1-3 already did for `565924`, made explicit and general so Gate 3 does
not have to re-derive it from one worked example.

**Freeze decision:** all four conditions set for this closure hold:
the widened shared-domain result for `565924` is internally
consistent (H0 barely moves, H1 improves materially, LRT changes by a
sensible, bounded amount); nestedness remains correct (widened margin
`-344.65`, no violation); the trigger is exactly
`winner_H1_t0_active`, verified on all 100 events with no
`catalog_row` hardcoded anywhere in the logic; no other anomaly
appeared (rho/piE were already closed clean in §6.5-6.6, unaffected
by this rescue).

**`H1 = controlled5 + shared-domain t0 rescue when the H1 winner's t0
bound is active` is frozen as `CANDIDATE — FROZEN FOR INDEPENDENT
VALIDATION`.** Gate 3 must evaluate exactly this rule (base
`controlled5`, check `winner_H1_t0_active`, and when true, widen both
H0 and H1 to `t0_margin=0.25` and use those widened results for the
LRT) without retuning the trigger, the `0.25` margin, or any bound —
the same no-retuning discipline already established for Experiment
B2's H0 policy (§10 there) applies here identically. If Gate 3 finds
this rule fails for some event (e.g. `t0_margin=0.25` is not wide
enough, or the rescue fires but does not resolve the truncation), the
same principle from Experiment B2 §10 applies: either fall back to
not rescuing (documenting the gap) or treat Gate 3 as consumed
development data and require a further independent sample — never
retune silently on Gate 3.

**No production, core-fitter, or SLURM change was made.** The design
above describes a rule; implementing it as an automatic step in
`run_bounds_audit_refit_core.py` (mirroring how the existing H0-only
t0 rescue is implemented there) is production-adjacent work explicitly
deferred, not done in this session — Gate 3 can be run by manually
applying this rule's two-branch logic (base run; widen only if
triggered) using the existing, unmodified fitter, exactly as Step 1's
case study did for `565924`.

**Next step:** H0 (Experiment B2, frozen) + H1 (`controlled5` +
shared-domain t0 rescue, frozen) → **Gate 3 independent validation**
(200-500 events, evaluating both frozen policies and this rescue rule
exactly as specified, without retuning) → Gate 3B cluster profiling →
empirical H0/null LRT calibration → staged production.

---

##### 7. Optimization search closed before morphology experiment

**Status:** all sub-experiments below are **CLOSED — FAIL** or
**CLOSED — EXACT RESULT**, not to be repeated on `extreme100` without
new evidence. This section is the checkpoint required before starting
the morphology-informed-start experiment (§8).

**Context.** After freezing H0 (B2, §Experiment B2 elsewhere in this
log) and H1 (`controlled5` + t0 rescue, §6) for Gate 3, a Gate-3
preflight investigation found that both frozen policies structurally
depend on `old_H0` (a legacy TRF fit under old, invalid, narrow bounds)
as a seed: 8 of `gate1_final18`'s 18 H0 strategies and 1 of
`controlled5`'s 5 H1 strategies (`old_final_reseed`) are anchored on
it. Since Gate 3 needs this to work on **new**, previously-unfitted
events, a `legacy seed generation` stage (2 extra TRF fits/event) was
initially identified as unavoidable overhead (§7.1 below). Everything
in this section is the subsequent search for a way to **avoid or
reduce** that overhead — reusing already-paid computation instead —
before accepting it. All of it failed to reduce the cost; the exact
worst-case H0 cost is now proven to be irreducible within the studied
strategy pool (§7.3).

**`extreme100` remains development-only** throughout this section — no
Gate 3 event was touched. No production code, core fitter
(`run_bounds_audit_refit_core.py`, `run_bounds_audit_refit.py`), bounds
profile, `oracle52`, or frozen policy was modified. Gate 3 remains
paused.

**Reproducibility.** All scripts referenced below live in this
directory (`validation/bounds_convergence/`) and read/write
`results/*.csv`; run them with this directory as the working directory
(matches the convention of every other `analyze_*.py` script in this
log). They import the frozen fitter from `../bounds_audit/` read-only
and never modify it. Where a script needs to fix the TRF coordinate
mode (`physical`/`log_te`/`log_rho`/`log_te_rho`), it sets
`HIDDEN_PARALLAX_TRF_COORDS` **before** importing
`run_bounds_audit_refit_core`, because that module installs its
coordinate-mode monkeypatch once, at import time — this is why some of
the scripts below are split one-mode-per-process rather than looping
over modes in one run.

###### 7.1 Legacy-seed cost audit (`old_H0` / `old_final` provenance)

Traced `old_H0` (→ `TRF_FSPL_NoParallax.npy`) and `old_final`
(→ `TRF_FSPL_Parallax.npy`) to their exact producer in
`~/microlensing/simulation_Rubin/roman_rubin/functions_roman_rubin.py`
(`sim_fit_multi_fits`) and `fit_lc.py`. Findings:

- `old_H0` = **exactly 1** real nonlinear-optimizer (TRF) call, start
  = truth, old narrow bounds (t0=truth±30d, u0=±1, tE∈[0.1,20000],
  rho∈[1e-7,10]). No forward-only part.
- `old_final`: re-audited in this checkpoint (§0 correction below) —
  **exactly 10 unconditional real TRF calls** (the grid) **+ 0 or 1
  conditional real TRF call** (the polish), i.e. **10-11 real
  optimizer calls total, not ~1**. None of it is forward-only. See
  the corrected breakdown immediately below — the original text here
  said "≈1 TRF-equivalent for `old_final`'s grid+polish" in the same
  paragraph that also said "each grid point a real TRF fit", which is
  self-contradictory; that was a documentation error, now fixed.
- Only the raw parameter vectors are consumed downstream
  (`old_h0[:4]`, `old_h1` full 6-vector) — `old_h0_chi2`/`old_h1_chi2`
  are print-only diagnostics, never used in any control-flow decision.
- Reusing old-bounds provenance is not scientifically required — the
  vector is just an initial guess, fully re-optimized under
  `production_candidate` bounds by the frozen fitter.

**Correction (this checkpoint): exact `old_final` call count,
traced from `run_lsstmonts_catalog_hidden_parallax.py`
(`install_h1_parallax_grid_multistart_runtime_patch`), no new fits
run to determine this — read-only trace of the historical producer
and its config (`configs/validation/lrt_benchmark/FAST.json`):**

- Candidate grid: `piE_grid_fractions=[-0.5,0,0.5]` → 3×3=9 grid
  points, plus `include_exact_H0_center=true` adds a 10th
  (`center_full`) point at exactly `(0,0)`. `include_auto_center=true`
  means the grid's own `(0,0)` point is **not** deduplicated against
  `center_full` — both are kept as distinct candidates. **→ 10
  candidates.**
- Each candidate is run through `base_multi(...)` → `sim_fit` →
  `fit_rubin_roman` with `initial_guess=start_guess` — **a genuine,
  unconditional, real TRF optimization for every one of the 10**, not
  a forward/cheap evaluation. Confirmed by direct code trace
  (`H1_multistart` candidate loop), not inferred.
- After the loop, `polish_winner="adaptive"` (FAST.json's actual
  setting): a further real TRF call, from the coarse winner's full
  solution vector with tighter tolerances
  (`xtol=ftol=1e-12` vs the grid's default), is run **only if** the
  coarse winner's `optimizer_optimality` is non-finite or exceeds
  `polish_optimality_threshold=0.05` — i.e. **conditionally 1
  additional real TRF call, not unconditionally, and not zero either**
  (this session did not re-run the historical production data to
  measure how often the threshold actually triggered, since that
  would require new fits; the correct statement is "0 or 1 depending
  on the coarse winner's fit quality", not a fixed number).
- **"TRF-equivalent" in the superseded text was not a wall-time
  measurement** — no wall-time profiling of the historical `old_final`
  production run was performed in this or any prior session. It was
  an unjustified cost simplification and has been removed.

**Corrected conclusion: legacy-seed generation, if it had to be
reproduced from scratch for a new event, costs 1 real TRF call for
`old_H0` + 10-11 real TRF calls for `old_final` ≈ 11-12 real
optimizer calls/event — not the "≈2 TRF/event" this section
previously claimed.** This is a **documentation-only correction**: it
does not touch or weaken §7.3's exact MILP result (`minimum true H0
cost = 19`), because that MILP's "bridge" is `old_H0` alone (cost 1) —
`old_final` was never part of the H0 cost model; it only ever fed
H1's `old_final_reseed`, accounted separately in the H1 policy
(§6/`controlled5`). No legacy fit was run to produce this correction —
it is a code/config trace only.

###### 7.2 Self-seeding: reuse already-paid fits instead of a legacy stage — CLOSED, FAIL

**Question:** can `old_H0`/`old_final` be replaced by re-seeding from a
fit the frozen policy runs *anyway* (zero extra TRF), instead of a
separate legacy-bounds fit?

**H0 `selfseed_final18` — FAIL.** `current_H0_anchor` = min-chi2 of the
4 truth-anchored `k=6` fits (`physical/truth/{0.1,1}`,
`log_rho/truth/{0.1,1}`, `log_te/truth/1`; picked once/event, no extra
fit). Re-ran the 8 `old_H0`-anchored `gate1_final18` slots from this
anchor instead of `old_H0` — 96 real TRF fits (12 essential events ×
8 strategies; script `run_h0_selfseed_batch.py` /
`run_dynamic_h0_fit.py`, data `results/h0_selfseed_results.csv`).
Result vs `gate1_final18`: **N(Δ>0.1)=8/12, N(>1)=4, N(>10)=3,
worst=3522.1** (row 62786) — improves on pure legacy-free (12/12
failing) but does not reach zero. **Closed FAIL.**

**H1 `current_H0_grid_reseed` — FAIL, and *why* matters.** Proposed
replacement for `old_final_reseed`: current H0 final (already paid) +
the same 3×3 piE grid, but evaluated with a **true fixed-point forward
objective** (`fit.objective_function(x)`, zero optimizer steps, exact
`bounded_flux_profile`) instead of a partially-optimized probe, then
one real TRF polish of the winner (`run_h1_grid_reseed_v2.py`, data
`results/h1_grid_reseed_results_v2.csv`; a first version,
`run_h1_grid_reseed.py`, used `max_nfev=3` "grid" probes and produced
internally inconsistent results — grid-best chi2 sometimes *beaten* by
the full polish from the same nominal point — which is impossible for
a monotonic trust-region method and was traced to those probes not
being true fixed-point evaluations; that version's results are
superseded and not kept).

With a genuine forward evaluation, **the grid winner is always the
exact center `(piEN,piEE)=(0,0)`, for all 5 test events** — moving off
center while holding `(t0,u0,tE,rho)` fixed at the H0-only optimum is
essentially always worse, because those backbone parameters were
optimized *for* `piE=0`. The resulting "5th H1 start" is therefore
always numerically identical to `H0_NESTED_piE_0`, already inside
`controlled4`, so it rescues nothing beyond what `controlled4` already
has: **N(Δ_H1>0.1)=5/5 unchanged from `controlled4` alone**
(85380: Δ=3.506, 79700: Δ=0.978, 50179: Δ=0.420, 86451: Δ=0.261;
87786: Δ=−2.939, i.e. this one already happens to beat the legacy
reference via `controlled4`, unrelated to the grid).

**Mechanistic takeaway, applies to both H0 and H1:** any diagnostic or
seed-construction scheme that holds the nonlinear backbone fixed and
only perturbs a subset of parameters (a grid, a forward evaluation)
cannot discover an improvement that requires those parameters to
**co-adapt**. This is the single root cause behind every FAIL in this
section (§7.2, §7.4, §7.5).

###### 7.3 Dependency-aware H0 cost — CLOSED, EXACT RESULT

**Question:** B1/B2's original strategy count treated every strategy
as costing 1, ignoring that the 8 `old_H0`-anchored `gate1_final18`
members share one `old_H0` fit (bridge). Re-derive the true minimum
H0 cost under `cost(S) = |S| + 1{S contains any old_H0-anchored
strategy}`.

All results below are **exact** (scipy `milp`, HiGHS branch-and-cut,
`status=0`/proven-optimal in every solve, not a greedy heuristic —
verified against brute-force exhaustive search for small k too),
computed only from the 52 already-existing oracle strategy results
(`results/gate1_oracle_diagnostics.csv`) plus one new read-only
quantity (below). Script: `h0_exact_milp.py`.

1. **Baseline exact minimum strategy count (no bridge concept)
   = 18**, requiring exactly 8 `old_H0`-anchored strategies — this
   reproduces (and formally validates) the original
   `analyze_gate1_start_cover.py` MILP result that produced
   `gate1_final18`; that original result was itself already an exact
   MILP solve, not greedy.
2. **Truth-only coverage of all 100 events is proven infeasible**
   (`status=2`, HiGHS-proven, not a search-budget artifact) — at least
   one `old_H0`-anchored strategy is mathematically mandatory for
   zero-failure coverage within this pool.
3. **`old_H0[:4]` re-evaluated with the current objective** (forward,
   zero optimizer steps, exact `bounded_flux_profile`, all 100 events
   — script `eval_old_h0_vector_current_objective.py`, data
   `results/old_h0_vector_current_objective.csv`) rescues only
   **6/100 events on its own** (median Δ≈109) — not usable as a
   general-purpose free candidate.
4. **Exact dependency-aware MILP, allowing that re-evaluated bridge
   point as a free coverage option once `bridge=1`: minimum total
   true TRF cost = 19** (18 downstream + 1 bridge), **unchanged** by
   including the free bridge-vector option — the 6 events it covers
   are already covered redundantly by other mandatory strategies.

**`minimum true H0 worst-case cost = 19 TRF` is an exact result within
the 52-strategy oracle pool studied on `extreme100`, not a
mathematical statement about any conceivable fitter or strategy
design** — a genuinely new strategy family (not in the 52-pool) could
in principle do better; none tested in this session did.

###### 7.4 Fisher/curvature as a stopping diagnostic — CLOSED, FAIL

**Question:** after 1-2 real TRF fits, does local curvature
(Gauss-Newton Fisher of the profiled-flux objective, dimensionless
coordinates `(Δt0/tE, u0, log tE, log rho[, piEN, piEE])`, documented
transform in `fisher_engine.py`) let us **certify** a subset of events
safe to stop on, with zero false-safes?

Implementation (`fisher_engine.py`, `run_fisher_h0.py`,
`run_fisher_h1.py`, `analyze_fisher.py`; data
`results/fisher_h0_results.csv`, `results/fisher_h1_results.csv`)
validated bit-exact against the frozen fitter's own chi2 (<1e-7 H0,
<1e-11 H1 agreement).

- **H0** (step1 = best single truth strategy, step2 = best truth pair,
  both already-existing fits, no new TRF): every Fisher predictor
  tested (condition number, min eigenvalue, logdet, max correlation,
  per-coordinate σ, weakest-eigenvector components, inter-step Fisher
  distance) sits at AUC 0.50-0.63. Best zero-false-safe stop fraction:
  **6% after 1 TRF, 13% after 2 TRF** (best 2-predictor OR).
- **H1** (truth → full TRF): somewhat higher AUC (up to 0.65,
  Schur-complement `F_pi|eta` diagnostics ≈0.62-0.64) but zero-false-safe
  stop fraction still collapses to **4% individually, 5% best 2-combo
  OR**.
- Fisher is cheap (≈1/20-1/32 of one TRF in wall time) but that is
  irrelevant given the predictive power.

**Root cause (§7.2's mechanistic takeaway applies again): local
curvature at a solution is blind to the existence of a distant,
better basin** — a sharply-determined local optimum looks identical
in Fisher terms whether or not a better one exists elsewhere.
**Closed FAIL as a standalone stopping diagnostic.**

###### 7.5 Multi-fidelity scouting (cheap global scout → rank → full TRF only for top-k) — CLOSED, FAIL

**Question:** does *some* cheap global signal (not local curvature)
correlate with final optimized quality well enough to safely skip
full optimization on most strategies?

**Stage A — fixed-start forward chi2 — FAIL.** For each event,
forward-evaluated (zero optimizer steps) the literal initial vector of
all 13 distinct physical starts used by the 52-strategy oracle (mode
does not affect the initial vector, only the optimizer's internal
path, so 52 strategies collapse to 13 distinct starting points ×
4 modes). Script `run_h0_scout_stageA.py` (1300 forward evals, data
`results/h0_scout_stageA_starts.csv`), ranking analysis
`analyze_h0_scout_stageA.py` (`results/h0_scout_stageA_summary.csv`).
Result: Spearman correlation between start-chi2 rank and final
optimized-chi2 rank, per event, **mean −0.02, median −0.04** —
essentially zero/noise. Winner localization: true winner within
top-10 only **17%** of events, top-1 only **2%**. Top-k simulation
(existing full-TRF results, k=1..10) never gets close to zero failures
(62/100 still failing at k=10). **Closed FAIL** — an un-adapted
starting chi2 does not predict optimized quality.

**Stage B — short bounded-TRF scouts, `gate1_final18`'s exact 18
strategies, run under their own coordinate mode, budgets
`max_nfev∈{3,5,10}` frozen before running — CLOSED, FAIL.**
Scripts: `run_h0_scout_stageB.py` (one process per mode, since TRF
coordinate mode is fixed at `core.py` import time),
`audit_stageB.py`, `analyze_stageB_topk.py`,
`calibrate_full_trf_timing.py`. Data:
`results/h0_scout_stageB_{physical,log_te,log_rho,log_te_rho}.csv`
(5400 rows total).

- **Audit: 5400/5400 scout records present and correct** — 18 unique
  `(mode,anchor,rho_tag)` strategies × 100 events × 3 budgets, zero
  duplicates, zero missing/extra combinations, zero monotonicity
  violations (chi2 non-increasing as budget grows, confirming TRF's
  trust-region descent property held throughout), nfev never exceeds
  its budget, and scouts that converged before their budget cap
  reproduce the original oracle52 chi2 to ~1e-7. (An earlier verbal
  status update mis-summed the per-mode row counts as 4500/5400 — a
  simple arithmetic slip in a chat message, not a data or code bug;
  the underlying files were always complete, as this audit confirms.)
- **No `(budget, k)` combination for k=1..10 reaches zero failures.**
  Floor: **10/100 failures**, reached at budget=10, k≥9, and it does
  not improve further with more scouting.
  Worst-case delta at that floor is still ≈71 — nowhere near the 0.1
  tolerance.
- **Cost: scouting is not even cheaper for what it does achieve.**
  Scouting all 18 strategies at budget=10 alone (≈382s/100 events)
  already costs ≈87% of the fixed 19-TRF policy (≈439s/100 events,
  measured); the best-performing scout configuration (budget=10, k=9,
  still 10/100 failing) costs **≈566s — more than the fixed policy**,
  before even counting that it still leaves 10 events unresolved.

**Closed FAIL: no tested combination reaches zero failures, and none
of the ones that get close cost less than the fixed policy — the two
conditions that would have justified keeping this direction.**

###### 7.6 What NOT to repeat without new evidence

- Do not re-run H0 self-seeding or H1 fixed-backbone-grid reseeding —
  both are structurally blocked by §7.2's mechanistic finding
  (co-adaptation is required; nothing that holds parameters fixed can
  see it), not by an insufficient sample or an untried variant.
- Do not re-derive the minimum H0 strategy count/cost by hand or by
  greedy search — §7.3 is an exact, HiGHS-proven result. A different
  answer would only ever come from changing the strategy pool itself
  (a genuinely new starting-point family), not from re-optimizing the
  selection over the existing 52.
- Do not retune Fisher thresholds, add multivariate/ML combination of
  Fisher predictors, or extend it to other coordinates — §7.4's root
  cause (local curvature can't see distant basins) does not depend on
  which particular curvature summary is used.
- Do not retune Stage A/B budgets, grids, or extend Stage B to more
  events — §7.5 is closed on both economic grounds (cost) and
  coverage grounds (never reaches zero), independently.
- Any new heuristic in this family should be evaluated first against
  the same root cause identified in §7.2: does it let the parameters
  that actually determine basin identity co-adapt, or does it hold
  something fixed and only look at a cheap proxy?

###### 7.7 Reference costs used throughout this section

- Fixed robust H0 policy (`gate1_final18` + bridge): **19 TRF**,
  exact minimum (§7.3), ≈439s measured per 100 events (mean full-TRF
  wall time ≈0.23s, averaged across the 4 coordinate modes). §8
  later finds an exact 16-TRF architecture that supersedes this.
- H1 `controlled5` + t0 rescue: **5 TRF nominal is the current-policy
  fit cost only** (running `controlled5` on an event that already has
  a usable `old_final` vector to reseed from) — it is **not** the true
  deployable-from-scratch cost for a new event. See §9 for the
  corrected accounting; the "5 TRF nominal" figure here was accurate
  as written but is easy to misread as the total H1 cost, which it
  never was.
- No cheaper alternative to either was found in this session.

**Next step:** morphology-informed H0 starts — see §8.

---

##### 8. Morphology-informed H0 starts

**Status:** offline diagnostic (M0-M6) **PASSED**; minimal TRF test
(M7) gives a **partial, non-trivial rescue (5/12 critical events)**,
not a clean pass — decision on whether to extend to `extreme100` is
left open below, not made unilaterally in this session.

**Question:** can the *observed* light-curve shape (not truth, not
Fisher, not a short scout) be used to construct an H0 start
`(t0,u0,tE,rho)` that lands closer to the H0 oracle basin than the
truth-anchored starts already tried — specifically on the 12 events
where `old_H0` is essential (§7)? Truth/oracle are used only to
*evaluate* the result, never to build it.

###### M0 — frozen morphology extraction

`morphology_extraction.py`. Per band: robust (inverse-variance-weighted
median) baseline magnitude, dimensionless excess-flux proxy
`excess(t) = 10^(-0.4(m(t)-m_base)) - 1`, error-propagated. A
heteroscedastic weighted smoothing spline (`UnivariateSpline`,
`w=1/err_excess`, `k=3`, `s=N_band` — scipy's own documented
rule-of-thumb for `w=1/sigma` weights) per band; **no Gaussian
Process anywhere**. Bands combined only *after* this per-band
normalization, via a single per-band scalar SNR weight — never mixing
raw fluxes across filters. Peak and `T25/T50/T75` are the width of
the largest contiguous region above a threshold fraction of peak
excess; a side that never drops below threshold within the
data-supported range is recorded `censored`/`not measurable`, never
extrapolated. Full definition frozen and documented in the module
docstring before any oracle comparison. Run on all 100 events
(`run_morphology_extraction_all_events.py` →
`results/morphology_M0_M1_M2_extreme100.csv`): **100/100 measurable**
at the top level; T50 fully uncensored (both sides) for 92/100;
`peak_SN` computable for 90/100 (the other 10 have zero data points
falling inside the geometric T50 window despite a measurable spline
peak — flagged as `NaN`, not fabricated; a real "poorly measured"
case, not a bug).

###### M1/M2 — observables and quality

`t_peak_morph`, `T25`, `T50`, `T75` (+ `T50_left`/`T50_right`,
`A50 = (T50_right-T50_left)/(T50_right+T50_left)`, diagnostic only,
never an FSPL parameter), `peak_SN`, `integrated_SN`, point counts,
`n_contributing_bands` — all in the same CSV above. No trained
classifier built from these; they are reported and correlated
descriptively only (see M5).

###### M3/M4 — FSPL dimensionless lookup + inversion

`build_fspl_dimensionless_lookup.py`: grid over `|u0|∈[1e-3,3]` ×
`rho∈[1e-4,2]` (60×60, log-spaced, generic — not tuned against
`extreme100`), pyLIMA's `magnification_FSPL_Yoo` (Yoo et al. 2004,
no limb darkening, `gamma=0`), extracting `T25/T50` and `T75/T50` in
units of `tE`. **Confirmed exactly, not assumed:** H0's FSPL
magnification is bit-identical under `u0 -> -u0`
(`max|A(u0)-A(-u0)|=0.0` over a test grid) — H0 is exactly degenerate
in `u0` sign, so only `u0_morph > 0` (canonical) is ever produced, no
mirrored duplicate starts. 2760/3600 grid points usable (others: peak
never drops below threshold within the fixed `tau∈[-15,15]` range, or
grid resolution insufficient).

`invert_morphology_to_h0_start.py`: inverts observed `(T25/T50,
T75/T50)` against the grid (nearest-match + up to 2 more genuinely
distinct local minima, ≥0.3 dex apart in `(log u0, log rho)` and
within 3× the best mismatch — M4's explicit anti-duplication rule).
**100/100 events invertible**, 98/100 produced all 3 candidate slots
(real degeneracy in the 2-ratio inversion is common and not hidden).
`t0_morph = t_peak_morph`; `tE_morph` from the absolute `T50` scale
divided by the grid point's dimensionless `T50/tE`.

###### M5 — offline diagnostic (zero new TRF)

`analyze_morphology_vs_oracle.py` → `results/morphology_M5_offline_diagnostic.csv`.
Dimensionless joint distance `D = sqrt(Δ(t0/tE)^2 + Δu0^2 + Δ(log tE)^2
+ Δ(log rho)^2)` from each event's rank-1 morphology candidate to
truth, to the oracle52 winner, and to the raw `old_H0` vector.

**Critical group (n=12):** median `D(morph,oracle) = 3.05` vs median
`D(truth,oracle) = 5.97` — a clear reduction. **10/12 events move
closer to the oracle basin than truth does** (the 2 that don't:
563210, 567800). Median `D(morph,truth) = 5.83` — morphology is
**not** a trivial truth-proxy (if it were, this would be ≈0). Rest
group (n=88) shows the same direction (70/88 closer), so the effect
is not an artifact of the critical group's own construction.
Descriptive correlation of the improvement with quality diagnostics:
weak negative with `peak_SN` (−0.40, i.e. no evidence that only
high-SNR events benefit — if anything mildly the opposite), weak
positive with band count (+0.13), negligible with `A50` (−0.03) — no
strong, simple explanatory driver identified; not pursued further
(explicitly out of scope: no classifier built on this).

###### M6 — preregistered decision (frozen before this run)

Criteria (documented in `analyze_morphology_vs_oracle.py` before
execution): (a) median distance on the 12 critical events improves by
more than 30% (`morph < 0.7×truth`), (b) a clear majority (≥60%,
i.e. ≥8/12) move closer, (c) not a trivial truth-proxy. **All three
hold** (49% median reduction, 10/12, `D(morph,truth)` far from zero).
**M6 = PASS.**

###### M7 — minimal TRF test (12 events only, full convergence)

`run_h0_morphology_trf.py`, one process per coordinate mode (mode
fixed at `core.py` import time, as throughout this log) ×
`production_candidate` bounds × current `bounded_flux_profile` ×
default (unbudgeted) `OPTIMIZER_OPTIONS` — **48 new real TRF fits**
(12 events × 4 modes), the rank-1 morphology candidate as the only
start tested, no reduced budget, no new parametrization.

| row | chi2 (best of 4 modes) | oracle52 | delta | winner mode |
|---|---|---|---|---|
| 83189 | 163.178141 | 163.178116 | 0.00003 | log_rho |
| 567800 | 347.952416 | 347.952406 | 0.00001 | log_rho |
| 574423 | 257.312533 | 257.312224 | 0.00031 | physical |
| 35927 | 200.890880 | 200.887454 | 0.00343 | log_te |
| 79501 | 117.665383 | 117.623327 | 0.04206 | log_te |
| 82728 | 410.223349 | 409.967004 | 0.256 | log_te_rho |
| 567365 | 385.231833 | 383.598845 | 1.633 | physical |
| 558189 | 1434.196973 | 1429.085570 | 5.111 | log_te |
| 579320 | 28929.346972 | 28895.268509 | 34.08 | log_te_rho |
| 563210 | 1741.288128 | 1190.740949 | 550.5 | log_te_rho |
| 557860 | 946.547991 | 296.115322 | 650.4 | log_te_rho |
| 62786 | 103384.846317 | 100020.801881 | 3364.0 | log_te_rho |

**N(Δ>0.1)=7/12, N(>1)=6, N(>10)=4, worst=3364.0 (row 62786).
5/12 rescued exactly (Δ≤0.1).** This is a genuine, non-trivial partial
result — better than pure legacy-free (0/12, §7.3's truth-only proof)
and comparable to H0 self-seeding (4/12, §7.2) — but **not a clean
pass**: 3 of the 7 remaining failures are still catastrophic
(550-3364 in chi2), not near-misses.

###### Decision (left explicit, not made unilaterally here)

Per the preregistered M7/M8 rule ("only if this test really rescues
an important fraction of the 12" → evaluate extending to
`extreme100`; otherwise accept the 19-TRF worst-case and stop): 5/12
is a real but partial signal, consistent with the pattern of every
other direction in §7 (real improvement, never full closure). This
session did **not** extend the test to the full 100 events or
recompute the exact set-cover cost with morphology as an added
candidate family — that decision is left to the next turn. **No
retuning of the smoothing rule, width thresholds, lookup grid range,
or SNR definitions was done to try to improve this result** — every
parameter above was frozen before M5 was run.

**Cost so far this section:** 0 TRF for M0-M6 (pure forward/offline
work) + 48 TRF for M7 = **48 new TRF fits total**, all confined to the
12 critical events, none on the other 88.

###### M8-extension — structural capacity check before extending to `extreme100` (no new fits)

Before running the other 88 events, the 48 already-existing M7 fits
were turned into **4 new standalone strategies** —
`morphology/{physical,log_te,log_rho,log_te_rho}` (cost=1 each, no
`old_H0` bridge dependency) — and re-solved with the same exact,
HiGHS-proven dependency-aware MILP from §7.3, extended with these 4
columns. For the 88 not-yet-tested events, two bracketing scenarios
were solved exactly: **Scenario P** (pessimistic: morphology coverage
= False for all 88, real observed coverage for the 12 tested) and
**Scenario O** (optimistic lower bound: coverage = True for all 88,
tested-12 coverage never overridden). Preregistered decision rule:
`optimistic ≥ 19` → close without testing the 88 (Case A);
`pessimistic < 19` → the already-observed rescues alone are
structurally sufficient, extend to the full 100 (Case B);
`pessimistic = 19` but `optimistic < 19` → depends on the untested 88,
extend to justify (Case C).

Result: **Scenario P (pessimistic) = 18 < 19** (replacing 2 of
`gate1_final18`'s `old_H0`-anchored strategies with 1 morphology
strategy, `log_te_rho`). Force-no-bridge was infeasible under both
scenarios (7/12 critical events are, in reality, uncovered by any
morphology mode, independent of any assumption about the other 88, so
the bridge cannot be eliminated even optimistically). **Case B: the
decision to extend to `extreme100` did not depend on any assumption
about the untested events — it was already proven by the 12 tested
ones alone.**

###### Extension to the full `extreme100` (352 new TRF fits: 88 × 4 modes)

Exactly the same frozen procedure as M7 (rank-1 morphology candidate,
full convergence, `production_candidate` bounds, current
`bounded_flux_profile`, one process per coordinate mode), run on the
remaining 88 events (`run_h0_morphology_trf_remaining88.py`). No new
morphology definition, no rank-2/3, no new width levels, no smoothing
or lookup-grid change, no GP, no scouts, no Fisher, no classifier, no
new coordinate parametrization — the only new "strategy family" is
the one already frozen: rank-1 morphology start × the 4 existing
modes.

**Audit (`audit_and_combine_morphology100.py`): PASS.** 400/400
records (100 events × 4 modes), zero duplicates, zero missing/extra
combinations, every row's initial vector verified to match the frozen
rank-1 morphology candidate for its event exactly, all 400 fits
`status=success`, combined into
`results/h0_morphology_trf_all100.csv`.

**Coverage (`analyze_morphology100_coverage.py`), 100 events:**

| mode | N covered/100 | N(Δ>0.1) | N(>1) | N(>10) | worst |
|---|---|---|---|---|---|
| physical | 43 | 57 | 47 | 33 | 118114 |
| log_te | 40 | 60 | 48 | 32 | 81463 |
| log_rho | 35 | 65 | 55 | 35 | 463929 |
| log_te_rho | 21 | 79 | 68 | 43 | 29544 |

**Union coverage (≥1 mode) = 63/100.** Unique (non-redundant)
contributions: physical 6, log_te 3, log_rho 8, log_te_rho 3;
43/100 events are covered redundantly by ≥2 modes — running all 4
modes is not simple duplication, each contributes real, distinct
coverage. Split: critical(12) union = 5/12 (unchanged from M7); the
other 88 = **58/88 (66%)**, markedly higher than the critical group's
rate, consistent with "critical" being specifically the events where
truth-anchored search already failed hardest.

**Final exact MILP** (`h0_exact_milp_final_with_morphology100.py`,
real 100-event coverage, no assumptions, bridge-vector free-coverage
option included exactly as in §7.3, HiGHS `status=0`/proven optimal):

- **Exact minimum total H0 TRF cost = 16** (down from the baseline
  19; the 18-pessimistic bound from the P/O check is now superseded
  by this exact, assumption-free result).
- Selected: 15 downstream strategies + bridge = **16**. Composition:
  7 truth-anchored, 6 `old_H0`-anchored, **2 morphology**
  (`morphology/log_rho`, `morphology/log_te_rho`).
- **`old_H0` bridge remains required** (6 `old_H0`-anchored strategies
  still selected). `force bridge=0` with the real, fully-observed
  100-event morphology coverage is **exactly infeasible**
  (HiGHS-proven, not assumption-based this time) — morphology, even
  now fully tested, cannot eliminate the legacy `old_H0` dependency,
  only reduce the downstream cost around it.
- Relative to the original 18-strategy `gate1_final18`: 5 strategies
  drop out (`log_rho/truth/1e-06`, `log_te/old_H0/0.01`,
  `log_te/old_H0/0.1`, `log_te_rho/truth/1e-06`, `physical/truth/1`),
  replaced by the 2 morphology strategies — net −3 in strategy count,
  −3 in total cost (19→16).

**352 new TRF fits were run in this extension** (88 × 4); combined
with M7's 48, morphology's total footprint in this investigation is
**400 TRF fits**, none of it touching the other 88 events' truth or
`old_H0` reference computations (those were already-existing oracle52
data, reused read-only throughout).

###### Freeze — H0 strategy-family search closed

Per the explicit stop rule for this cycle: **the search for new H0
strategy families on `extreme100` is closed here.** No further
morphology variants (candidate rank ≥2, alternative width thresholds,
different smoothing, a re-tuned lookup grid, GP, classifiers) will be
tried, even though 37/100 events remain uncovered by the current
morphology family — that gap is accepted, not chased further in this
cycle.

**H0 candidate architecture to carry into independent Gate 3
validation:** the exact-cost-optimal 16-strategy set above (7 truth +
6 `old_H0` + 2 morphology, + the shared `old_H0` bridge), superseding
`gate1_final18`'s 19-cost architecture as the current best-known,
exactly-verified-on-`extreme100` H0 policy. This is a candidate for
independent validation, not yet a frozen production policy — the same
"CANDIDATE — FROZEN FOR INDEPENDENT VALIDATION" discipline used for B2
and `controlled5` applies once this is formally adopted as the H0
policy (not done automatically by this checkpoint; a deliberate
freeze step, analogous to B2's, is still needed before Gate 3 can use
it).

---

##### 9. Corrected H1 deployment-cost accounting (documentation only — no new H1 fits)

**Trigger:** §7.1's correction of `old_final`'s real producer cost
(10 unconditional + 0-1 conditional real TRF calls, not "~1
TRF-equivalent") changes the interpretation of H1's true deployment
cost for a *new* event, even though nothing about `controlled5`
itself changed. This section makes that distinction explicit
everywhere it matters. **No H1 fit was run to produce this
correction** — it is a direct consequence of §7.1's code trace,
applied to the H1 side of the same legacy-seed problem.

###### Two different numbers, previously conflated

**Current-policy fit cost** — what `controlled5` costs *given that an
event already has a usable `old_final` vector* (true for every
`extreme100` development event, since all of them carry the
historical legacy artifacts):

> `controlled5` = **5 current-bounds H1 TRF optimizations**
> (`truth`, `H0_NESTED_piE_0`, `truth_half_piE`,
> `truth_mirror_u0_piEN`, `old_final_reseed` — the last one re-seeded
> from the existing `old_final` vector and re-optimized under
> `production_candidate` bounds by the frozen fitter). This is the
> number used correctly throughout §6 and §7 for `extreme100` work.

**Deployable-from-scratch prerequisite cost** — what `controlled5`
actually requires for a genuinely **new** event (e.g. a Gate 3 event)
that has no pre-existing `old_final` artifact:

> `controlled5` (5) **+ 10-11 legacy H1 TRF optimizations** to
> fabricate `old_final` from scratch (§7.1's corrected count: the
> FAST 3×3+1 grid, all real TRF calls, plus the conditional polish) =
> **15-16 real TRF optimizations for H1 alone**, not 5.

The `old_H0` bridge (1 TRF, needed to fabricate `old_H0` itself,
which `old_final`'s grid embeds as its center) is **shared with H0**
if H0's own bridge has already been paid for that event — it must
**not** be double-counted in a combined H0+H1 per-event budget. A
combined from-scratch H0+H1 budget for one new event is therefore
approximately:

> `H0 (16, §8, includes 1 bridge) + H1 downstream (5 controlled5 + 10-11
> old_final grid+polish) = ~31-32 real TRF optimizations/event`,
> of which only **1** (the shared `old_H0` bridge) is common to both
> hypotheses — not `19 + 5 = 24` as a naive pre-correction estimate
> would have suggested, and not `16 + 5 = 21` either.

###### Why this matters now

Before this correction, the working assumption was that legacy-seed
overhead was small (≈2 TRF/event total, H0+H1 combined) and that H0's
`old_H0` dependency was therefore the dominant open cost problem.
**That is no longer true.** `old_final`'s real cost (10-11 TRF) is
larger than H0's entire exact-optimal downstream budget (15,
excluding bridge, per §8) and larger than `controlled5` itself (5).
**H1 legacy-seed removal/replacement is, after this correction, the
larger of the two deployment-cost problems facing Gate 3** — larger
in absolute TRF count than anything still open on the H0 side.

###### What is already closed and must not be repeated

The corrected fixed-backbone `current_H0_grid_reseed` test (§7.2)
remains **CLOSED — FAIL**: it does not become more attractive under
this cost correction, because its failure mode (the grid collapses to
the exact center, rescuing nothing beyond `H0_NESTED_piE_0`, already
in `controlled4`) is structural, not a cost artifact. **Do not repeat
it.** Whatever eventually replaces `old_final_reseed` will have to let
`(t0,u0,tE,rho,piEN,piEE)` co-adapt during the search, exactly as the
§7.2 root-cause finding already established.

###### Left open, not resolved here

This section documents the corrected cost, it does not solve it. No
H1 self-seeding, scouting, Fisher, or morphology variant was tried or
re-tried for H1 in this session. That is explicitly the next
open problem for a future session, not started here.

---

##### 10. H0 freeze and H1 legacy-seed replacement attempt (co-adaptive candidates)

**H0 freeze:** the 16-cost architecture from §8 is tagged
`h0-morphology-freeze-2026-09-15` on commit `7dadcbd`, message
"H0 candidate frozen for independent validation... cost=16... H0
strategy-family search closed on extreme100 as of this tag." No
further H0 strategy search is planned on `extreme100`.

**H1 objective:** replace `old_final_reseed` (deployable-from-scratch
cost 10-11 legacy TRF, §9) with a start built from information already
available at H1-fit time — no legacy producer, no fixed-backbone grid
(that remains **CLOSED FAIL**, §7.2 — this is a *different* mechanism
because here **all six H1 parameters co-adapt** during a full TRF,
nothing is held fixed). **Truth `piEN`/`piEE` is legitimate pre-fit
information in this Monte Carlo simulation only** — this strategy is
explicitly not a template for real-data fitting, where truth is
unknown; it is being used here purely to test whether the *basin* that
`old_final` finds is reachable at all once parallax is
seeded roughly correctly, as a necessary first check before
addressing the harder “piE also unknown” problem.

###### H1-A — `H0_FINAL_TRUE_PIE`

Initial vector: `(t0,u0,tE,rho)` = the final robust H0 solution
already available under the current architecture (the same reference
`H0_NESTED_piE_0` already uses, `gate2_h0_anchor_manifest_extreme100.csv`
— no new H0 fit), `(piEN,piEE)` = truth. All 6 H1 parameters free,
`production_candidate` bounds, current `bounded_flux_profile`, same
optimizer options as every other H1 fit in this log, physical mode
(matching `controlled4`/`controlled5`'s own precedent). **5 new H1
TRF fits**, exactly the 5 `old_final`-essential events:

| row | chi2 new | chi2 controlled5 | delta | pass |
|---|---|---|---|---|
| 85380 | 92.086 | 91.989 | **0.096** | **PASS** |
| 87786 | 269.519 | 266.735 | 2.784 | fail |
| 79700 | 134.622 | 132.941 | 1.681 | fail |
| 50179 | 124.555 | 124.143 | 0.412 | fail |
| 86451 | 359.923 | 301.232 | 58.691 | fail |

**1/5 → PARTIAL.** No retuning of this start. Per the preregistered
rule, moved directly to H1-C.

###### H1-C — `MORPH_TRUE_PIE`

Same construction, `(t0,u0,tE,rho)` = the frozen rank-1 H0 morphology
candidate (unchanged, no re-smoothing/re-lookup), `sign(u0)` set to
`sign(truth u0)` (documented, deliberate — H0's exact `u0` degeneracy
does not survive under H1, since `piE` breaks the `u0→-u0` symmetry;
for all 4 events tested `truth u0>0`, so no sign flip was actually
needed here, but the rule is general), `(piEN,piEE)` = truth. Run only
on the 4 events H1-A did not rescue. **4 new H1 TRF fits:**

| row | chi2 new | chi2 controlled5 | delta | pass |
|---|---|---|---|---|
| 87786 | 269.957 | 266.735 | 3.222 | fail |
| 79700 | 134.430 | 132.941 | 1.489 | fail |
| 50179 | 124.866 | 124.143 | 0.723 | fail |
| 86451 | 407.741 | 301.232 | 106.509 | fail |

**0/4 → both candidates together rescue only 1/5.** Per H1-E, this is
a joint FAIL: neither co-adaptive re-seeding from the current H0
final nor from morphology, even with truth `piE` handed to it for
free, reaches `old_final`'s basin on 4 of the 5 events.

###### H1-E — what `old_final` is actually finding (diagnostic dump, no new fits beyond the 9 above)

| row | best `controlled4` | `old_final_reseed` | gap | note |
|---|---|---|---|---|
| 87786 | 269.344 (`H0_NESTED_piE_0`) | **266.735** | 2.6 | `old_final`'s own raw legacy vector already sits near `rho≈0`, `piE≈(-0.63,-1.95)` — a basin none of truth/H0-final/morphology-seeded fits reach; truth's own `piE≈(-3.9,-6.3)` is far larger in magnitude and different in balance |
| 79700 | 133.919 (`truth_half_piE`) | **132.941** | 1.0 | small but consistent gap; `MORPH_TRUE_PIE` gets closest of the new candidates (Δ=1.49) but not within 0.1 |
| 50179 | 124.563 (`H0_NESTED_piE_0`) | **124.143** | 0.4 | tightest gap of the 4; still not closed by either new candidate |
| 86451 | 301.493 (`truth`/`truth_half_piE`, tied) | 301.232 | 0.26 | **H0-final-seeded candidates do worse here than plain truth** (359.9, 407.7) — this event's current H0 final is itself a poor basin (`chi2_h0≈5209`, established earlier), so seeding H1 from it actively hurts; truth alone is already nearly as good as `old_final_reseed` |

**Pattern:** `old_final`'s advantage is small in absolute chi2 terms
for 3 of the 4 (Δ 0.26-1.0) but not reached by any tested
co-adaptive alternative; only 87786 shows a materially different,
apparently genuinely distinct low-rho/moderate-piE basin. This is
consistent with a **basin-reconstruction problem, not a starting-point
problem** — per the user's own framing, not pursued further as blind
start-guessing in this session.

###### Totals and decision

- **New H1 TRF fits run this section: 9** (5 for H1-A + 4 for H1-C).
- `old_final` legacy dependency **cannot** yet be removed — neither
  candidate reaches a clean pass, and per the explicit stop rule no
  further algebraic-transform starts were invented on these same 5
  events.
- **Left open, explicitly, for a future session:** basin
  reconstruction for `old_final` — understanding *what* information
  (beyond truth `piE` and the current H0 final) actually determines
  that this specific low-rho / moderate-piE region is favored, rather
  than continuing to guess additional fixed starts.

###### H1-F — local convergence audit (`controlled4` winner, tighter tolerances)

Before treating the 3 remaining events (87786, 79700, 50179, 86451 —
wait, 4 events survived H1-A/H1-C, see previous subsection) as
distinct-basin cases, checked whether `controlled4`'s own winning
solution was simply under-converged. For each, took `controlled4`'s
winning **final** vector (not its start) and ran exactly one H1 TRF
polish from that exact point, tolerances tightened to the historical
adaptive-polish philosophy (`xtol=ftol=1e-12`, `gtol=1e-8`, same
`max_nfev`/`x_scale`), all 6 parameters free, same bounds/profiling.
`run_h1_controlled4_polish.py`, `results/h1_controlled4_winner_polish_4events.csv`.

| row | winner | χ² before | χ² after | improvement | Δ vs controlled5 | pass |
|---|---|---|---|---|---|---|
| 87786 | `H0_NESTED_piE_0` | 269.344 | 269.338 | 0.006 | 2.603 | fail |
| **79700** | `truth_half_piE` | 133.919 | **131.689** | **2.230** | **−1.252** | **PASS** |
| 50179 | `H0_NESTED_piE_0` | 124.563 | 124.552 | 0.011 | 0.409 | fail |
| 86451 | `truth`/`truth_half_piE` | 301.493 | 301.493 | ~0 | 0.261 | fail |

**79700 was genuinely sub-converged** — tighter tolerances alone
close the gap and the polished point *beats* `old_final_reseed`
itself. **79700 is no longer `old_final`-essential.** The other 3
barely moved and proceeded to H1-F2.

###### H1-F2 — convergence integrity audit (correction: `status=success` ≠ stationary)

An initial read of `optimizer_optimality` (0.137, 1.672, 0.001 for
87786/50179/86451) was mislabeled "well-converged" purely because
`status=success`. That is wrong on its face: none of these approach
`gtol=1e-8`, and 0.137/1.672 are also far above the 0.05 reference
threshold used elsewhere in this log for the historical adaptive
polish trigger. This needed resolving *before* calling any of them a
distinct basin. `run_h1_f2_convergence_audit.py`,
`results/h1_f2_convergence_audit.csv`. For each: recovered the full
scipy `OptimizeResult` (`status`, `message`, `nfev`, `njev`) via
`fit_lc.fit_rubin_roman` directly (`core.run_one_fit`'s trimmed
return dict does not carry these); computed an independent numerical
gradient (`J^T r`, same dimensionless scaling as `fisher_engine.py`)
at the returned point; computed a **bound-aware projected gradient**
(zeroing components at an active bound whose gradient points further
into the bound — the correct first-order stationarity condition,
not the raw gradient); and, for any event whose gradient was not
convincingly near zero, ran **one continuation** TRF from the exact
same final vector to test empirically whether it can still descend.

| row | scipy status | scipy optimality | raw grad (L∞) | bound-aware projected grad | continuation Δχ² | verdict |
|---|---|---|---|---|---|---|
| 87786 | 3 (`xtol`) | 0.137 | 0.0149 | 0.0149 (no active bound) | **0** (269.337642→269.337642, identical) | **genuinely stationary** |
| 50179 | 3 (`xtol`) | 1.672 | 0.0604 | 0.0604 | **0.0055** (still descending) | **NOT confirmed stationary** |
| 86451 | 3 (`xtol`) | 0.00098 | 1.037 (misleading — ρ at bound) | **0.00043** (ρ correctly excluded; `active_mask=[0,0,0,-1,0,0]`) | not run (already ≈0) | **genuinely stationary** (KKT-stationary at the ρ floor) |

All three terminated via `xtol` (small step), never `gtol` — exactly
why the original "well-converged" label was premature. The
continuation run is the decisive, model-independent check: 87786 and
86451 cannot improve further from their own final point (86451's
large raw gradient is fully explained by ρ sitting on its lower bound,
not by non-stationarity); 50179 still can, and its optimality stays
large (0.142) even after one continuation. **50179 is excluded from
further basin experiments — a real but small (Δ≈0.4) unresolved
convergence-quality question, not established as a distinct basin,
and deliberately not mixed with the basin-reconstruction problem.**
**Corrected survivors: 87786, 86451.**

###### Block-ablation — necessity of `old_final`'s piE block

`run_h1_block_ablation.py`, `results/h1_block_ablation.csv`. Baseline
seed = `old_final` **raw** vector (proven to reach the target basin,
since `old_final_reseed` — its current-bounds re-optimization —
already does). Three leave-one-block-out hybrids per event
(backbone=`(t0,u0,tE)`, `rho`, piE=`(piEN,piEE)`), each replacing
exactly one block with `controlled4`'s polished value, everything
else kept from raw `old_final`. Full H1 TRF, all 6 parameters free,
standard optimizer options (not the tightened polish ones — this is a
normal fit). **6 new TRF fits** (2 events × 3 blocks).

| row | hybrid | χ² | Δ vs `old_final_reseed` | pass |
|---|---|---|---|---|
| 87786 | OLD_except_BACKBONE | 262.714 | −4.021 | PASS |
| 87786 | OLD_except_RHO | 263.797 | −2.938 | PASS |
| 87786 | **OLD_except_PIE** | 269.520 | **+2.784** | **FAIL** |
| 86451 | OLD_except_BACKBONE | 301.232 | ~0.000 | PASS |
| 86451 | OLD_except_RHO | 301.232 | 0.000 | PASS |
| 86451 | **OLD_except_PIE** | 301.493 | **+0.261** | **FAIL** |

Identical pattern on both events: replacing backbone or ρ alone from
raw `old_final` never breaks basin access (both even *beat*
`old_final_reseed` for 87786); replacing piE alone reproduces
`controlled4`'s own (wrong) basin almost exactly. **This demonstrates
piE necessity via leave-one-block-out perturbation around
`old_final`'s own raw vector** — a local statement, valid as such.

###### H1-H — piE sufficiency test (mixed result; does not reinterpret the ablation above)

`run_h1_pie_sufficiency.py`, `results/h1_pie_sufficiency.csv`.
**Important distinction, not a contradiction of the block-ablation
result above:** the ablation tested necessity by perturbing *one
block away from `old_final`'s own full raw vector* — a small,
local move. H1-H tests **sufficiency** by transplanting *only*
`old_final`'s piE onto a vector otherwise entirely built from
`controlled4`'s own (distant) converged backbone/ρ — a much larger,
non-local move. These are different, complementary questions; the
ablation result stands unmodified.

Construction: `(t0,u0,tE,rho)` = `controlled4`-polished final,
`(piEN,piEE)` = raw `old_final`. Full H1 TRF, all 6 free, standard
options. **2 new TRF fits** (87786, 86451 only; 50179 excluded, per
H1-F2).

| row | χ² | Δ vs `old_final_reseed` | pass | final piE |
|---|---|---|---|---|
| 86451 | 301.232 | **≈0** | **PASS** | (0.416, 4.100) — essentially identical to `old_final_reseed`'s own final piE |
| 87786 | 269.418 | **2.683** | **FAIL** | (−7.09, −3.42) — drifted away from *both* the seeded `old_final` piE (−0.63,−1.95) and `old_final_reseed`'s own final piE |

**1/2 PASS.** `old_final`'s piE is **sufficient** for basin access on
86451 (the fit reproduces `old_final_reseed` to near machine
precision from a completely different backbone/ρ starting point) but
**not sufficient** on 87786, where the optimizer — seeded with
`controlled4`'s backbone/ρ context — pulls piE away during
optimization and re-converges near `controlled4`'s own basin instead.

**Global conclusion: `old_final` piE is necessary (block-ablation,
both events) but not universally sufficient (H1-H, 1/2 events) — for
at least 87786, basin access depends on the *joint* nonlinear
context (`old_final`'s specific backbone/ρ/piE combination together),
not on piE transplanted onto an arbitrary distant backbone.** No
further manual hybrid starts (pairwise swaps, rho+piE hand-built
combinations, truth or morphology hybrids, backbone-fixed grids) were
run or are planned — per the explicit stop rule, this line of
one-off parameter-swap experiments is closed. New H1 TRF fits this
round: **4 (H1-F polish) + 5 (H1-F2: 3 polish re-runs with full
diagnostics + 2 continuations, for 87786 and 50179) + 6 (block-ablation)
+ 2 (H1-H) = 17 new H1 TRF fits**, none of it a legacy-producer fit
(on top of H1-A/H1-C's 9, documented in the previous subsection).
**Next step (deliberately not started here):** reframe as a *cheap
family/template-based piE-basin-localization* problem, not another
round of individually-designed hybrid starts.

###### CLOSED — H1 basin reconstruction experiments (H1-A through H1-H)

**Status as of this checkpoint: CLOSED.** Summary of what was
established and what was not:

- `old_final`'s piE block is **necessary** for basin access on both
  confirmed genuinely-locally-stationary distinct-basin events
  (87786, 86451) — shown by leave-one-block-out perturbation around
  `old_final`'s own raw vector (block-ablation): backbone/ρ
  replacements never break it, piE replacement always does.
- `old_final`'s piE is **not universally sufficient**: transplanted
  onto `controlled4`'s own converged backbone/ρ (a non-local move),
  it reproduces `old_final_reseed` almost exactly on 86451 (**PASS**)
  but drifts away and re-converges near `controlled4`'s own basin on
  87786 (**FAIL**, H1-H).
- Therefore: **basin access depends on the joint nonlinear context**,
  not on any single block in isolation, at least for 87786.
- No hybrid-start search (pairwise swaps, rho+piE hand-built starts,
  truth/morphology hybrids, backbone-fixed grids, or any further
  manual parameter-swap experiment) will be run on `extreme100` past
  this point. 26 new H1 TRF fits total across H1-A through H1-H (9 +
  17), zero legacy-producer fits.
- `old_final`'s legacy-producer cost (10 unconditional + 0-1
  conditional TRF, §7.1/§9) **remains the accepted H1
  deployable-from-scratch prerequisite** for this cycle — not
  replaced, not further searched. Any future replacement attempt must
  be framed as cheap piE-basin *localization*, not another
  individually-designed start.

## 5. Fit policy development

### Simplified 2-fit production architecture

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/TWO_FIT_ARCHITECTURE.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Simplified 2-fit production architecture

Replaces, as the production candidate, everything previously explored under
`validation/bounds_convergence/` and the earlier `validation/production_profiling/`
work (`old_H0` bridge, `old_final` legacy producer, oracle-derived multistart
sets, truth-relative bounds applied to another model's seed, morphology
multistart families, Fisher/scouting/hybrid-start machinery). Those remain
preserved as validation history; none of them are part of this candidate.

##### 1. Exact H0/H1 initialization matrix

```
H0 = FSPL, no parallax:      (t0,u0,tE,rho)
H1 = FSPL + annual parallax: (t0,u0,tE,rho,piEN,piEE)
```

| generating model | H0 fit start | H1 fit start | TRF count |
|---|---|---|---|
| H0-generated | truth `(t0,u0,tE,rho)` | morphology seed `(t0,u0,tE,rho)`, `piEN=piEE=0` | 1 + 1 |
| H1-generated | morphology seed `(t0,u0,tE,rho)` | truth `(t0,u0,tE,rho,piEN,piEE)` | 1 + 1 |

Truth is initialization only for the model that matches the generating model.
It never seeds, even partially, the other model. No hidden prerequisite fit,
no bridge, no conditional rescue, no multistart. Implemented in
`fit_two_policy.run_two_fit_policy`.

Bounds: `run_bounds_audit_refit_core`'s existing `production_candidate`
profile throughout -- `u0∈[-10,10]`, `tE∈[0.1,500000]`, `rho∈[1e-7,10]`,
`piEN,piEE∈[-40,40]` (fixed, truth-independent absolute intervals), `t0`
data-driven from the photometry time range (not truth-centered, not
morphology-centered). The same domain is used whichever model's start comes
from truth and whichever comes from morphology, and it is never re-centered
on the start -- satisfying "one consistent production bounds definition...
not centered on injected truth when fitting the wrong model."

##### 2. Proof the morphology seed uses no truth

`morphology_seed.py`'s `morphology_seed_from_curves(curves)` has the single
positional parameter `curves` -- no truth/event_params argument exists in
its signature, so no injected truth value can enter it even by accident.
`smoke_test_two_fit_matrix.py` asserts this structurally via
`inspect.signature` before running anything (not just asserted in prose):

```
[proof] morphology_seed_from_curves signature = (curves) -- no truth/event_params argument exists.
```

It reuses the already-frozen morphology extraction (`extract_event_morphology`:
peak time, T25/T50/T75 excess-flux widths, asymmetry, coverage) and the
already-frozen FSPL dimensionless `(u0,rho)` lookup table
(`validation/bounds_convergence/results/fspl_dimensionless_lookup.csv`),
unchanged -- a deterministic rank-1 nearest match, identical code path for
H0-generated and H1-generated curves. If morphology is not measurable
(insufficient peak coverage), the seed is `None` and this is treated as a
genuine estimator/domain inconsistency (the affected fit is skipped and
`estimator_failure="morphology_not_measurable"` is recorded), never
silently substituted.

##### 3. One-event smoke test, all 4 combinations

`smoke_test_two_fit_matrix.py`, run on one freshly-materialized H0-generated
event (catalog_row 813025, via `truth_parallax=False` -- a genuine
no-parallax simulation, not a truth override; `pyLIMA_parameters` has no
piEN/piEE at all) and one H1-generated event (catalog_row 929641, from the
existing profiling sample):

| combo | row | fit | start | chi2 | status |
|---|---|---|---|---|---|
| (a) H0-gen -> H0 | 813025 | H0 | truth | 236.696 | success |
| (b) H0-gen -> H1 | 813025 | H1 | morphology, piE=0 | 231.715 | success |
| (c) H1-gen -> H1 | 929641 | H1 | truth | 441.874 | success |
| (d) H1-gen -> H0 | 929641 | H0 | morphology | 442.273 | success |

Domain-containment check: 0 violations in both events (morphology seed fell
inside `production_candidate` bounds by construction, as expected).

##### 4. Optimizer count

Both smoke-test events: `n_trf = 2` (asserted in code, not just printed).
Across the full 14-event validation batch (9 H1-generated + 5 H0-generated),
every event used exactly 2 TRF calls -- confirmed via
`results/two_fit_h1generated_9events.json` and
`results/two_fit_h0generated_5events.json`.

##### 5. Small independent LRT comparison

Reference = the previously-frozen robust/multistart architecture (16-cost
H0 search + `old_final`+`controlled5` H1, 31 TRF/event), run on the 9
profiling-sample events confirmed executable by the feasibility audit
(`FEASIBILITY_AUDIT.md`) -- the only pre-existing robust reference available
in this project's history, and paired on the SAME 9 events
(`results/reference_robust_9events.json`). All H1-generated (real catalog
piE); no comparable robust reference exists for H0-generated events in this
project's history (the whole prior effort targeted real-parallax
detection), so that regime is reported on its own terms (§5b).

###### 5a. H1-generated regime (n=9, paired)

`Delta_chi2_LRT_simple = chi2_H0 - chi2_H1` (2-fit policy) vs
`Delta_chi2_LRT_reference = h0_final_chi2 - h1_final_chi2` (robust,
`results/lrt_comparison_h1generated_9events.csv`):

| catalog_row | simple | reference | diff |
|---|---|---|---|
| 929641 | 0.399 | 3.804 | -3.405 |
| 835459 | 131.641 | 131.667 | -0.025 |
| 378870 | 2.173 | 3.010 | -0.837 |
| 395956 | 1326.799 | 1024.982 | 301.817 |
| 769381 | -1.317 | 0.067 | -1.383 |
| 893531 | 23.291 | 10.145 | 13.146 |
| 42385 | 255.686 | 91.978 | 163.708 |
| 8681 | -1.758 | 1.063 | -2.821 |
| **451245** | **247067.821** | **1178.636** | **245889.185** |

- **bias (mean diff) = 27373.26**, dominated entirely by row 451245.
- **median diff = -0.026** -- essentially zero; the typical-case agreement
  between the simplified and robust architectures is excellent.
- **p90 abs diff = 49419.29, p95 abs diff = 147654.24** -- both dominated by
  the single row-451245 outlier (n=9 is too small for these percentiles to
  be meaningful on their own; reported as requested, but see the outlier
  analysis below for the actual driver).
- **fraction reclassified @ illustrative threshold=9.0 (chi2(2)-like,
  NOT the final production threshold -- see §7): 0/9 = 0%.** Every event's
  H0-vs-H1 classification is unchanged between the two architectures in
  this sample, including row 451245 (both call it overwhelmingly H1).

**Catastrophic outlier -- row 451245.** The simplified policy's H0 fit
(morphology-seeded) landed at `chi2=247402.6` against a robust
`h0_final_chi2=1513.4` (~163x worse). Diagnostic
(`results/two_fit_h1generated_9events.json`): `optimizer_success=True` but
`optimizer_optimality=15964.7` -- two to four orders of magnitude above
every other event's optimality and far above the historical
`polish_optimality_threshold=0.05` used elsewhere in this project. This is
a **false-convergence failure**: TRF reported nominal success (satisfied an
internal step-size/cost tolerance) while the gradient-based optimality
criterion shows it did not reach a stationary point. `active_mask=[0,0,0,0]`
rules out a simple boundary lock; the morphology seed for this event
(`tE=2.04d`) was far from the fitted result (`tE=1019.9d`), i.e. a
poorly-conditioned single-start landscape. It did not flip this event's
classification only because both chi2 values are far above any plausible
threshold -- for a marginal event nearer the threshold, this failure mode
could change the scientific conclusion. This is the central risk the
"no multistart" simplification introduces: a single start has no built-in
redundancy against landing in a bad local optimum, unlike the robust
architecture's own multiple starts.

###### 5b. H0-generated regime (n=5, null-injection distribution)

No robust reference exists; reported as the Delta_chi2_LRT distribution
itself, the quantity that matters for calibrating the null
(`results/lrt_h0generated_5events.csv`):

| catalog_row | Delta_chi2_LRT | chi2_H0 | chi2_H1 |
|---|---|---|---|
| 813025 | 4.981 | 236.696 | 231.715 |
| 885956 | -19.699 | 335.724 | 355.423 |
| 699469 | 8.976 | 320.492 | 311.516 |
| 532443 | 3.411 | 227.690 | 224.279 |
| 498910 | -15.895 | 116.781 | 132.676 |

mean = -3.65, median = 3.41, range = [-19.70, 8.98]. All 5 `optimizer_success
= True` on both fits; no domain violations. 0/5 false positives at the
illustrative threshold=9.0. Two of five events show a *negative*
`Delta_chi2_LRT` (H1's nested piE=0 fit converged to a slightly worse chi2
than H0's own truth-anchored fit) -- since H1 nests H0 exactly at
`piEN=piEE=0`, a perfect optimizer could never produce a negative LRT; this
is the same single-start local-optimum risk as §5a, at a smaller scale here
because these are well-behaved null events, not a resolved defect.
**n=5 is a smoke-scale sample, not a calibration sample** -- it demonstrates
the mechanism works and is roughly the right order of magnitude, nothing
more; the actual H0-calibration sample (§7) is a separate, later decision.

##### 6. Runtime profile

14 events (9 H1-generated + 5 H0-generated), one process, physical
coordinate mode, `production_candidate` bounds (`run_two_fit_batch.py`):

| | wall (s) | CPU (s) |
|---|---|---|
| mean | 0.529 | 0.449 |
| median | 0.472 | 0.392 |
| p90 | 0.808 | 0.729 |
| max | 0.866 | 0.789 |

Compared to the same 9 events under the old 31-TRF robust architecture
(`results/reference_robust_9events.json`): mean wall 15.27s, mean CPU
31.39s. **~29x wall speedup, ~70x CPU speedup** (the CPU gap is larger
because the old architecture pays Python-import overhead 4 separate times
per event, once per H0 coordinate-mode subprocess; the new architecture
needs only one mode, one process, for both fits).

**Preliminary serial-throughput projection** (naive extrapolation from
these 14 measured events -- NOT a measured parallel-throughput sweep; P1/P2
benchmarking is deferred until requested, per the earlier stop rule, and
would need a much larger sample for reliable p90/p95 given how heavy-tailed
single-TRF wall time can be, per the §5a outlier):

- serial, single core: `1e6 x 0.529s ≈ 147 hours ≈ 6.1 days`.
- at 16 cores (naive linear scaling, unverified): `≈ 9.2 hours`.
- both comfortably inside the `1e6/(7*24) ≈ 5952 events/hour` 1-week
  target even before any real parallel-efficiency measurement -- unlike the
  old architecture, which the feasibility audit showed could not even
  complete 64% of events.

##### 7. Scope notes

- Development/reference fitting (`validation/bounds_convergence/`,
  `validation/bounds_audit/`), the H0 null-calibration sample, and the
  1M-event Sedighe population production run remain three separate,
  distinct things. Nothing here launches or sizes any of them; the
  H0-calibration sample size and the actual production LRT threshold are
  separate decisions driven by alpha/tail-precision requirements, not
  touched by this validation.
- No bounds, starts, or selection policy were changed to produce any of
  the above numbers. No fix for the row-451245 failure mode is proposed or
  implemented here, per the stop rule.

### Two minimal numerical safeguards on the 2-fit baseline

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/NUMERICAL_SAFEGUARDS.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Two minimal numerical safeguards on the 2-fit baseline

Tests whether the frozen 2-fit architecture (`TWO_FIT_ARCHITECTURE.md`) can
stay `2 nominal fits + rare/conditional objective safeguards` rather than
reverting to unconditional multistart. No bounds, starts, or the nominal
policy itself were changed; both safeguards are strictly conditional on an
explicit diagnostic of the nominal result, and each fires at most once per
fit/event. Implementation: `numerical_safeguards.py`,
`run_one_fit_full.py` (full `fit.fit_results` incl. `optimizer_nfev`,
`optimizer_njev`, `optimizer_status`, `optimizer_message`,
`optimizer_optimality`, `optimizer_active_mask` for every fit -- not the
trimmed dict `core.run_one_fit` returns), `run_two_fit_with_safeguards.py`.

##### Safeguard 1: same-point continuation

Trigger: `optimizer_optimality` non-finite or `> 0.05` (the
`polish_optimality_threshold` already used historically for `old_final`).
Exactly one continuation TRF from the nominal fit's own final vector, same
model/objective/`production_candidate` bounds, all parameters free,
stricter tolerances (`xtol=ftol=1e-12, gtol=1e-10` vs the nominal
`1e-8/1e-8/1e-8`), no new physical seed. Kept only if it does not worsen
chi2.

##### Safeguard 2: nested H1 rescue

Trigger: `chi2_H1 > chi2_H0 + 1e-6` after safeguard 1. Exactly one
additional H1 TRF, initialized at the (possibly continuation-repaired) H0
solution embedded with `piEN=piEE=0`, all six H1 parameters free, standard
tolerances. Final H1 = `min(current H1, rescue H1)`.

##### Row 451245 (the headline case): is it repaired by premature-termination logic alone?

**Yes, essentially exactly.** Before -> after continuation:

| | chi2 | optimality | termination |
|---|---|---|---|
| H0 nominal | 247402.591 | 15964.75 | -- |
| H0 continuation | **1513.406** | 160.83 | `xtol` termination condition satisfied |
| H1 nominal | 334.7704 | 14.69 | -- |
| H1 continuation | 334.7704 (~unchanged) | 0.0857 | `ftol` termination condition satisfied |

H0 continuation moved the parameters by `Δt0=+92.1d, Δu0=-2.28, ΔtE=-944.2d,
Δrho=-0.904` from the bad nominal point -- large displacement confirming the
nominal fit was genuinely stuck far from its own achievable optimum, not
merely at a slightly-off point. Final `chi2_H0=1513.4064` matches the
robust-reference `h0_final_chi2=1513.4066` (diff `-0.0002`) almost exactly,
and `chi2_H1=334.7704` matches the reference `334.7704` (diff `+0.0001`).
**Caveat**: chi2 converged to (essentially) the reference value, but the
formal `optimizer_optimality` criterion did NOT drop below 0.05 even after
continuation (160.8 for H0) -- one continuation pass repairs the
practical/scientific result here, but does not generally certify strict
gradient-optimality convergence (see below).

##### Rerun of both frozen samples, with safeguards

`results/two_fit_safeguards_h1generated_9events.json` (n=9, H1-generated),
`results/two_fit_safeguards_h0generated_5events.json` (n=5, H0-generated).

###### 1. How many events needed same-point continuation

**Nearly all, at the 0.05 threshold -- not rare in practice.**
`continuation_h1` fired on **14/14** events (every H1 fit, both regimes).
`continuation_h0` fired on **12/14** events (all except 885956, 498910,
whose nominal H0 fit already had optimality `<0.05`). For most of these,
chi2 barely moved (e.g. row 929641 H1: `441.873509 -> 441.873358`) --
continuation is triggering on a strict optimality bar that the
`production_candidate` wide-domain fits routinely miss even when chi2 is
already stable, not only in genuinely broken cases like 451245. Even after
one continuation pass, final optimality stays well above 0.05 for most
events (e.g. row 42385: `25650` after continuation) while chi2 itself is
stable -- suggesting the 0.05 threshold (calibrated originally for
`old_final`'s narrow truth-relative bounds) may not be a well-calibrated
convergence criterion under the much wider `production_candidate` domain.
This is reported as an open question, not resolved here.

###### 2. How many events needed nested H1 rescue

**4/14 (28.6%)**: rows 769381, 8681 (H1-generated) and 885956, 498910
(H0-generated) -- exactly the 4 events that had `chi2_H1 > chi2_H0` in the
nominal (pre-safeguard) run. This is a small, genuinely rare-condition
subset, triggering exactly on the diagnosed pathology and nothing else.

###### 3. Average actual TRF/event, including rescues

- H1-generated (n=9): mean **4.22** TRF/event (nominal 2 + continuation on
  both fits for 7/9 events, + rescue for 2/9).
- H0-generated (n=5): mean **4.00** TRF/event.
- Combined (n=14): mean **4.14** TRF/event -- almost exactly double the
  nominal 2, dominated by continuation firing on nearly every fit rather
  than by rescue (which stayed rare, 4/14).

###### 4. Is row 451245 repaired?

**Yes** -- see above. Chi2 and the LRT match the robust reference to
within `~1e-4`, via continuation alone, no new physical seed. Not repaired
in the sense of driving `optimizer_optimality` under the 0.05 threshold.

###### 5. Does any final LRT remain significantly negative?

**No.** All 4 events that had a negative nominal `Delta_chi2_LRT`
(769381: -1.32, 8681: -1.76, 885956: -19.70, 498910: -15.89) are resolved
to small positive values by the nested rescue: 0.371, 1.063, 0.441, 1.412
respectively -- consistent with H1 nesting H0 (a correctly converged
comparison should never show negative LRT). `still_significantly_negative`
is `False` for every one of the 14 events in the final audit.

###### 6. LRT difference vs the old robust reference (paired, n=9, H1-generated)

| row | TRF | Δχ² safeguarded | Δχ² reference | diff |
|---|---|---|---|---|
| 929641 | 4 | 0.399 | 3.804 | -3.405 |
| 835459 | 4 | 131.667 | 131.667 | -0.0001 |
| 378870 | 4 | 2.181 | 3.010 | -0.829 |
| 395956 | 4 | 1326.788 | 1024.982 | +301.806 |
| 769381 | 5 | 0.371 | 0.067 | +0.305 |
| 893531 | 4 | 23.292 | 10.145 | +13.147 |
| 42385 | 4 | 255.689 | 91.978 | +163.711 |
| 8681 | 5 | 1.063 | 1.063 | +0.0001 |
| 451245 | 4 | 1178.636 | 1178.636 | -0.0002 |

- **bias (mean diff) = 52.75**, **median diff = 0.0001** -- the median is
  now essentially exact (three events, including the former 451245
  outlier, match the reference to ~1e-4); the mean is still pulled by a
  few genuine basin-difference cases, not numerical failures.
- **p90 abs diff = 191.33, p95 abs diff = 246.57, max abs diff = 301.81**
  (row 395956).
- The remaining sizeable diffs (395956, 42385, 893531) are **not** the
  optimizer-failure pathology from before -- both H0 and H1 report
  `status=success`, and for 395956 specifically the H1 side matches the
  reference almost exactly (362.798 vs 362.798); the discrepancy is
  entirely on H0, where the single morphology-seeded start (chi2=1689.6)
  landed in a measurably worse local optimum than the robust reference's
  truth-anchored, differently-coordinatized search (chi2=1387.8, strategy
  `log_rho/truth/0.1`). This is a genuine single-start-vs-multistart basin
  gap for the (deliberately truth-blind) wrong-model fit, not a numerical
  bug -- exactly the kind of residual risk the stop rule is meant to
  surface for a scientific judgment call, not something to patch here.
- Classification at the same illustrative (non-final) threshold=9.0 is
  unchanged for all 9 events (0/9 reclassified), same as the nominal run.

###### 7. Runtime, including conditional rescues

14 events, one process, physical mode, `production_candidate` bounds:
mean wall **0.94s**/event (batch: 9 events in 8.7s, 5 events in 4.4s ->
`13.1s / 14 = 0.936s` combined), roughly **1.8x** the pure-nominal 2-fit
runtime (0.53s/event) -- consistent with the ~2.07x average TRF-count
increase (4.14 vs 2). Still **~16x** faster wall-time than the old 31-TRF
robust architecture's 15.27s/event mean on the same 9 reference events.

##### Conclusion

The catastrophic row-451245 failure is fully explained and repaired as
premature numerical termination, via same-point continuation alone -- no
new physical seed was needed. The negative-LRT pathology (4/14 events) is
fully resolved by the nested H1 rescue in every observed case. Both
safeguards fire on an explicit, narrow diagnostic condition, not
unconditionally -- rescue in particular stays genuinely rare (28.6%,
exactly the pathological subset). Continuation, however, fires far more
often than "rare" at the inherited 0.05 optimality threshold (14/14 and
12/14), though for most of those events it changes chi2 negligibly; this
suggests the threshold itself (inherited from a different, narrower-bounds
context) may need recalibration for `production_candidate`'s wider domain
-- an open question, not resolved or acted on here. The remaining LRT
differences against the robust reference (median ~0, but with real
outliers up to ~302) are, on inspection, genuine single-start-vs-multistart
local-optimum gaps for the truth-blind wrong-model fit, not numerical
failures -- whether that residual gap is scientifically acceptable is the
judgment call the stop rule asks for, not something resolved by this
experiment.

### Final frozen fit policy

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/FINAL_POLICY.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Final frozen fit policy

Implementation: `final_policy.py` (`run_final_policy`). Supersedes
`fit_two_policy.py` as the production candidate; `fit_two_policy.py` and
`numerical_safeguards.py` remain as-is (used internally / preserved as
validation history for the continuation experiment).

##### 1. Nominal architecture -- 1 H0 TRF + 1 H1 TRF per event

```
H0 = FSPL, no parallax:      (t0,u0,tE,rho)
H1 = FSPL + annual parallax: (t0,u0,tE,rho,piEN,piEE)
```

| generating model | H0 fit start | H1 fit start |
|---|---|---|
| H0-generated | truth `(t0,u0,tE,rho)` | morphology seed `(t0,u0,tE,rho)`, `piEN=piEE=0` |
| H1-generated | morphology seed `(t0,u0,tE,rho)` | truth `(t0,u0,tE,rho,piEN,piEE)` |

Bounds: `production_candidate` throughout (truth-independent absolute
`u0,tE,rho,piEN,piEE`; data-driven `t0`). No `old_H0` bridge, no
`old_final`, no oracle multistart, no coordinate-mode multistart, no
Fisher/scouting -- all abandoned as production components (preserved as
validation history in `bounds_convergence/` and the earlier
`production_profiling/` commits).

##### 2. Numerical safeguard policy (v2, corrected 2026-09-15)

Two AUTOMATIC, conditional safeguards are adopted -- both fire only on an
explicit per-fit diagnostic, neither is unconditional multistart:

###### Safeguard 1 (adopted): same-point continuation on catastrophic false convergence

Trigger: reduced chi2 (`chi2/dof`, using only that fit's own photometry
point count and parameter count -- no reference/other model needed)
`> CHI2_DOF_SANITY_THRESHOLD = 50.0`. Neither `optimizer_optimality` nor
`optimizer_nfev`/`njev` separates catastrophic false convergence (row
451245: `chi2=247402.6, optimality=15965, nfev=17`) from ordinary valid
fits -- across 74 fits inspected across three independent samples,
optimality legitimately ranges `0.001-32630` and nfev `5-159` on fits with
completely normal chi2. Reduced chi2 does separate cleanly: **0.75-4.46**
across every non-catastrophic fit inspected, vs `778.0` (row 451245,
before continuation) and other catastrophic cases found since -- 3
orders of magnitude clear.

When triggered: run exactly ONE same-point continuation (same model,
same objective, same `production_candidate` bounds, all parameters free,
stricter tolerances, no new physical seed); keep if it does not worsen
chi2. This is the same mechanism validated in `NUMERICAL_SAFEGUARDS.md`
that repaired row 451245 without any new physical seed.

**Measured trigger rate and cost**: on the 25-event basin-gap sample
(`results/final_policy_v2_h1generated_25events.json`), triggered on
**3/25 = 12%**, always on H0, never H1; average TRF/event rises 2.16 ->
2.28. **2/3 fully repaired** (451245: `chi2 247402.6 -> 1513.4`, matching
the robust reference to ~1e-4; 848426: `chi2 30784.5 -> 74.9`); **1/3
(row 793762) stayed flagged** (`chi2 18942.90 -> 18942.89`, displacement
~0 -- a genuine local-minimum trap, not premature termination). On the
larger, independent 100-event basin-validation sample
(`results/final_policy_h1basinvalidation_100events.json`,
`BASIN_GAP_VALIDATION.md`): triggered on **13/100 = 13%** (always H0,
consistent with the smaller sample), and **7/100 = 7% remained flagged
after continuation** -- i.e. continuation resolves roughly half of
triggered cases, the rest are genuine local-minimum traps that stay
flagged for downstream review, not silently accepted. Nested rescue did
not fire at all in this particular 100-event sample (0/100) -- sample
variance, consistent with its 16-58%-depending-on-regime range measured
elsewhere.

**NOT adopted**: `optimizer_optimality > 0.05` as a general continuation
trigger (`NUMERICAL_SAFEGUARDS.md`: fires on 14/14 H1 and 12/14 H0 of ALL
nominal fits while usually changing chi2 negligibly -- not exceptional
under `production_candidate`'s much wider domain than the narrow-bounds
context `0.05` was calibrated for).

###### Safeguard 2 (adopted): nested-model-consistency rescue

Runs AFTER safeguard 1 settles (using whatever chi2 that leaves). Trigger:
`chi2_H1 > chi2_H0 + epsilon_numeric` (`epsilon_numeric=1e-6`). One
additional H1 TRF initialized at the final H0 solution embedded with
`piEN=piEE=0`, all six H1 parameters free; retain
`min(current_H1, rescue_H1)`. Fires on 16% (H1-generated,
`PRODUCTION_PROFILING_FINAL.md`) to 58% (H0-generated,
`H0_CALIBRATION.md`) of events depending on regime and fully resolves
every negative-LRT case observed in both regimes.

##### Failure-handling rule (frozen, applies identically to H0-calibration and H1-production events)

1. Nominal 2 fits (truth-start for the matching model, morphology-seed
   start for the other).
2. **If either fit's reduced chi2 > 50**: run exactly 1 same-point
   continuation for that fit (automatic). Keep if it does not worsen
   chi2.
3. **If `chi2_H1 > chi2_H0 + 1e-6`** (after step 2): run exactly 1 nested
   H1 rescue TRF (automatic). Retain the minimum.
4. Recompute `sanity_flags` on the settled H0/H1. **If still flagged
   after step 2** (e.g. row 793762): the event is NOT silently accepted
   as a normal result -- it is logged with `sanity_flags[model].flagged
   = True` for batch-level review (exclude / manual re-run / accept with
   caveat is a downstream, per-population decision, not made
   automatically here). This is the only case requiring any human
   attention; it does not block automatic pipeline completion.
5. **If `morphology_seed_from_curves` returns `None`** (not measurable):
   the affected fit is skipped -- never given a fallback value, never
   given truth. The event is recorded with
   `estimator_failure="morphology_not_measurable"`, excluded from any
   `Delta_chi2_LRT`/classification statistic (there is no chi2 to
   compare), but counted in the total processed population for an
   explicit failure-rate metric (measured: 1/60 = 1.7%,
   `H0_CALIBRATION.md`). Identical rule, identical code path, whether the
   event is part of H0 calibration or H1 production -- no special-casing.

Total: 2-4 TRF/event depending on which safeguards fire; no unconditional
multistart anywhere; no step in this list requires manual intervention to
complete the pipeline for a given event (step 4's flag is advisory,
attached to the output, not a blocking gate).

### Production-feasibility audit of the frozen `old_final` H1 legacy producer

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/FEASIBILITY_AUDIT.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Production-feasibility audit of the frozen `old_final` H1 legacy producer

Status: **STOP before P1/P2 throughput profiling.** Full event-level and
within-event parallel-throughput profiling (originally planned as the next
step after the serial baseline) is deferred pending resolution of the
finding below. This is a feasibility finding, not a fitter retune — no
bounds, starts, or selection policy were changed to produce it.

##### Trigger

The serial baseline (5 events, `results/serial_baseline_5events.json`)
crashed in Stage 3 (H1) on 3/5 events (412859, 815061, 609457), all with
the same uncaught `ValueError` from `fit_lc.validate_initial_guess_inside_bounds`
on the `rho` parameter, before any H1 TRF ran. This audit checks whether
that 60% rate was representative or an unlucky draw, using only the
minimum diagnostic needed (no H1 TRF at all).

##### Method

For each of the 25 frozen profiling-sample events:
1. load/setup,
2. the frozen `old_H0` bridge exactly as defined (1 real TRF; reused from
   an existing `results/pipeline_stage_json/{row}_bridge.json` for the 5
   events that already had one from the serial baseline / smoke test — 20
   fresh bridge TRFs run here),
3. resolve the exact `old_final` H1 bound specs
   (`configs/validation/lrt_benchmark/FAST.json`'s H1 block: `t0`/`u0`
   center-width around truth, `tE`/`rho` "relative" type with `frac=1.0`)
   using `fit_lc.resolve_bound_spec` itself — not a reimplementation,
   centered on truth (matching `fit_lc.apply_custom_bounds` /
   `_center_for_parameter`, which centers on `fit_params` = the event's
   true parameters in this pipeline),
4. check the bridge vector against those bounds directly (equivalent to
   `validate_initial_guess_inside_bounds`, but checking every parameter
   independently instead of stopping at the first failure, so partial
   failure classes are visible).

Zero H1 TRF calls were run. Script: `audit_old_final_feasibility.py`.
Raw per-event output: `results/old_final_feasibility_audit_25events.csv`.

##### Result

| | |
|---|---|
| N audited | 25 |
| Executable (PASS) | 9/25 = **36.0%** |
| Would crash before any `old_final` TRF (FAIL) | 16/25 = **64.0%** |

Failure-class breakdown (of 25):
- PASS: 9
- `rho_only` invalid: 14
- `both_tE_rho` invalid: 2
- `tE_only` invalid: 0
- any other parameter (`t0`, `u0`) invalid: 0 (`t0`/`u0` bridge bounds are
  identical to the `old_final` bridge-centered bounds by construction, so
  they can never be the cause)

`bridge_rho / truth_rho` ratio distribution:
- FAIL group (n=16): median 575.8x, min 18.9x, max 42,411x — bridge `rho`
  always **overshoots** truth, often by 2-4 orders of magnitude.
- PASS group (n=9): median 0.0086x, min 7.4e-5x, max 0.48x — bridge `rho`
  always stays at or below truth.

The separation is essentially clean: since the truth-relative `rho` bound
is `[1e-7, 2×truth_rho]`, failure requires only `bridge_rho > ~2×truth_rho`
— and this happened in 16/25 sampled events, at magnitudes far beyond the
threshold (median 575x over).

`bridge_tE / truth_tE` stays close to 1 in nearly every event (0.37x-1.78x
range) except the 2 `both_tE_rho` cases (2.94x, 3.39x, against a `[0.1,
2×truth_tE]` bound) — `tE` divergence is rare and always co-occurs with
severe `rho` divergence, never occurs alone.

**Was the 3/5 (60%) serial-baseline crash rate representative?** Yes —
64.0% on the full N=25 audit is consistent with it, if anything slightly
higher. Not an unlucky draw.

##### Minimal architectural inconsistency identified

The frozen `old_final` legacy producer combines two conventions that are
individually reasonable but jointly inconsistent:

1. **Initialization convention**: every grid candidate's `(t0,u0,tE,rho)`
   is embedded at the `old_H0` bridge's own best-fit estimate — an
   independent, truth-blind estimate from fitting the misspecified
   (no-parallax) FSPL model under wide bounds (`rho∈[1e-7,10]`).
2. **Bound convention**: the same candidates' `tE`/`rho` bounds are
   resolved as `"relative"` (`fit_lc.resolve_bound_spec`), which centers
   on **truth**, not on the initial guess — giving a narrow
   `[1e-7, 2×truth_rho]` band that assumes the starting point is already
   close to truth.

Nothing enforces agreement between (1) and (2). The well-known FSPL
finite-source/blend-flux degeneracy routinely lets an unparallaxed H0 fit
inflate `rho` to (partially) absorb an unmodeled long-timescale asymmetric
(parallax) distortion, so the bridge's `rho` has no reliable tendency to
stay within a factor of 2 of truth. When it doesn't, `fit_lc.
validate_initial_guess_inside_bounds` raises before the first of the 10
grid TRFs even starts.

This is not a profiling-harness artifact: the real production driver
(`install_h1_parallax_grid_multistart_runtime_patch` in
`run_lsstmonts_catalog_hidden_parallax.py`) wraps the per-candidate
`base_multi(...)` call only in `try/finally` (to reset a module-global
flux-embedding context), with **no `except`** — so this same uncaught
`ValueError` would abort the whole event's H1 stage in real production,
not just this audit.

##### Explicitly not done here

Per the audit's scope: bounds were not changed, starts were not clipped,
the bridge was not replaced, `old_final` was not modified, no fallback
behavior was invented, and no new basin/hybrid strategies were tried. A
start outside bounds is marked invalid here exactly as the current
production code would treat it (uncaught crash).

##### Decision

Incompatibility is **non-negligible** (64%). Per the agreed stop rule,
event-level (P1) and within-event (P2) parallel-throughput profiling are
**deferred** — running them now would either measure a majority-failing
pipeline or require inventing a policy for how to treat crashed events
that was never authorized. Resolving the initialization/bound-convention
inconsistency above is an architectural decision for the user to make; no
fix is proposed or implemented here.

### Independent wrong-model basin-gap validation

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/BASIN_GAP_VALIDATION.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Independent wrong-model basin-gap validation

##### STATUS: NOT NEGLIGIBLE -- STOP, per the pre-agreed stop rule

The expanded, independent N=100 validation below found clean (chi2-
sanity-unflagged), classification-changing basin gaps in the
**false-detection direction at ~10-14% of clean events** across the
entire plausible calibration threshold range (4-25), 95% CI lower bound
never below ~5%. **This is not negligible.** Per the pre-agreed rule:
"If they are not negligible, STOP and report. Do not automatically
resurrect 15-start H0." This document reports the finding; no
architecture change is made here. The only pre-authorized next step (one
additional deterministic truth-blind H0 start, tested separately) has
NOT been implemented -- that is a decision for the user to authorize.

##### Method (N=100, independent of every other sample used in this project)

- **Candidate**: `final_policy.py` v2 (2-4 TRF/event, truth start for the
  generating model, morphology-seed start for the other, both adopted
  safeguards), on a NEW frozen H1-generated sample, seed 838383, zero
  overlap with development, extreme100, the 25-event profiling sample, or
  any H0-generated sample (`results/h1_basin_validation_sample_frozen.csv`,
  verified programmatically before use). Nothing was retuned on this
  sample. `results/final_policy_h1basinvalidation_100events.json`.
- **Reference**: the same `old_final`-free, 20-TRF controlled4 robust
  multistart used for the earlier n=25 check (1 bridge + 15 H0 strategies
  across 4 coordinate modes + 4 controlled H1 starts), run on the SAME
  100 events. `results/robust_reference_controlled4_h1basin_100events.json`.
- Analysis: `analyze_basin_validation.py`,
  `results/basin_gap_validation_100events.csv`.

##### Basin-gap distribution

n=100, all valid (0 `morphology_not_measurable`). **7/100 (7%)** triggered
the frozen policy's own chi2-sanity flag (reduced chi2 > 50) -- these are
excluded from the classification analysis below exactly as the policy's
own failure-handling rule intends (flagged for review, not silently used
in a detectability decision); see `FINAL_POLICY.md`.

Clean (unflagged) n=93: mean diff = 365.2 (dominated by a few huge
gaps), **median diff = 0.34** (typical-case agreement remains good),
p90 abs diff = 514.6, p95 abs diff = 1980.5, max abs diff = 8259.9.

##### Classification disagreement vs threshold grid (clean events only, n=93)

| threshold | false_detect (simple>=thr, ref<thr) | opposite (simple<thr, ref>=thr) | total | fraction | 95% CI |
|---|---|---|---|---|---|
| 2 | 3 | 1 | 4/93 | 4.3% | [1.2%, 10.6%] |
| 3 | 4 | 7 | 11/93 | 11.8% | [6.1%, 20.2%] |
| 4 | 8 | 4 | 12/93 | 12.9% | [6.8%, 21.5%] |
| **5** | **9** | **3** | **12/93** | **12.9%** | **[6.8%, 21.5%]** |
| 6 | 9 | 4 | 13/93 | 14.0% | [7.7%, 22.7%] |
| **7** | **10** | **0** | **10/93** | **10.8%** | **[5.3%, 18.9%]** |
| 8 | 12 | 1 | 13/93 | 14.0% | [7.7%, 22.7%] |
| **9** | **11** | **0** | **11/93** | **11.8%** | **[6.1%, 20.2%]** |
| 12 | 12 | 0 | 12/93 | 12.9% | [6.8%, 21.5%] |
| 16 | 11 | 0 | 11/93 | 11.8% | [6.1%, 20.2%] |
| 20 | 13 | 0 | 13/93 | 14.0% | [7.7%, 22.7%] |
| 25 | 13 | 0 | 13/93 | 14.0% | [7.7%, 22.7%] |

**Across the entire plausible calibration interval (threshold 4-9,
`H0_CALIBRATION.md`'s alpha=5-10% region lands around 4.7-5.9): 9-12/93
clean events (~10-13%) disagree, essentially ALL in the false-detection
direction** (`simple>=threshold, reference<threshold` -- the simplified
policy claims detection where a robust search does not). The opposite
(conservative) direction is small and inconsistent (0-7, no clear
pattern), confirming the directional bias found in the n=25 sample: this
is not symmetric threshold noise, it is a one-sided inflation of
`Delta_chi2_LRT`.

**Material disagreement (|diff| > 5), independent of any threshold**:
**30/93 = 32.3%** of clean events (95% CI [22.9%, 42.7%]).

##### Root cause, confirmed at n=100 exactly as at n=25

Every large disagreement traces to the same mechanism: the H1
(truth-seeded, correctly-specified) side matches the robust reference
closely, while the H0 (morphology-seeded, wrong-model) side lands in a
measurably worse local optimum that a 15-strategy/4-coordinate-mode
search finds and a single morphology start does not. Three representative
clean (unflagged, reduced chi2 well under 50) cases:

| row | chi2_H0 (simple) | reduced chi2 | reference chi2_H0 (strategy) | chi2_H1 (simple) | reference chi2_H1 |
|---|---|---|---|---|---|
| 236102 | 3396.2 | 10.5 | 311.2 (`log_te/truth/0.01`) | 308.1 | 308.1 (`truth_half_piE`) |
| 114675 | 2082.3 | 7.4 | 266.8 (`physical/truth/0.1`) | 263.2 | 261.4 (`H0_NESTED_piE_0`) |
| 788605 | 1912.7 | 17.9 | 109.5 (`log_rho/old_H0/0.01`) | 108.9 | 107.0 (`truth_mirror_u0_piEN`) |

**Important refinement of the sanity-flag's coverage**: these three (and
most of the classification-flipping disagreements) have reduced chi2 in
the **7-18 range** -- clearly elevated above the normal 0.75-4.5 band,
but well under the `CHI2_DOF_SANITY_THRESHOLD=50` used for catastrophic
false convergence. **The chi2-sanity flag catches only the most extreme
failures; it does not catch, and was never intended to catch, this
"medium-severity" basin-gap band, which is exactly where most of the
classification-flipping disagreements live.** This is a distinct failure
mode from the catastrophic false-convergence cases in `FINAL_POLICY.md`
-- these are stable, converged (`optimizer_success=True`, plausible
reduced chi2 for a merely-imperfect fit), just landing in a real, wrong,
local optimum relative to what a multistart search reaches.

##### Verdict

**Not negligible.** Per the stop rule: STOP here. The 2-fit architecture,
as currently specified (single deterministic morphology-seed start for
the wrong model), produces classification-changing, false-detection-
direction disagreements on the order of 10-14% of clean events across the
entire plausible operating threshold range -- this would materially
inflate any power/detectability estimate computed from the 1M
H1-generated production run relative to what a robust search would find,
exactly the concern raised in the corrected interpretation above (this
document's earlier version, now superseded).

**Not resolved here.** Per the stop rule, no fitter redesign was
attempted. The only pre-authorized next step -- at most one additional
deterministic, truth-blind H0 start -- has NOT been implemented; it would
need its own separate test (does adding it reduce the false-detection
rate above to a negligible level, at what TRF cost) before being
considered for adoption.

### Demonstration 1: identify H0 basin-risk (development only)

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/basin_risk_trigger/BASIN_RISK_TRIGGER_DEVELOPMENT.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/basin_risk_trigger/`. Added 2026-09-15.*

#### Demonstration 1: identify H0 basin-risk (development only)

**STOP.** Selective adaptive refitting is not sufficiently supported by
the tested production-safe diagnostics on this development set. No
individual diagnostic and no tested small combination reaches high
dangerous-case recall at <=20% activation (best single feature: 20-40%
worst-case recall across the 5-25% activation range; best combination:
53.3% recall, but only at 45.2% actual activation -- more than double
the 20% budget). This is a development-only, N=93 result on the
now-repurposed N=100 sample; no second H0 start is implemented; no new
holdout is generated. See §14 for the exact stop-rule statement and
what is/is not done next.

##### Sample-status change

The N=100 H1-generated sample used for the corrected basin-gap
validation (`BASIN_GAP_VALIDATION.md`) is now a DEVELOPMENT SET for
trigger design. It must not later be presented as independent validation
of any adaptive policy that uses a trigger selected here -- a fresh
H1-generated holdout will be required before that.

##### 1. Label definitions (frozen before any feature analysis)

```
D_s = Delta_chi2_LRT from the current final policy (final_policy.py v2)
D_r = Delta_chi2_LRT from the old_final-free controlled4 robust reference
```

Primary label:

```
dangerous = (D_r < 9) and (D_s >= 4) and (D_s > D_r)
```

equivalently: exists tau in [4,9] such that D_s >= tau > D_r -- the cheap
policy would claim detection at some plausible threshold for which the
robust reference would not.

Secondary labels (NOT the optimization target):
```
large_gap_abs = abs(D_s - D_r) > 5
large_gap_up  = (D_s - D_r) > 5
```

**`[4,9]` is a provisional development operating range, not the final
scientifically adopted threshold interval** (alpha has not been
scientifically frozen -- `H0_CALIBRATION.md`). The trigger characterized
here is demonstrated only for dangerous crossings inside `[4,9]`; if the
eventual calibrated threshold lands outside this interval, dangerous-case
recall must be re-evaluated before any production use.

##### 2. Population (§0 of the task)

Development population: the **93 clean/unflagged** events, i.e.
`post-continuation chi2nu_h0 <= 50` under the ALREADY-frozen catastrophic
sanity mechanism (`FINAL_POLICY.md`). The 7 already-flagged events are
excluded from every activation-rate denominator, recall calculation,
trigger-selection step, and bootstrap -- reported separately, audit-only,
below.

- development n = 93, dangerous = **15** (16.1%), large_gap_abs = 30,
  large_gap_up = 28.
- dangerous event ids: 229716, 520062, 324312, 704717, 97760, 790880,
  788605, 909986, 963300, 236102, 798179, 837177, 159493, 114675, 703006.

###### Excluded (catastrophic, chi2-sanity-flagged) events -- audit only

| event_id | D_s | D_r | dangerous | large_gap_abs | large_gap_up | chi2nu_h0 |
|---|---|---|---|---|---|---|
| 631745 | 21635.3 | 2976.1 | False | True | True | 69.19 |
| 553869 | 18650.7 | 18650.4 | False | False | False | 233.99 |
| 463414 | 34825.2 | 34648.2 | False | True | True | 95.36 |
| 632725 | 26121.6 | 0.5 | **True** | True | True | 74.48 |
| 585618 | 105699.8 | 213.0 | False | True | True | 755.90 |
| 190719 | 13335.4 | 13335.6 | False | False | False | 107.53 |
| 486919 | 30847.98 | 25965.0 | False | True | True | 110.75 |

`excluded_from_development=True` for all 7; none contribute to any
metric above. (Row 632725 IS technically `dangerous` by the label
formula -- included here for full transparency, per the task's explicit
instruction to report labels for excluded events, but per §0's rule it
plays no role in trigger development: it is already caught by the
existing catastrophic mechanism regardless of any new trigger.)

##### 3. Leakage audit

Every candidate feature is computable from: the observed light curve,
the truth-blind morphology seed, and the nominal/continuation-repaired
H0 fit (which is itself already part of the frozen, pre-decision
pipeline). None uses truth, the robust reference, its chi2, its strategy
identity, or the development labels. Full table in
`feature_safety_audit.csv`; every row is `production_safe=True`,
`truth_reference_leakage=False`. The H1 fit was deliberately not used as
a predictor (per instruction "prefer initially NOT to use the H1 fit").

| feature | production_safe | source | leakage |
|---|---|---|---|
| chi2nu_h0 | True | H0 fit chi2 + own point/param count | False |
| morph_mismatch | True | morphology seed (already frozen) | False |
| dlogtE, dlogrho, du0, dt0_over_tE | True | H0 seed vs H0 fit params | False |
| d_bounds, h0_bound_active | True | H0 fit params + production bounds | False |
| R_max_resid, T25/T50/T75_resid, A_resid | True | H0 fit standardized residuals | False |
| dw_stat | True | H0 fit standardized residuals | False |
| logkappa_J | True | H0 fit Jacobian at solution | False |

##### 4. Exact feature definitions

###### dof_H0 / chi2nu_h0

Reused verbatim from `final_policy.py`: `dof_H0 = max(1, n_points - 4)`,
`n_points` = total photometric points across all bands with data
(`final_policy.n_photometry_points`), `4` = the H0 nonlinear parameter
count (`t0,u0,tE,rho`) -- profiled source/blend flux parameters are
excluded (analytically profiled out by the frozen `bounded_flux_profile`
patch, never counted as free parameters). `chi2nu_h0 = chi2_H0 / dof_H0`,
kept continuous; the existing catastrophic threshold (50) is NOT assumed
relevant here and was not used to pick a new cutoff.

###### morph_mismatch

The existing, already-frozen `morphology_seed_from_curves(curves)
["mismatch"]` -- the FSPL dimensionless-lookup nearest-match residual
already computed operationally by the morphology estimator. Not
modified, not retuned, not rebuilt.

###### Seed-displacement features

```
dlogtE      = abs(log(tE_fit / tE_seed))
dlogrho     = abs(log(rho_fit / rho_seed))
du0         = abs(u0_fit - u0_seed)
dt0_over_tE = abs(t0_fit - t0_seed) / tE_fit
```
`_seed` = the morphology seed; `_fit` = the (possibly continuation-
repaired) final H0 solution. 0/93 non-finite/invalid in this sample (all
`tE,rho > 0` by construction of the production bounds).

###### Distance to bounds

The production fitter, in the frozen `physical` TRF coordinate mode,
optimizes `t0,u0,tE,rho` directly in raw physical units (no internal
log-transform); `x_scale='jac'` only affects the optimizer's internal
trust-region step scaling, not the parameterization itself. For this
diagnostic (defined before looking at any label), bound distance is
normalized **in log-scale for `tE,rho`** (bounds span 6-7 orders of
magnitude: `tE in [0.1,500000]`, `rho in [1e-7,10]`) and **in linear
scale for `t0,u0`** (bounds span a single scale: `t0` is a data-driven
`center +- half_width` window, `u0 in [-10,10]`):
```
linear: d = min(x-lo, hi-x) / (hi-lo)
log:    d = min(log(x)-log(lo), log(hi)-log(x)) / (log(hi)-log(lo))
d_bounds = min over the 4 parameters
```
`h0_bound_active` = whether scipy's own `optimizer_active_mask` (from the
already-computed TRF result, not re-derived) has any nonzero entry.
0/93 events had `h0_bound_active=True` in this sample.

###### Standardized residuals

Confirmed exactly (both via the chi2 identity and via scipy's own least-
squares convention): `fit_object.fun` (the residual vector scipy's TRF
returns at the solution) already equals the standardized residual
`r_i = (F_i - F_H0(t_i))/sigma_i` used in chi2 -- verified numerically,
`sum(fun_i^2) == chi2_H0` exactly (`reproduction_chi2_diff=0.0` for all
100 events between a fresh in-memory re-run and the already-frozen
result). No separate sigma_i lookup or re-derivation was needed or
performed.

**Band segmentation** (needed to associate each residual with a time):
confirmed by direct source inspection of `fit_lc.py`'s
`add_rubin_telescopes`/`create_fit_event` that `fit_object.fun`/`.jac`
rows are ordered by telescope-addition order: Roman/W149 first (always
empty in this dataset, contributes 0 rows), then `LSST_BANDS = ["u",
"g","r","i","z","y"]` in that fixed order, skipping empty bands, each
contributing exactly `len(curves[band])` consecutive rows in the same
(already time-sorted, verified) order as the input light curve. Verified
empirically: `len(fun) == n_points` exactly for every event checked.

**Residual morphology** (R_max_resid, T25/T50/T75_resid, A_resid): all
bands pooled into one (time, |residual|) list, sorted by time. Peak =
`argmax(|residual|)`. For each `q in [0.25,0.50,0.75]`: walk outward from
the peak (in time) while `|residual| >= q * R_max_resid`; width = time
from peak to the LAST point still satisfying the threshold (not the
first failing point); a side that reaches the data boundary without
failing is CENSORED (never extrapolated) -- this is the exact same
convention `morphology_extraction.py` already uses for flux-excess
widths (same `q` values, same walk-until-first-failure rule), applied to
standardized residuals instead of flux excess. `T50_resid`/`T75_resid`/
`T25_resid` = `left_width + right_width` only if BOTH sides are
measurable, else missing (not zero, not imputed). `A_resid =
(right_width-left_width)/(right_width+left_width)` only when `T50_resid`
is fully measurable and the sum is nonzero. **T25_resid is audit-only**
(not added to the candidate trigger set without this explicit note).

Coverage note: `T50_resid`/`T75_resid`/`T25_resid` are exactly **0.0**
(not missing) for a large fraction of events (55/93 for `T50_resid`) --
the largest standardized-residual excursion is very often an isolated
single point with both neighbors already below the threshold, so the
temporal-width features are frequently degenerate on this dataset;
`R_max_resid` (peak magnitude) carries most of the residual-based
signal. `A_resid` is missing for 56/93 (60.2%) as a direct consequence.

###### Temporal residual correlation (dw_stat)

Classic Durbin-Watson statistic per band (`sum(diff(r)^2)/sum(r^2)`,
time-ordered within band, no theoretical p-value attached -- used purely
as an empirical ranking feature), combined across bands via a
point-count-weighted average (weight = `n_band-1`, the number of
consecutive pairs each band contributes). A band with `n_band<2`
contributes nothing (not zero) to the combination. `dw_stat` is missing
only if no band has >=2 points -- did not occur in this sample (0/93
missing). Direction: **low value suspicious** (near 0 = strong positive
autocorrelation = systematically trending residuals, a sign of model-
shape misspecification; near 2 = no autocorrelation; near 4 = negative
autocorrelation).

###### Jacobian conditioning (logkappa_J)

`fit_object.jac` at the final H0 solution (shape `(n_points, 4)`,
confirmed via direct inspection), in the raw physical-coordinate
parameterization (mode=`physical`, no internal log-transform; `x_scale=
'jac'` affects only the optimizer's internal step scaling, not the
returned Jacobian's units). `logkappa_J = log10(cond(J))` via SVD singular
values (`s.max()/s.min()`), undefined/unavailable if any singular value
is non-finite or the minimum is <=0. 0/93 unavailable in this sample.

##### 5. Missing-value policy (defined before ranking)

Denominator is always the full 93-event development population.
Default: a missing diagnostic value means the event is **not** triggered
by that diagnostic (its suspicion score is set to `-infinity`, so it can
never enter a top-activation-fraction selection). No feature's coverage
was low enough in this sample to warrant testing "missingness itself" as
a separate risk signal, except implicitly for `A_resid` (60.2% missing,
reported and visible in its results, not elevated to its own diagnostic
since it was not among the primary candidate set to begin with).

##### 6. Table audit

See §2 above for population counts and dangerous-event IDs; see the
Coverage note in §4 for missing rates; `feature_summary.csv` has full
min/median/p90/max per diagnostic. Confirmed: 0 truth or reference-
derived quantity enters any predictor column (§3).

##### 7-8. Recall vs activation, with tie handling (development n=93)

Full tables: `recall_vs_activation_per_feature.csv`. Worst-case recall
(the conservative comparator per instruction) at each budget, best single
feature:

| activation | best single feature | recall (worst-case) |
|---|---|---|
| 5% | dlogrho | 20.0% |
| 10% | morph_mismatch | 20.0% |
| 15% | dlogrho | 26.7% |
| 20% | dlogrho | 33.3% |
| 25% | dlogrho | 40.0% |

`T75_resid` shows a large worst/best-case gap (13.3% vs 60-86.7% at
20-25% activation) because 80/93 events are exactly tied at
`T75_resid=0` -- essentially uninformative once tie-breaking is treated
conservatively, consistent with the coverage note in §4. `abs_A_resid`
(tested as its own diagnostic, magnitude of the ambiguous-sign
`A_resid`) similarly has a large tied group (29/93, from its 60%
missingness) and 0% worst-case recall throughout.

##### 9. Stratified bootstrap (seed=20260915, 2000 resamples, 5-95% interval)

Full table: `bootstrap_recall.csv`. All individual features show wide,
overlapping intervals at every budget (e.g. `dlogrho` at 20%: median
33.3%, CI [13.3%, 53.3%]) -- consistent with only ~15 dangerous positives
in n=93; no individual feature's interval clears anywhere near 80%
recall at <=20% activation.

##### 10. Small combinations (union of top-q-percentile rule, max 2 members)

| combination | per-member q | actual union activation | recall | precision |
|---|---|---|---|---|
| R_max_resid OR morph_mismatch | 20% | 38.7% | 46.7% | 19.4% |
| R_max_resid OR morph_mismatch | 25% | 45.2% | **53.3%** | 19.0% |
| R_max_resid OR dlogtE | 25% | 38.7% | 40.0% | 16.7% |
| R_max_resid OR d_bounds | 25% | 40.9% | 40.0% | 15.8% |
| chi2nu_h0 OR R_max_resid | 25% | 28.0% | 33.3% | 19.2% |

The best-performing combination reaches 53.3% recall, but only by
consuming 45.2% actual activation -- more than double the 20% budget the
whole exercise is meant to respect (an OR-of-two-top-20%-each union
naturally activates well above 20% whenever the two features are not
highly redundant, which is the case here). No combination was found that
reaches high recall within a ~20% actual activation budget.

##### 11. Development success criteria (coarse categories, per instruction)

At <=20% activation: best single feature 20-33.3% recall; best
combination's *20%-target* recall is 46.7% at 38.7% actual activation.
None reach "VERY PROMISING" (all/all-but-one) or "POSSIBLY USEFUL"
(~80%). This falls squarely in **INSUFFICIENT**: no feature or small
combination reaches high recall at <=20% activation; several dangerous
events are missed at every tested budget up to 25%.

##### 12. Explicit separation from Demonstration 2

`D_s2` and `repaired` columns are reserved in
`basin_risk_development_table.csv` but **not populated**. No second H0
start was implemented or run in this task.

##### 13. Outputs

- `basin_risk_development_table.csv` (100 rows: 93 development + 7
  audit-only excluded)
- `feature_safety_audit.csv`, `feature_summary.csv`
- `recall_vs_activation_per_feature.csv`, `bootstrap_recall.csv`,
  `recall_vs_activation_combinations.csv`
- `build_basin_risk_table.py`, `analyze_basin_risk_trigger.py`
- this document

##### 14. Stop-rule conclusion

**Selective adaptive refitting is not sufficiently supported by the
tested production-safe diagnostics on this development set.**

Per the task's explicit stop rule, this is NOT followed by: raising the
allowed activation budget, adding machine learning, tuning further
cutoffs, adding more fitter strategies, implementing multistart for
every event, modifying morphology, using truth/reference-derived
features, generating a new holdout, or implementing the second H0 start.
None of those were done. This document reports the negative result and
stops.

### Scientific policy freeze -- pre-1M-production checkpoint

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/SCIENTIFIC_POLICY_FREEZE.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Scientific policy freeze -- pre-1M-production checkpoint

##### STATUS (2026-09-15): NOT approved for production. STOP per the basin-gap finding.

Commit `52dd116` (this document's first version) was explicitly NOT a
final production approval. Four methodological blockers were raised for
resolution without reopening a general fitter-strategy search:

| # | blocker | resolution |
|---|---|---|
| 1 | basin-gap risk mischaracterized as "absorbed by calibration" | **Corrected.** It is not absorbed; status was OPEN pending data -- `BASIN_GAP_VALIDATION.md` |
| 2 | materiality of the basin gap unknown (n=25 only) | **Measured, N=100 independent sample. NOT NEGLIGIBLE: ~10-14% clean, false-detection-direction classification disagreement across the whole plausible threshold range.** `BASIN_GAP_VALIDATION.md` |
| 3 | alpha=5% picked from what N=59 could resolve | **Corrected.** Alpha is not chosen; N=59 kept as a first-pass reference point only, sample-size-vs-alpha table provided, explicit stop for the user's scientific alpha decision -- `H0_CALIBRATION.md` |
| 4 | failure handling needed an explicit, automatic, production-safe rule | **Defined and measured.** Same-point continuation on `reduced_chi2>50` (adopted, trigger rate measured), nested rescue (already adopted), `morphology_not_measurable` handling rule (identical for calibration and production) -- `FINAL_POLICY.md` |
| 5 | throughput measured fitting-only, not end-to-end | **Corrected.** End-to-end (materialize+gate+fit) measured; the earlier "ready within a week" conclusion is retracted for at least one of two plausible readings of "1M" -- `PRODUCTION_PROFILING_FINAL.md` |

**Per the pre-agreed stop rule, blocker #2's result is decisive: the
basin gap is NOT negligible, so this checkpoint STOPS here and reports,
rather than proceeding to production or auto-adding a second H0 start.**

##### What is frozen as characterized fact (not as a production go-ahead)

| element | current state | doc |
|---|---|---|
| nominal fitting policy | 1 H0 TRF + 1 H1 TRF/event, truth start for the matching model, truth-blind morphology start for the other | `FINAL_POLICY.md` |
| bounds | `production_candidate`, truth-independent absolute `u0,tE,rho,piEN,piEE`, data-driven `t0` | `TWO_FIT_ARCHITECTURE.md` |
| morphology estimator | `morphology_seed_from_curves(curves)`, truth-blind by construction | `TWO_FIT_ARCHITECTURE.md` |
| safeguard 1 (adopted) | same-point continuation on `reduced_chi2>50`; measured trigger rate 12% (n=25), repairs 2/3 catastrophic cases seen, 1/3 (genuine local-min trap) stays flagged | `FINAL_POLICY.md` |
| safeguard 2 (adopted) | nested H1 rescue on `chi2_H1>chi2_H0+eps`; fires 16-58% depending on regime, resolves every negative-LRT case | `FINAL_POLICY.md` |
| `morphology_not_measurable` handling | skip the affected fit, record `estimator_failure`, exclude from LRT stats, count in failure-rate denominator -- identical rule for calibration and production | `FINAL_POLICY.md`, measured 1.7% (n=60) |
| alpha | **NOT chosen.** N=59 first-pass reference point only (q95~5.85, 90% CI [4.67,8.76]); sample-size-vs-alpha table provided for the user's explicit decision | `H0_CALIBRATION.md` |
| calibrated threshold | **NOT finalized** -- depends on the alpha decision above | `H0_CALIBRATION.md` |
| wrong-model basin-gap risk | **NOT negligible**: ~10-14% clean classification disagreement (false-detection direction) across threshold 4-25, on an independent N=100 sample | `BASIN_GAP_VALIDATION.md` |
| end-to-end throughput | fitting alone: ~8000 events/hour/core. End-to-end (materialize+gate+fit): materialization dominates by ~14.7x; the 1-week target is NOT clearly met under either reading of "1M" at any efficiency measured this session | `PRODUCTION_PROFILING_FINAL.md` |

##### Readiness verdict

**NOT ready for the 1M-event production launch.** Two independent,
measured blockers each individually justify holding, before any question
of fitter redesign:

1. The wrong-model single-start basin gap materially changes
   classification for ~10-14% of otherwise-clean events across the whole
   plausible threshold range -- this would bias any power/detectability
   estimate computed from the 1M run. Per the stop rule, do not
   auto-resurrect a 15-start H0 search; the only pre-authorized next
   step (one additional deterministic truth-blind H0 start) is
   unimplemented and untested.
2. Alpha and the final LRT threshold remain unspecified as a matter of
   explicit scientific choice, and end-to-end (not fitting-only)
   throughput does not clearly meet the 1-week target for the more
   demanding of two plausible readings of "1M events."

##### No tag

The `scientific-policy-freeze-v1-2026-09-15` tag on `52dd116` stands as a
historical marker of the (now-corrected) first-pass state; it is
explicitly NOT re-affirmed as a production approval by this document, and
no new tag is created until the basin-gap finding is addressed and alpha
is specified.

### Production-candidate LRT fitting architecture

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/PRODUCTION_CANDIDATE_ARCHITECTURE.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-16.*

#### Production-candidate LRT fitting architecture

##### Scientific objective

The effective TRF scaling is `x_scale='jac'`. This was verified
directly by instrumenting `scipy.optimize.least_squares` along the same
runtime path used by `run_lrt_policy_batch.py`: both the H0 fit and the
nested H1 fit received `x_scale='jac'`.

Earlier logs reporting `mode=pylima` described an intermediate pyLIMA
scaling path rather than the argument ultimately passed to SciPy. The
previous `log10(0)` warning for nested H1 starts with
`piEN=piEE=0` originated in that intermediate calculation. With the
runtime mode now explicitly set to `jac`, the configured mode and the
effective optimizer configuration agree.

##### Nominal fitting matrix

###### H1-generated event

Three nominal TRF calls:

1. H1 truth start:
   `(t0,u0,tE,rho,piEN,piEE)_true`.

2. H0 deterministic morphology start.

3. H0 projected start from the SETTLED H1 solution:
   `(t0,u0,tE,rho)_H1fit`.

The final H0 likelihood is

    chi2_H0 = min(
        chi2_H0_morphology,
        chi2_H0_H1projected
    ).

The final H1 likelihood is the settled H1 truth-started fit unless a
later nesting rescue improves it.

###### H0-generated event

Two nominal TRF calls:

1. H0 truth start:
   `(t0,u0,tE,rho)_true`.

2. H1 exact nested start from the SETTLED H0 solution:
   `(t0,u0,tE,rho)_H0fit`,
   with `piEN = piEE = 0`.

All six H1 nonlinear parameters remain free.

##### Conditional safeguards

Each nominal fit receives at most one same-point continuation when

    reduced chi2 > 50.

The continuation uses the settled point as its new initialization and
is kept only if chi2 does not worsen.

After H0 and H1 are settled, nesting is checked numerically. If

    chi2_H1 > chi2_H0 + 1e-6,

one H1 rescue is run from the winning H0 solution embedded at
`piEN = piEE = 0`.

Conditional continuations and the nesting rescue are not counted as
nominal starts.

##### Expected nominal cost

| generated model | H0 starts | H1 starts | nominal TRF |
| --- | ---: | ---: | ---: |
| H1 | 2 | 1 | 3 |
| H0 | 1 | 1 | 2 |

##### Validation basis

The original one-H0-start H1-generated policy produced basin-induced
inflation of the LRT statistic in the development sample.

A second H0 start projected from the settled H1 solution repaired
11 of 15 dangerous development cases against the frozen independent
reference.

A selective risk trigger did not provide sufficient recall, so the
second H0 start is unconditional for H1-generated events.

A blind H1 start from morphology plus zero parallax was tested as a
negative control. It repaired only 2 of the 15 dangerous cases and was
substantially less stable than the truth-started H1 fit. It is not part
of production.

Residual-geometry inspection did not establish a common additional H0
failure geometry from the two genuine H0-limited residual cases, so a
third deterministic H0 start is not justified by the current evidence.

Large legacy H0/H1 multistart panels and log-coordinate alternatives
remain validation/reference machinery and are not part of the scalable
production candidate.

##### Local smoke validation

The final policy was smoke-tested on:

- H1-generated row 897838:
  3 nominal TRF, no continuation, no rescue,
  H0 morphology winner, final nesting satisfied.

- H0-generated row 813025:
  2 nominal TRF, no continuation, no rescue,
  H0 truth fit followed by nested H1 start,
  final nesting satisfied.

The H1-generated result reproduces the previously validated
H1-projected-H0 result. The H0-generated regression is exactly
reproducible under explicit `x_scale=jac`.

### Demonstration 2A: one H1-projected second H0 start

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/h1_projected_h0_start/H1_PROJECTED_H0_DEVELOPMENT.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/h1_projected_h0_start/`. Added 2026-09-16.*

#### Demonstration 2A: one H1-projected second H0 start

##### Result: PROMISING BUT INCOMPLETE

Repairs **11/15 (73.3%)** of the dangerous events from Demonstration 1,
but leaves 4 unrepaired, and introduces a material new opposite-
direction risk (5 `new_missed` events, 4 of which persist even under the
most charitable reference-quality correction). Per the predefined,
not-redefined-after-the-fact categories (§11 of the task), this is
**not** "all or all-but-one with no material new opposite-direction
problem" (VERY PROMISING), and it is well above "only a modest
fraction" (INSUFFICIENT) -- it lands squarely in **PROMISING BUT
INCOMPLETE**. Per the stop rule: **STOP here.** No rank-2 morphology, no
second additional start, no per-event fixes, no automatic production
adoption, no new holdout.

##### 1-2. Exact H0_2 seed and its methodological status

```
H0_2_seed = (t0, u0, tE, rho) from the SETTLED nominal H1 fit
            (final_h1 in Demonstration 1's frozen output --
            already includes any continuation/nested-rescue the
            existing final policy applied to H1)
piEN, piEE dropped entirely before fitting H0.
```

###### Methodological status of H1_projected (required caveat, stated prominently)

1. H1 is truth-started in H1-generated simulations.
2. H0_2 therefore receives information indirectly downstream of a
   truth-started fit -- there is a causal path truth -> H1 fit -> H0_2
   seed.
3. H0_2 does **NOT** directly receive truth parameters; it never sees
   `t0,u0,tE,rho` from `meta["truth"]` at any point.
4. This experiment is mechanistic/diagnostic: it answers "does a
   parameter-space location inferred by the well-converged H1 fit lead
   H0 into the missing basin?", not "is this an acceptable production
   policy?"
5. **A positive (or, as here, partially positive) result does not by
   itself settle whether this start is acceptable for production.** It
   is NOT described as truth-blind anywhere in this document without
   this qualification.
6. That scientific-policy decision -- accept the indirect truth
   dependence, or design a genuinely truth-blind proxy for the same
   geometry -- is explicitly deferred, not made here.

##### 3. Reuse of frozen Demonstration 1 results (not recomputed)

`H0_1` and the settled nominal H1 fit were loaded, not recomputed, from:
- `basin_risk_trigger/basin_risk_development_table.csv`: `D_s`, `D_r`,
  `dangerous`, `chi2nu_h0`, `continuation_ran_h0`, H0_1 seed/fit params,
  `n_points`, `excluded_from_development`.
- `results/final_policy_h1basinvalidation_100events.json`: raw
  `chi2_H0_1` (`chi2_h0`), `chi2_H1_current` (`chi2_h1`), and the
  settled H1 fitted `(t0,u0,tE,rho,piEN,piEE)` (`final_h1`) -- these
  fields are not in the CSV, so they are read from this OTHER
  already-frozen Demonstration-1-lineage file; no fit is recomputed.
- `results/robust_reference_controlled4_h1basin_100events.json`:
  `chi2_H0_reference`, `chi2_H1_reference`.

**Verification**: Demonstration 1 already established bit-exact
reproducibility of the frozen H0_1 values for all 100 events
(`reproduction_chi2_diff=0.0` throughout, `BASIN_RISK_TRIGGER_
DEVELOPMENT.md` §4) -- this is cited, not repeated, per the task's own
instruction that such a check is a "separate, clearly labeled
verification step," not the primary source of the numbers used here.

##### 4. Bounds, objective, tolerances -- identical to H0_1

H0_2 uses the same H0 physical model, `production_candidate` bounds,
profiled-flux machinery, parameter scaling (raw physical coordinates,
mode=`physical`), and nominal TRF tolerances as H0_1 (`run_one_fit_full`,
unchanged). All four H0 nonlinear parameters free.

###### Out-of-bounds handling

Checked per event: **0/93** H1-projected seeds fell outside the
production H0 bounds (t0 data-driven window, `u0∈[-10,10]`,
`tE∈[0.1,500000]`, `rho∈[1e-7,10]`) -- expected, since H1's own bounds
for these 4 shared parameters are identical to H0's under
`production_candidate` (confirmed by inspection of `core.py`'s
`apply_bounds_profile`), so a valid H1 solution is essentially
guaranteed to already satisfy H0's bounds. No event was excluded on this
basis; the out-of-bounds exclusion machinery is implemented and
verified to correctly report zero violations, not simply skipped.

##### 5. Same catastrophic-failure safeguard applied to H0_2

Exactly the existing rule (`reduced_chi2 > 50` -> one same-point
continuation, `final_policy.chi2_dof_sanity_flag` /
`numerical_safeguards.run_same_point_continuation`, unmodified) was
applied to H0_2. **Trigger rate: 0/93 (0%)** -- H0_2's nominal fit never
produced a catastrophic reduced chi2 in this sample, so its continuation
never fired. `chi2_H0_final = min(chi2_H0_1_settled, chi2_H0_2_settled)`
for all 93 evaluated events (no out-of-bounds exclusions).

##### 6. Post-selection nested-consistency recheck

`epsilon_numeric = 1e-6` (source: `numerical_safeguards.EPSILON_NUMERIC`,
the exact same project-wide constant already used by the existing
nested-model rescue -- no second epsilon was defined). Rechecked
`chi2_H1_current > chi2_H0_final + eps` for all 93 events AFTER H0
selection: **triggered 0/93 times** -- H0_2 never improved chi2_H0
enough to violate the nesting relation the existing final policy had
already established for H1. `chi2_H1_final == chi2_H1_before_second_
start` for every one of the 93 evaluated events.

##### 7. Labels (unchanged definitions, reused exactly)

```
dangerous(D, D_r) = (D_r < 9) and (D >= 4) and (D > D_r)
repaired = dangerous_before and (not dangerous_after)
```
`D_s2 = chi2_H0_final - chi2_H1_final`.

##### 8. Opposite-direction risk (formalized and measured)

```
missed(D, D_r) = (D_r >= 4) and (D < 9) and (D < D_r)
```
Evaluated on all 93 (no out-of-bounds exclusions):
- `n_missed_before = 8`
- `n_missed_after = 13`
- **`n_new_missed = 5`**: event ids 704717, 97760, 443054, 963300,
  114675.

This is a real, material cost: 5 events that were not at risk of an
opposite-direction (missed-detection) disagreement before H0_2 now are.

##### 9. Reference-quality audit

`n_reference_beaten_h0 = 19/93` -- **H0_2 (or the H0_1/H0_2 minimum)
finds a chi2 lower than the existing 20-TRF/4-mode "robust" controlled4
reference in 19 of 93 events.** This is a genuinely important secondary
finding: the "robust" reference used throughout this project's basin-gap
validation is itself not always the true minimum. `n_reference_beaten_h1
= 0/93` (H1 was not touched, since the nested rescue never fired -- see
§6). `n_best_known_nesting_violation = 0/93` -- no inconsistency between
`chi2_H0_best_known` and `chi2_H1_best_known` was found in this sample.

Cross-checking the 5 `new_missed` events against `D_best_known`
(`chi2_H0_best_known = min(chi2_H0_reference, chi2_H0_final)`,
`chi2_H1_best_known = min(chi2_H1_reference, chi2_H1_final)`):

| event_id | D_s | D_s2 | D_r | D_best_known | reference_beaten_h0 | missed(D_s2) | missed(D_best_known) |
|---|---|---|---|---|---|---|---|
| 704717 | 9.99 | 7.46 | 7.46 | 7.46 | True | True | True |
| 97760 | 12.56 | 4.76 | 7.74 | 5.04 | True | True | True |
| 443054 | 14.44 | 8.63 | 10.38 | 10.38 | False | True | False |
| 963300 | 20.11 | 6.69 | 6.70 | 6.69 | True | True | True |
| 114675 | 1819.1 | 3.63 | 5.48 | 5.45 | True | True | True |

**4/5 persist as `missed` even under the charitable `D_best_known`
comparison.** This is not merely a reference-quality artifact:
when `chi2_H0_final` genuinely beats `chi2_H0_reference`
(`reference_beaten_h0=True`), `D_best_known` becomes even SMALLER than
`D_r`, not larger -- crediting the better H0 fit makes these events look
*even less* like parallax detections, not more. This suggests the
original 20-TRF reference itself may have somewhat overstated the
parallax significance for these specific borderline events (its own H0
search did not find as good a fit as a single H1-projected start does),
which is a substantive, separate finding about reference quality, not a
simple flaw in H0_2. Only event 443054 (`reference_beaten_h0=False`)
resolves under `D_best_known` (its apparent "miss" was specific to the
`D_s2` vs the original `D_r` comparison).

##### 10-11. Per-event table and primary outcome

`h1_projected_h0_results.csv`, 100 rows (93 evaluated + 7 audited-only
excluded events from Demonstration 1's catastrophic mechanism, per §0 --
none of the 7 excluded events were among the 15 dangerous cases, and 0
of the 93 had an out-of-bounds H0_2 seed).

```
N_clean = 93
N_excluded_out_of_bounds = 0
N_evaluated = 93

N_dangerous_before = 15
N_dangerous_after  = 4

N_repaired   = 11
repair_rate  = 11/15 = 73.3%
```

**Repaired** (11): 229716, 704717, 97760, 788605, 909986, 963300, 236102,
798179, 837177, 114675, 703006.

**Unrepaired** (4): 520062, 324312, 790880, 159493. Of these, 520062 and
324312 show H0_2 not winning at all (`delta_chi2_H0_gain=0`, identical
`D_s2==D_s`) -- the H1-projected seed converged back to essentially the
same point as H0_1 (or worse). 790880 and 159493 show H0_2 winning by a
small margin (gain 0.74 and 0.07 respectively) -- not enough to cross
below `D_r` into "not dangerous."

##### 12. Secondary outcomes

**H0_2 usefulness (all 93)**: wins **44.1%** of the time; gain
distribution (chi2 units): median 0.0, p90 438.3, max 8259.9 (most
non-dangerous events see no or negligible improvement; the tail is
driven by a handful of severe basin escapes).

**For the 15 dangerous events specifically**: H0_2 wins **86.7%
(13/15)** of the time; gain median 11.18, mean 521.4, max 3085.0 (see
full per-event table in §8/§9 above and the CSV). Winning does not
guarantee repair (790880, 159493 won but by too little).

**Opposite-direction risk**: see §8 (8 before, 13 after, 5 new).

**Reference improvement**: see §9 (19 reference-beaten-H0, 0
reference-beaten-H1, 0 nesting violations).

**Numerical behavior**: H0_2 continuation trigger rate 0%, nested-rescue
trigger rate after H0 selection 0%, remaining final chi2-sanity-flag
rate among the 93 evaluated events: 0% (none of the 93 clean events
regressed into a catastrophic state under H0_2). Out-of-bounds: 0/93.

**Cost** (added by this experiment on top of the existing 2-TRF nominal
policy; diagnostic development-machine cost only, NOT extrapolated to
the 1M run):
- average TRF added per event: exactly 1.0 (H0_2 nominal only;
  continuation and rescue never fired in this sample) -- i.e. the
  nominal architecture under this policy would be 3 TRF/event (2
  existing + 1 universal H0_2), before any conditional safeguard.
- median added wall time: 0.197s; p90: 0.282s.

##### 13. Cost-interpretation caveat (explicit, per instruction)

The added TRF/wall-time cost above is diagnostic-development-machine
context only. It is explicitly NOT used here as evidence that a
universal third fit is acceptable -- that architecture decision must
depend first on repair rate, new-missed risk, and reference consistency
(§§8-11 above), all of which are mixed (partial repair, material new-
missed risk). Cluster-scale throughput is not evaluated in this task and
should only be measured later, if the scientific behavior is judged
satisfactory after review.

##### 14. No tuning performed

The seed rule `(t0,u0,tE,rho)_H0_2 = (t0,u0,tE,rho)_H1_final` was frozen
before running any event and was not altered after seeing which events
repaired. No scaling, perturbation, mirroring, or per-event
modification was applied.

##### Conclusion / stop

**PROMISING BUT INCOMPLETE.** Repairs a strong majority (73.3%) of the
dangerous basin failures identified in the corrected N=100 validation,
using a single, cheap, deterministic (if not strictly truth-blind)
extra H0 start -- but leaves 4 dangerous cases unrepaired and introduces
a materially new opposite-direction risk (5 events), most of which
persist even after crediting H0_2 for beating the existing robust
reference on 19/93 events (itself a notable finding about that
reference's quality). Per the stop rule: this result is reported, and
no further action is taken automatically -- no rank-2 morphology, no
additional start, no per-event fix, no fresh holdout, no production
adoption. This awaits review of two separate open questions: (1) is the
73%/4-remaining/5-new-missed tradeoff acceptable, or does it need a
different mechanism; and (2) is the indirect truth-dependence of
`H1_projected` itself acceptable for production, or does it require a
genuinely truth-blind proxy for the same geometry.

### Independent H0 reference after Demonstration 2A

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/reference_v2_independent/REFERENCE_V2_INDEPENDENT.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/reference_v2_independent/`. Added 2026-09-16.*

#### Independent H0 reference after Demonstration 2A

##### 1-2. Old-reference limitation and the circularity problem

Demonstration 2A found H0_2 (or, more precisely, `chi2_H0_final =
min(H0_1, H0_2)`) below the old controlled4 20-TRF reference on 19/93
clean events. `chi2_H0_best_known = min(controlled4, H0_1, H0_2, ...)`
is valid bookkeeping for "best chi2 found so far," but grading H0_2
against a quantity that can itself include H0_2 is circular. This task
builds `chi2_H0_ref2_independent`, which **excludes H0_2 and
H1_projected entirely**, from a small frozen panel of already-existing,
H0_2-independent H0 starts, and re-evaluates both the original
single-start problem and Demonstration 2A against it.

##### 3. Frozen verification panel (documented before running)

4 members, fixed identically for all selected events, chosen only
from already-implemented, historically-existing strategy/mechanism
code -- no new perturbation family invented:

| strategy_name | source/module | seed definition | coordinate mode | truth dependence | independence from H0_2 |
|---|---|---|---|---|---|
| `old_H0_bridge` | `stage_bridge_morphology.py` (unmodified); REUSED from `results/pipeline_stage_json/{row}_bridge.json`, already computed for this same 100-event sample -- zero new TRF | truth start, OLD narrow FAST bounds | physical | truth-anchored (explicitly reference-only, historically existing since the project's very first architecture) | independent -- predates H0_2 entirely |
| `physical/truth/truth_rho` | `stage_h0_downstream.py`'s truth-anchor construction pattern (unmodified), extended with the already-established `"truth_rho"` fraction token (used elsewhere in `log_rho`/`log_te` modes, just never in `physical` mode) | truth `(t0,u0,tE)`, `rho`=truth rho | physical | truth-anchored | independent -- no H1 fit involved anywhere |
| `log_te_rho/truth/1` | same pattern, extended to the `log_te_rho` coordinate mode (already implemented in `core.py`, never used for a non-morphology start in this project -- the frozen 16-cost architecture only ever ran the morphology strategy in this mode) | truth `(t0,u0,tE,rho)` | log_te_rho | truth-anchored | independent |
| `log_te_rho/old_H0/1` | same, old_H0-anchored | `(t0,u0,tE)` from the bridge vector, `rho`=truth rho | log_te_rho | truth-anchored (via the bridge) | independent |

Truth-anchored strategies are explicitly used here as reference-only,
per the task's allowance -- none is proposed as production policy.
Same H0 physical model, profiled-flux objective, `production_candidate`
bounds (except the bridge, which correctly keeps its own historical old
narrow bounds), and the already-adopted `reduced_chi2>50` -> one
same-point continuation safeguard, applied identically
(`run_verification_panel.py`, reusing `run_one_fit_full`,
`chi2_dof_sanity_flag`, `run_same_point_continuation` unmodified).

**One panel entry failed** for one event (`log_te_rho/old_H0/1` on row
883597: the bridge's own `t0`, fit under its own old bounds, fell
~7 days outside the CURRENT data-driven H0 `t0` window) -- recorded as
`failed=True`, not patched, not imputed; the remaining 3 panel members
still cover that event.

##### 4. Confirmation: H0_2/H1_projected excluded from `chi2_H0_ref2_independent`

`build_reference_v2_independent.py`'s candidate list for the 19 events
is exactly `[old_controlled4_reference, old_H0_bridge,
physical/truth/truth_rho, log_te_rho/truth/1, log_te_rho/old_H0/1]` --
`chi2_H0_2`/`chi2_H0_H0_2` never enters this list; it is loaded
separately, purely for comparison.

##### 5. Selected events

Verified from stored results (not hardcoded): **19** events, exactly
matching Demonstration 2A's `reference_beaten_h0` flag
(`chi2_H0_final = min(H0_1,H0_2) < chi2_H0_reference - eps`).
`verification_panel_events_19.csv`.

**Important clarifying nuance** (not in the original task framing, found
during this analysis): of these 19, only **7** are cases where H0_2
*itself* (not H0_1) is strictly below both H0_1 and the reference
(`chi2_H0_2 < chi2_H0_1 - eps` and `chi2_H0_2 < chi2_H0_reference -
eps`): 704717, 738063, 97760, 87599, 900304, 963300, 114675. For the
other 12/19, **H0_1 alone** (already part of the existing frozen
policy, computed identically in every event) already beat the old
reference, and H0_2 was not the actual discovery for those events. This
distinction matters for §7 below and is kept explicit throughout
(`h0_2_basin_replication_classification.csv`'s `h0_2_was_actual_winner`
column).

##### 6. Per-strategy verification results

`physical_panel_results.csv` (19 rows), `log_te_rho_panel_results.csv`
(38 rows, 1 marked `failed=True`). All succeeded fits report
`optimizer_success=True`; 0/56 successful fits triggered the
continuation safeguard.

##### 7. H0_2 basin replication classification

**Precise definition used** (distinct from the broader "best-known
including the old reference" question in §9 below): for each of the 19
events, compare `chi2_H0_2` only against the 4 NEW panel members
(excluding the old reference, which was already known and is not a
"verification start" in the sense of this question):

- **A. independently reproduced** (`best_new_chi2 <= chi2_H0_2 + eps`,
  not strictly lower): **1/19** (919990).
- **C. independent panel improves beyond H0_2** (`best_new_chi2 <
  chi2_H0_2 - eps`): **7/19** (366338, 78241, 97760, 442306, 883597,
  904318, 448056) -- but cross-referencing `h0_2_was_actual_winner`:
  6 of these 7 are cases where H0_1 (not H0_2) was already the actual
  discovery, so the panel "improving beyond H0_2" there is not a
  surprising new result; only **97760** is a genuine case of H0_2 being
  the real discovery AND the panel finding something even lower
  (163.777 vs H0_2's 163.778 -- a marginal, near-tie improvement).
- **B. H0_2 still best-known** (no new panel member matches or beats
  it): **11/19**: 87599, 114675, 354627, 670244, 704717, 738063,
  815761, 897838, 900304, 940849, 963300.

`n_independent_starts_reproducing_H0_2` (candidates, including the old
reference, at or below `chi2_H0_2+eps`) is also reported per event in
`reference_v2_independent.csv` for the broader bookkeeping question.

**Among the 7 events where H0_2 was the genuine discovery** (§5's
clarifying nuance): only **1/7 (97760)** is even marginally matched by
the small independent panel; the other **6/7 remain
H0_2-only-best-known, unreproduced** by this panel
(`h0_2_basin_replication_classification.csv`).

##### 8-9. Independent H0 and H1 reference construction; nesting audit

For the 19 selected events: `chi2_H0_ref2_independent = min(old
controlled4 reference, old_H0_bridge, physical/truth/truth_rho,
log_te_rho/truth/1, log_te_rho/old_H0/1)` (excludes H0_2). For the
other 74: `chi2_H0_ref2_independent = chi2_H0_old_reference` unchanged
(no additional historical reference was available or added for these,
per the predeclared rule -- not selectively improved).

Nesting audit (`chi2_H1_old_reference <= chi2_H0_ref2_independent +
eps`, using `epsilon_numeric=1e-6` from `numerical_safeguards.
EPSILON_NUMERIC`, the exact same project-wide constant, reused
unchanged): **0/93 violations before any rescue** -- the existing
`chi2_H1_old_reference` already satisfies nesting against the (weakly
improved) independent H0 reference for every one of the 93 events, so
**the reference-H1 nested rescue never fired (0/93)**, and
`chi2_H1_ref2_independent = chi2_H1_old_reference` for all 93 events.
**0/93 violations remain** (trivially, since none occurred).

##### 10-12. D_ref2_independent and non-circular re-evaluation

`reference_v2_independent.csv`, 93 rows, columns exactly as specified
in the task (§10) plus `delta_H0`/`delta_H1` (§14).

###### Q2: corrected original single-start dangerous/missed counts

```
old_reference dangerous count:        15
independent_ref2 dangerous count:     15   (UNCHANGED)
removed from dangerous (old->ref2):   []   (none)
newly added to dangerous (old->ref2): []   (none)
old_reference missed count:           8
independent_ref2 missed count:        8    (UNCHANGED)
```

**The original "15 dangerous" label is NOT an artifact of a weak
reference** -- the independent panel's improvements over the old
reference (where they exist) were too small in magnitude to flip any
event across the `dangerous`/`missed` threshold definitions. The old
controlled4 reference, while demonstrably beatable on 19/93 events
(mostly by the ALREADY-EXISTING H0_1, not a new discovery), was
apparently good enough for the specific purpose of labeling the
original 15 dangerous single-start events.

###### Q3: non-circular Demonstration 2A repair rate

```
N_dangerous_before_ref2 = 15
N_dangerous_after_ref2  = 4
N_repaired_ref2          = 11
repair_rate_ref2         = 73.3%    (IDENTICAL to the original circular D_best_known result)

N_missed_before_ref2 = 8
N_missed_after_ref2  = 13
N_new_missed_ref2    = 5            (IDENTICAL to the original result)
```

**The non-circular re-evaluation reproduces Demonstration 2A's headline
numbers exactly.** This is a reassuring finding in its own right: the
73.3% repair rate and the 5 new-missed events reported in Demonstration
2A were NOT artifacts of grading against a reference that H0_2 itself
had contaminated -- they hold up against a reference explicitly built
to exclude H0_2.

##### 13. Special treatment of H0_2-best-known events

Flagged via `independent_reference_beats_H0_2=False` combined with
`H0_2_beats_independent_reference` in `reference_v2_independent.csv`
(the 6-11 event distinction depends on which comparison, broad §9 vs
strict §7 -- see both tables). For all such events, both `D_ref2_
independent` and `D_best_known` are reported side by side (never
merged); per instruction, `D_best_known` is NOT used to claim unbiased
repair-rate validation anywhere in this document -- only `D_ref2_
independent` is used for §§10-12.

##### 14. delta_H0/delta_H1 decomposition for discrepant events

`discrepant_event_decomposition.csv` (also inline below); `delta_H0 =
chi2_H0_candidate(=chi2_H0_final from 2A) - chi2_H0_ref2_independent`,
`delta_H1 = chi2_H1_candidate - chi2_H1_ref2_independent`.

| event_id | D_s | D_s2 | D_ref2_independent | delta_H0 | delta_H1 | category | source of discrepancy |
|---|---|---|---|---|---|---|---|
| 520062 | 10.16 | 10.16 (unrepaired) | 3.45 | **7.23** | 0.52 | unrepaired dangerous | mostly H0-limited |
| 324312 | 8.99 | 8.99 (unrepaired) | 4.25 | **5.14** | 0.40 | unrepaired dangerous | mostly H0-limited |
| 790880 | 5.93 | 5.19 (unrepaired) | 4.82 | 0.38 | 0.00 | unrepaired dangerous | both small -- borderline/threshold case, not a fitter gap |
| 159493 | 4.91 | 4.85 (unrepaired) | 4.84 | 0.01 | 0.00 | unrepaired dangerous | both ~0 -- borderline/threshold case, not a fitter gap |
| 704717 | 9.99 | 7.46 | 7.46 | ~0.00 | 0.01 | new_missed | both ~0 -- borderline/threshold case; H0_2-best-known (§7) |
| 97760 | 12.56 | 4.76 | 5.04 | ~0.00 | 0.28 | new_missed | small H1-side gap; the ONE event where the panel marginally improves on H0_2 |
| 443054 | 14.44 | 8.63 | 10.38 | 1.34 | **3.08** | new_missed | **mostly H1-limited** (not one of the original 15 dangerous) |
| 963300 | 20.11 | 6.69 | 6.70 | ~0.00 | 0.00 | new_missed | both ~0 -- borderline/threshold case; H0_2-best-known (§7) |
| 114675 | 1819.1 | 3.63 | 5.48 | ~0.00 | **1.82** | new_missed | H0 side matches/slightly beats reference; **mostly H1-limited**; H0_2-best-known (§7) |

**Pattern**: of the 4 unrepaired dangerous events, exactly 2 (520062,
324312) show a real, sizeable H0-side gap against the independent
reference -- genuine H0 basin-search insufficiency that neither H0_1
nor H0_2 nor this small panel resolves. The other 2 (790880, 159493)
and 3 of the 5 new_missed events (704717, 963300, and to a lesser
extent 97760) show the candidate essentially MATCHING the independent
reference on both H0 and H1 sides (`delta_H0`, `delta_H1` both ~0) --
these are not candidate/fitter failures; they are events whose true
`D_ref2_independent` itself sits right at the edge of the provisional
`[4,9]` interval, so small numerical differences alone flip the coarse
label. Only 2 events (443054, 114675) show a real, non-trivial H1-side
gap (`delta_H1` = 3.08, 1.82) with a near-zero H0-side gap -- these
point toward H1 (not H0) as the locally limiting factor for those two
specific cases, not a broad pattern (n=2).

##### 15. Answers to Q1/Q2/Q3 (kept separate, not merged)

###### Q1: Was the old controlled4 H0 reference too weak?

Yes, measurably, but mostly for a reason already known before this
task: **12/19 "H0_2 beats reference" events are actually H0_1 (already
in the existing frozen final policy) beating the reference**, not a
new discovery. Of the 7 events where H0_2 specifically was the
discovery, the small 4-member independent panel reproduces/improves on
it in only 1/7 (97760, marginally); H0_2 remains the sole best-known
solution, unreproduced by this panel, on 6/7. So: the reference was
"too weak" mainly in the sense that it didn't already include H0_1
itself as a candidate (an existing, cheap, always-computed fit) --
that gap is now closed for these 93 events. Whether H0_2's specific,
additional discoveries (the 6 unreproduced cases) reflect a genuinely
better basin or an as-yet-unverified one remains open; this small
panel cannot settle it (§4 of the earlier task: a panel of 3-5 starts
"cannot mathematically prove the global minimum").

###### Q2: How many of the original 15 dangerous single-start events remain dangerous against the stronger independent reference?

**All 15.** The corrected label set is identical to the original
(`chi2_H0_ref2_independent` improved too little, where it improved at
all, to move any event across the dangerous/missed boundary). The
original "15 dangerous" finding from Demonstration 1 is not a
reference-weakness artifact.

###### Q3: How well does H1_projected actually repair them when graded against an independent reference?

**Identical to the original (circular) result: 11/15 repaired (73.3%),
4 unrepaired, 5 new_missed.** The non-circularity concern raised at the
start of this task is resolved: it does not change Demonstration 2A's
headline numbers. What it DOES add is the delta_H0/delta_H1
decomposition above, which shows the 4 unrepaired + 5 new-missed
events split roughly into: 2 genuine H0-limited failures, 2 genuine
(if narrow, n=2) H1-limited cases, and 5 cases that are better
described as borderline/threshold-sensitive than as fitter failures on
either side.

##### 16. Explicit uncertainties / limitations

- The 4-member panel is small; per the task's own instruction, it
  cannot prove any event's true global H0 minimum. "Independently
  reproduced" and "still best-known" describe this specific panel's
  behavior, not a settled fact about the underlying optimization
  landscape.
- One panel entry failed for one event (log_te_rho/old_H0/1, row
  883597) due to a bridge-vs-data-window bounds mismatch -- itself a
  minor, separate domain-consistency finding, not investigated further
  here (out of scope, per the task's stop rule).
- The δH0/δH1 "H1-limited" finding rests on only 2 events (443054,
  114675) -- not a statistically established pattern.
- `chi2_H0_ref2_independent` improves on `chi2_H0_old_reference` for
  74/93 events not at all (no new candidate available/added for them,
  per the predeclared rule) -- this task's improvement is concentrated
  entirely on the 19 pre-selected events.

##### 17. No production-policy change

No fitter redesign, no new production policy, no new holdout, no H0
calibration extension, no large-scale profiling, no change to the
H1_projected seed rule, no rank-2 morphology, no additional H0 start,
no adaptive/trigger logic, no threshold changes. This task only built
an independent grading reference and re-evaluated already-frozen
results against it.

##### 18. Stop-rule outcome

Per the task's final stop rule: the updated, non-circular decomposition
shows the remaining discrepancies are **mixed** -- 2 clearly H0-limited,
2 clearly (if narrowly) H1-limited, and 5 better characterized as
threshold-boundary sensitivity rather than a fitter-side deficiency at
all. This does not cleanly match any single one of the three
predefined stop-rule branches ("primarily H1-side" / "primarily
H0-side" / "very strong repair"). **Reporting this mixed, decomposed
result and stopping here**, as instructed. No automatic next
experiment is launched.

### H1-blind projected-H0 negative control

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/h1_blind_projected_h0/H1_BLIND_PROJECTED_H0.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/h1_blind_projected_h0/`. Added 2026-09-16.*

#### H1-blind projected-H0 negative control

##### Question

Could the successful H1-projected second H0 start be made independent
of the H1 truth initialization by replacing the official truth-started
H1 fit with a blind H1 fit initialized from deterministic morphology
and `piEN=piEE=0`?

This experiment is a negative control. Blind real-data operation is not
the scientific objective of the simulation study; truth initialization
is allowed for the model matching the generating truth.

##### Experiment

For each H1-generated development event:

1. run H1 from morphology-derived `(t0,u0,tE,rho)` with
   `piEN=piEE=0`, all six nonlinear parameters free;
2. settle that H1 fit using the existing numerical safeguard;
3. project its settled shared parameters into a second H0 start;
4. compare the resulting LRT against the same frozen independent
   reference used for the H1-projected-H0 validation.

The official truth-started H1 fit is not replaced in the primary LRT.

##### Result

Development sample:

- 93 clean H1-generated events;
- 15 dangerous events under the original one-H0-start candidate;
- truth-started H1 projection repaired 11/15 dangerous events;
- blind-H1 projection repaired only 2/15;
- 13 dangerous cases remained after the blind variant;
- the blind variant produced no evidence of a robust replacement for
  the truth-started H1 projection.

The blind H1 likelihood itself was substantially less stable than the
official truth-started H1 fit. For

    chi2_H1_blind - chi2_H1_official

the distribution had approximately:

- median: 3.64;
- p90: 1406.9;
- p95: 3415.9;
- maximum: 42516.4.

The blind variant also produced one newly missed development case
(row 114675).

##### Interpretation

The successful H0_2 mechanism depends on obtaining a sufficiently good
H1 solution before projecting its shared parameters into H0.

A morphology-plus-zero-parallax H1 start does not reliably find that H1
basin. Its poor performance is therefore evidence against using it as
the production H1 initializer.

This does not constitute a methodological problem for the study:
the target is a simulation-based likelihood-ratio detectability
calculation, not a blind real-data search. The generating-model truth
may be used as an initialization aid while all fitted parameters remain
free.

##### Decision

The H1-blind projected-H0 variant is rejected as a production policy.

Production retains:

- H1-generated:
  truth-started H1 + morphology H0 + H1-projected H0;
- H0-generated:
  truth-started H0 + nested H1 from the settled H0.

No further H1-blind development is required before the CHE pilot.

### Phase A: geometry of the 4 residual cases (zero new fits)

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/residual_geometry/RESIDUAL_GEOMETRY.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/residual_geometry/`. Added 2026-09-16.*

#### Phase A: geometry of the 4 residual cases (zero new fits)

All quantities below are read from already-stored results
(`basin_risk_development_table.csv`, `h1_projected_h0_results.csv`,
`reference_v2_independent.csv`, and the underlying per-mode/per-strategy
JSON files already produced by earlier orchestrator runs, e.g.
`results/pipeline_stage_json/{row}_h0_{mode}.json`,
`{row}_h1_controlled4.json`, `{row}_bridge.json`). No fit was rerun.
Full numeric table: `residual_geometry.csv`.

##### Q1: Do 520062 and 324312 share a common H0 geometric failure mode?

| | 520062 | 324312 |
|---|---|---|
| independent-reference winner | `physical/old_H0/1.0`, chi2=156.16 | `physical/old_H0/1.0`, chi2=368.85 |
| candidate H0 (final, min(H0_1,H0_2)) | H0_1 wins, chi2=163.39 | H0_1 wins, chi2=373.98 |
| `dlogrho` (candidate vs reference) | **-1.63** (H0_1) / -2.23 (H0_2) | **+0.01** (H0_1) / -0.99 (H0_2) |
| `dlogtE` | +0.124 (H0_1) / +0.126 (H0_2) | -0.228 (H0_1) / -0.137 (H0_2) |
| `du0` | -0.55 (H0_1) / -0.57 (H0_2) | +0.10 (H0_1) / -0.04 (H0_2) |
| `sign(u0)` flip vs reference | No (both positive) | No (both positive) |
| `dt0_over_tE` | 0.065 | 0.25 |

**Using the actual winning H0 (whichever of H0_1/H0_2 is lower,
matching what feeds `D_s2`)**, there is **no clear common geometric
failure mode** across the two H0-limited residual events.

For 520062, the winning H0_1 solution differs substantially from the
independent reference in `rho` (`dlogrho=-1.63`), while `tE`, `u0`,
and `t0/tE` remain comparatively closer.

For 324312, however, the winning H0_1 solution has
`dlogrho=+0.01`, so its `rho` is essentially matched to the independent
reference. The approximately order-of-magnitude `rho` discrepancy
(`dlogrho=-0.99`) belongs to H0_2, which does not win and therefore is
not the solution entering `D_s2`.

Both residual events have no `u0` sign flip, but this alone is not a
sufficiently specific shared failure geometry.

**Conclusion: no clear common H0 geometric failure mode is identified.**
The two residual events do not justify introducing a third deterministic
H0 start from the present n=2 evidence.

##### Q2: Do 443054 and 114675 share a common H1 geometric failure mode?

| | 443054 | 114675 |
|---|---|---|
| independent-reference H1 | `H0_NESTED_piE_0`, chi2=322.40 | `H0_NESTED_piE_0`, chi2=261.35 |
| candidate H1 (official settled) | chi2=325.48 | chi2=263.18 |
| `sign(u0)` flip vs reference | No (0.77 vs 1.43, both positive) | **Yes** (0.75 vs -0.26) |
| `dlogrho` | -2.16 (candidate rho 0.163 vs ref 1.431, ~8.8x smaller) | **-4.43** (candidate rho 0.026 vs ref 2.195, ~84x smaller) |
| `dlogtE` | +0.225 (61.4 vs 49.1, modest) | **+1.163** (143.0 vs 44.7, ~3.2x larger) |
| `piE_candidate` vs `piE_reference` | 0.142 vs 0.206 (candidate SMALLER) | 0.959 vs 0.460 (candidate LARGER) |
| `delta_piE` | -0.064 | **+0.499** |
| parallax-vector angle (deg) | 90.5 vs 100.8 (Δ=10.3°, similar direction) | 78.6 vs 74.9 (Δ=3.7°, similar direction) |

Both events involve a large `rho` discrepancy and both land in the
same qualitative region (the well-known FSPL `u0`-`rho`-`tE`-piE joint
degeneracy valley: a "large u0, large rho" branch vs a "small u0, small
rho" branch trading off against `tE` and `piE` to preserve the observed
light-curve shape). But the SPECIFIC displacement is not consistent
between the two: 443054 has no `u0` sign flip and a SMALLER candidate
`piE`; 114675 has a `u0` sign flip and a LARGER candidate `piE`. The
parallax-vector angle is reasonably close in both (`<=10.3°`), which is
the one genuinely common, consistent feature.

**Conclusion: weak/suggestive common pattern (shared degeneracy family,
similar parallax-vector direction), not a clear one** (opposite `piE`
magnitude direction, only one has a `u0` sign flip).

##### Q3: Does either pair justify a new deterministic fitter mechanism now?

**No.** Per the predefined default, and given n=2 for each pair with
genuinely differing specifics (not a single uniform displacement), this
does not meet the "exceptionally obvious" bar needed to justify
designing a new mechanism from 2 examples. No third H0 start, no H1
rescue redesign, and no morphology change are proposed here. Both
directions the residual geometry pointed to -- `rho` sensitivity on the
H0 side, and the `u0`-`rho`-`piE` degeneracy valley on the H1 side --
are consistent with what is already scientifically expected for FSPL
fits, not a newly discovered, fixable defect.

### Hidden-parallax basin-validation checkpoint

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/CHECKPOINT_BASIN_VALIDATION_20260918.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-18.*

#### Hidden-parallax basin-validation checkpoint

Date: 2026-09-18

##### LRT

The statistic is

D = chi2_H0 - chi2_H1,

with

H0 = FSPL(t0, u0, tE, rho)

and

H1 = FSPL(t0, u0, tE, rho, piEN, piEE).

H0 is nested in H1 at piEN = piEE = 0.

This development sample is H0-generated. Therefore an H1 minimum is not
a recovered physical parallax signal; it is the minimum of the alternative
model for a particular null realization.

No alpha or detection threshold has been selected from this sample.

##### H1 basin validation

The original production-candidate single nested H1 start is not sufficient.

On the frozen N=25 H0-generated development sample, a validation-only
34-start reference found non-negligible policy gaps:

- median gap ~0.15
- 10/25 events with gap > 0.5
- 7/25 events with gap > 1
- maximum gap ~4.88

A small fixed subset of starts did not generalize reliably in leave-one-out
tests.

Initial seed chi2 is not predictive of the basin reached after TRF. The
relevant object is effectively

B(x) = chi2[TRF(x)]

rather than the initial chi2(x).

Blind full-domain DE and transformed-coordinate DE did not reliably recover
the best-known H1 basin.

Full 6D Sobol + TRF recovered the difficult basin for row 608288, but failed
for rows 134368 and 779307 at 32 additional starts.

##### Observable-space interpretation

Three difficult events were examined:

###### 608288

High S/N, observed peak, moderate/asymmetric temporal coverage.

The best-known H1 solution differs radically in physical parameters from H0,
but the predicted observed fluxes differ by less than ~0.9 sigma per point.

###### 134368

Excellent temporal coverage and extremely high S/N.

Despite this, H0 and the best-known H1 solution differ by less than ~0.5 sigma
per observation.

This shows that poor sampling is not required for strong H1 degeneracy.

###### 779307

Good S/N but poor peak sampling:

- no points within |tau| <= 0.25
- only two points within |tau| <= 0.5

Most of the H1 improvement occurs in the wings, especially pre-peak.

##### New H0 basin result

The profiled piE diagnostic revealed an additional morphology branch for
row 134368 at piE = 0.

Stored production-candidate H0:

chi2 = 473.78454688145683

New morphology:

t0  = 2463659.815943233
u0  = -0.14504007039311217
tE  = 46.635007713959425
rho = 0.10733028733213777

Direct pure-H0 evaluation gives:

chi2 = 473.3771052321031

The same parameters evaluated as nested H1 with

piEN = piEE = 0

give exactly the same chi2.

Therefore the stored H0 solution missed a lower basin by

Delta chi2 = 0.40744164935375693.

Using the current best-known H1 solution for row 134368,

chi2_H1 = 471.7771861565897,

the robust statistic becomes

D = 1.5999190755,

rather than approximately 2.0073 from the stored H0.

##### Current interpretation

The fitting problem contains at least two distinct sources of multimodality:

1. multimodality in parallax space;
2. multimodality in the shared morphology
   (t0, u0, tE, rho), even at fixed piE.

Correct LRT calibration therefore requires sufficiently robust minimization
of BOTH H0 and H1.

##### H0 basin audit on the frozen N=25 sample

A development-only H0 morphology audit was performed on all 25 frozen
H0-generated events.

For every event, the same pure-H0 objective was minimized from:

1. the stored H0 morphology;
2. its u0 mirror;
3. the shared (t0, u0, tE, rho) morphology of the H1 reference winner;
4. its u0 mirror.

The mirrors gave identical H0 minima, as expected from the u0 sign symmetry
of the no-parallax model. Therefore this audit effectively probes two
independent morphology starts.

The H0 basin gap was defined as

Delta_chi2_H0 =
    chi2_H0_policy - chi2_H0_audit.

Results:

- N = 25
- median gap = 0.0253
- p90 gap = 1.375
- p95 gap = 1.665
- maximum gap = 2.152

Counts:

- gap > 0.001: 20 / 25
- gap > 0.01: 15 / 25
- gap > 0.1: 11 / 25
- gap > 0.5: 6 / 25
- gap > 1: 4 / 25

The largest gaps include:

- row 635703: 2.152
- row 375851: 1.711
- row 846704: 1.479
- row 582916: 1.219
- row 722416: 0.913
- row 933999: 0.571

Two distinct failure modes are present.

###### A. Incomplete local convergence

For some events, rerunning TRF from the stored H0 solution itself lowers
chi2 substantially.

The strongest example is row 635703:

stored H0:
chi2 = 277.584552

continued H0:
chi2 = 275.432992

improvement:
Delta_chi2 = 2.151561

The stored point evaluates to the stored chi2 exactly before the new
optimization, so this is not an objective mismatch.

It is evidence that the original fit was not fully settled under the same
objective.

###### B. Alternative morphology basins

For many events, the best audited H0 solution is reached only from the
shared morphology discovered by the H1 reference fit.

Examples include rows:

- 375851
- 846704
- 582916
- 722416
- 933999
- 134368
- 779307

This demonstrates genuine morphology-basin structure in

(t0, u0, tE, rho)

even when piE is fixed to zero.

###### Consequence for the LRT

An insufficiently minimized H0 biases

D = chi2_H0 - chi2_H1

upward.

For example, using the H1 reference solution:

- row 375851: D changes from 2.302 to 0.591
- row 635703: D changes from 3.554 to 1.403
- row 582916: D changes from 2.414 to 1.196
- row 722416: D changes from 1.670 to 0.757
- row 933999: D changes from 0.738 to 0.167

Conversely, an insufficiently minimized H1 biases D downward.

Therefore the relevant optimization diagnostic is the combined change

Delta_D =
    Delta_chi2_H1_basin
    - Delta_chi2_H0_basin.

Both hypotheses must be minimized robustly before the null distribution of D
can be calibrated.

###### Special case: row 134368

The N=25 audit reaches

chi2_H0 = 473.379695

from the shared morphology of the original 34-start H1 reference winner.

A later, more refined diagnostic reaches

chi2_H0 = 473.3771052321031.

The latter remains the current best-known H0 value for this event.

This difference emphasizes that the N=25 audit is a diagnostic lower
baseline, not a proof of the global H0 minimum.

##### Combined H0/H1 effect on the LRT statistic

The H0 and H1 basin corrections were combined event by event.

Define

G_H0 =
    chi2_H0_policy - chi2_H0_audit

and

G_H1 =
    chi2_H1_policy - chi2_H1_reference.

Then

D_audit =
    D_policy + G_H1 - G_H0,

so that

Delta_D =
    D_audit - D_policy
    = G_H1 - G_H0.

Positive Delta_D means that the H1 optimization failure dominated and the
original policy underestimated D.

Negative Delta_D means that the H0 optimization failure dominated and the
original policy overestimated D.

On the frozen N=25 development sample:

- H1 failure dominates: 15 / 25
- H0 failure dominates: 10 / 25
- balanced within 1e-6: 0 / 25

The signed Delta_D distribution is:

- minimum = -2.053
- median = 0.0034
- mean = 0.700
- p90 = 3.007
- maximum = 4.883

The near-zero signed median is misleading because the event-by-event
distortion is substantial.

For |Delta_D|:

- median = 0.351
- p90 = 3.007
- p95 = 3.912
- maximum = 4.883

Counts:

- |Delta_D| > 0.01: 20 / 25
- |Delta_D| > 0.1: 16 / 25
- |Delta_D| > 0.5: 12 / 25
- |Delta_D| > 1: 9 / 25
- |Delta_D| > 2: 7 / 25

Examples where the H1 failure strongly dominates include:

- row 28565:
  D_policy = 1.103
  D_audit = 5.986

- row 779307:
  D_policy = 1.940
  D_audit = 6.062

- row 806393:
  D_policy = 0.455
  D_audit = 3.522

Examples where the H0 failure dominates include:

- row 635703:
  D_policy = 3.456
  D_audit = 1.403

- row 375851:
  D_policy = 2.271
  D_audit = 0.591

- row 722416:
  D_policy = 1.392
  D_audit = 0.757

There are no nesting violations after the combined audit:

D_audit < -1e-6: 0 / 25.

This is a necessary consistency check but is not evidence that either
hypothesis has reached its mathematical global minimum.

The principal conclusion is that optimizer error does not introduce a simple
one-directional shift in D. H0 and H1 failures act in opposite directions,
and their relative importance varies substantially from event to event.

Therefore final null calibration requires the H0 and H1 optimization
architectures to be frozen jointly before the independent calibration sample
is generated.

##### Revised next validation steps

Completed in this checkpoint:

1. quantified H1 basin failures on the frozen N=25 development sample;
2. identified and quantified H0 basin/convergence failures;
3. separated incomplete local H0 convergence from alternative morphology
   basins;
4. quantified the combined H0/H1 distortion of D event by event.

Next, before alpha calibration:

1. design and validate a cheap robust H0 production safeguard;
2. return to the profiled piE maps for representative difficult events;
3. finalize the H1 production architecture;
4. test the joint H0/H1 candidate policy on the frozen development sample;
5. run throughput validation;
6. freeze the optimizer;
7. calibrate the H0 null distribution on an independent sample;
8. validate power on an independent H1-generated holdout.

The frozen N=25 development sample must not be reused for final alpha
calibration.

The frozen N=25 development sample must not be reused for final alpha
calibration.

### H0-generated H1 basin validation checkpoint

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/CHECKPOINT_H0_H1_BASINS_20260918.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-18.*

#### H0-generated H1 basin validation checkpoint

Date: 2026-09-18

##### Scope

This checkpoint summarizes the development-stage validation of the H1 optimizer for the hidden-parallax likelihood-ratio test.

The statistic is

D = chi2_H0 - chi2_H1,

where:

- H0 = FSPL without annual parallax:
  (t0, u0, tE, rho)
- H1 = FSPL with annual parallax:
  (t0, u0, tE, rho, piEN, piEE)

H0 is nested in H1 at

piEN = piEE = 0.

All fluxes are profiled analytically with the bounded WLS implementation used by the production-candidate fit.

This stage uses H0-generated events. Therefore, the best H1 solution is not a "true parallax" solution. It is the minimum of the alternative model for a particular null realization and is required for correct calibration of the LRT null distribution.

No detection threshold or alpha has been calibrated from this development sample.

---

##### 1. Objective parity

The DE / profiled objective was evaluated directly at stored reference solutions.

For row 779307:

- stored H0 chi2 = 277.94852476493537
- objective at exact nested H0 = 277.9485247649354
- difference = 5.7e-14

- stored best-local H1 chi2 = 271.68907522695304
- objective at that point = 271.6890752269529
- difference = -1.1e-13

The later observable-space decomposition also reconstructed H0, H1-policy, and H1-oracle chi2 values point by point to approximately 1e-13 for all three pathological events.

Conclusion:

The optimizer difficulties are not caused by an objective-function mismatch, flux-profiling mismatch, or inconsistency between stored and reevaluated solutions.

---

##### 2. Robust H1 reference on the frozen N=25 H0 sample

A validation-only 34-start H1 reference was constructed from the settled H0 morphology.

Starts varied:

- sign of u0
- piE = 0
- piE radii = 0.03, 0.3, 3, 30
- angles = 0, 90, 180, 270 deg

All 34 starts were finite for all 25 events.

For

G_H1 = chi2_H1_policy - chi2_H1_reference,

the distribution was approximately:

- min = 0.00079
- median = 0.148
- p90 = 3.79
- p95 = 4.37
- max = 4.88

Counts:

- G > 0.1: 14 / 25
- G > 0.5: 10 / 25
- G > 1: 7 / 25
- G > 5: 0 / 25

Conclusion:

The original single nested H1 start is not sufficient.

The 34-start reference is a best-known robust reference, not a mathematical proof of the global minimum.

---

##### 3. Set-cover reduction does not generalize reliably

An exact set-cover optimization found compact subsets of the 34 starts that reproduce the development sample well.

However, leave-one-out tests showed poor generalization.

At tolerance 0.5:

- held-out max gap ≈ 4.27
- held-out failures > 0.5: 3 / 25
- held-out failures > 1: 3 / 25

At tolerance 0.1:

- held-out max gap ≈ 4.27
- held-out failures > 0.1: 4 / 25
- held-out failures > 0.5: 2 / 25
- held-out failures > 1: 2 / 25

Conclusion:

A fixed small subset learned from these 25 events should not be frozen as a production rule.

---

##### 4. Local stability of three pathological events

Rows:

- 608288
- 134368
- 779307

###### 608288

Best-known chi2:

372.661494102

The minimum is extremely locally stable.

Final parameters are approximately:

- u0 = 0.0771
- tE = 1060 d
- rho = 0.103
- piEN = -0.937
- piEE = 0.150

###### 134368

Best-known chi2:

471.777247721

The good basin is locally stable but has a narrow entry region.

Final parameters are approximately:

- u0 = -0.165
- tE = 44.05 d
- rho = 0.147
- piEN = 0.064
- piEE = -0.134

###### 779307

Best-known chi2:

271.689075227

A locally stable solution below the original 34-start reference was found.

Final parameters are approximately:

- u0 = -0.283
- tE = 216.77 d
- rho = 0.467
- piEN = 0.0397
- piEE = 0.1114

Conclusion:

Local minimum stability and ease of global basin discovery are different questions.

---

##### 5. Seed chi2 is not predictive of final TRF basin

The initial chi2 of all 34 reference seeds was compared with the final chi2 after TRF.

The best final basin is frequently reached from a poor initial seed.

Examples include oracle-entry initial ranks near:

- 779307: 15 / 34
- 134368: 26 / 34
- 608288: 29 / 34

Other events have oracle-entry ranks as poor as 32 / 34 and 34 / 34.

The median initial rank of the oracle-producing seed is approximately 21 / 34.

Selecting only the best seeds according to pre-TRF chi2 therefore fails.

Conclusion:

The relevant basin-discovery quantity is not

f(x) = chi2(x),

but conceptually

B(x) = chi2[TRF(x)].

A seed can have a very poor initial chi2 and still lie inside the attraction region of the best local minimum.

---

##### 6. Global DE tests

###### Raw physical-domain DE

For row 779307, blind DE in the full physical 6D box converged to:

chi2 ≈ 425,

far worse than both the policy and best-known solution.

###### Transformed-coordinate DE

Using:

- asinh t0 offset
- asinh u0
- log10 tE
- log10 rho
- asinh piEN
- asinh piEE

improved exploration substantially but still converged to:

chi2_DE+TRF ≈ 277.28,

versus:

chi2_target ≈ 271.69.

It entered a near-point-source basin with very small rho.

###### 2D parallax DE with H0 morphology fixed

Optimizing piEN and piEE while holding the shared H0 morphology fixed also failed.

For row 779307:

chi2_DE+TRF ≈ 276.04.

Conclusion:

Choosing a global candidate according to its pre-TRF chi2 is not sufficient.

---

##### 7. Sobol 6D + TRF

A global-local test was performed in which every Sobol proposal was passed directly to a full six-parameter TRF fit.

No preselection by initial chi2 was used.

At K = 32:

###### 608288

The correct basin was already found at Sobol start 6.

Best gap to the known target:

approximately 1e-9.

The basin was rediscovered by several additional starts.

###### 134368

No Sobol start improved the existing policy.

Final gap:

approximately 1.843.

###### 779307

No Sobol start improved the existing policy.

Final gap:

approximately 4.320.

Conclusion:

A quasi-uniform 6D multistart can find some important basins, but the attraction volume of the difficult basins in 134368 and 779307 is too small for this to be a reliable production strategy at this budget.

---

##### 8. Observational quality of the three pathological events

###### 608288

True event:

- tE ≈ 28.54 d
- 405 observations
- 14 points within |tau| <= 1
- 6 within |tau| <= 0.25
- nearest point ≈ 0.008 tE from the peak
- 21 points in 0.5 < |tau| <= 2
- pre/post within tE = 3 / 11
- median model-signal significance within tE ≈ 61 sigma

Interpretation:

High S/N and observed peak, but temporally asymmetric and only moderately sampled around the event.

###### 134368

True event:

- tE ≈ 47.52 d
- 539 observations
- 45 points within |tau| <= 1
- 17 within |tau| <= 0.25
- nearest point ≈ 0.004 tE
- 42 points in 0.5 < |tau| <= 2
- pre/post within tE = 28 / 17
- median model-signal significance within tE ≈ 172 sigma

Interpretation:

Excellent coverage and extremely high signal-to-noise.

Poor sampling cannot explain its H1 multimodality.

###### 779307

True event:

- tE ≈ 190.61 d
- 289 observations
- 27 points within |tau| <= 1
- 0 points within |tau| <= 0.25
- only 2 points within |tau| <= 0.5
- nearest point ≈ 0.295 tE from the peak
- 38 points in 0.5 < |tau| <= 2
- pre/post within tE = 19 / 8
- median model-signal significance within tE ≈ 19 sigma

Interpretation:

The event is well detected, but its peak is poorly sampled.

This can substantially weaken morphological identifiability.

---

##### 9. Observable-space decomposition

The stored H0, H1-policy, and H1-oracle chi2 values were reconstructed exactly as sums of per-observation contributions.

###### 608288

- D_policy = 1.165
- D_oracle = 3.648
- oracle gain over policy = 2.482
- maximum H0-oracle model separation ≈ 0.90 sigma

Most of the oracle improvement occurs in:

0.5 < |tau| < 1,

with delta chi2 ≈ 2.60.

Band i contributes most of the improvement.

The oracle and H0 curves remain observationally very similar despite radically different physical parameters.

###### 134368

- D_policy = 0.165
- D_oracle = 2.007
- oracle gain over policy = 1.843
- maximum H0-oracle model separation ≈ 0.50 sigma

The improvement is distributed through small sub-sigma changes, mainly near the peak.

Approximate phase contributions:

- |tau| <= 0.25: +1.02
- 0.25 < |tau| <= 0.5: +1.21
- baseline: -0.44

Band i contributes approximately +2.89, while z contributes approximately -1.18.

Interpretation:

This is a strong observable-space degeneracy even for an exceptionally well-observed event.

###### 779307

- D_policy = 1.940
- D_oracle = 6.259
- oracle gain over policy = 4.320
- maximum H0-oracle separation ≈ 1.73 sigma
- maximum policy-oracle separation ≈ 1.97 sigma

The oracle is not better near the poorly sampled peak.

Approximate phase contributions:

- 0.25 < |tau| <= 0.5: -0.67
- 0.5 < |tau| <= 1: -1.40
- 1 < |tau| <= 2: +8.20

The improvement is strongly asymmetric:

- pre-peak contribution inside |tau| <= 2: ≈ 4.92
- post-peak contribution: ≈ 1.21

Bands r and z dominate.

Interpretation:

The missing peak information allows a substantially different H1 morphology to sacrifice the center while fitting one wing better.

---

##### 10. Current interpretation

The H1 fitting problem is not adequately described as only a local-optimizer failure.

The evidence supports the combination of:

1. a strongly multimodal H1 objective surface;
2. very different physical parameter vectors mapping to nearly indistinguishable observed light curves;
3. narrow attraction regions for some important minima;
4. additional loss of identifiability when the peak is poorly sampled.

For H0-generated data this is especially important because the best H1 minimum represents noise accommodation under the alternative model, not recovery of a physical parallax signal.

Correct null calibration therefore requires a fitting architecture that reliably approximates the global H1 minimum.

---

##### 11. Next diagnostic

Before selecting a production optimizer, map the profiled H1 surface

chi2_prof(piEN, piEE)
    =
min_{t0,u0,tE,rho}
chi2(t0,u0,tE,rho,piEN,piEE)

for the three pathological events.

The map should identify:

- separated islands;
- elongated valleys;
- sign degeneracies;
- narrow connecting regions;
- the locations of H0, the current policy minimum, and the best-known H1 minimum.

This is a diagnostic analysis. Known best-local solutions may be used as branch seeds to reveal the topology, but such oracle-assisted maps must not be interpreted as an independent validation of a production fitting rule.

---

##### Validation status

Completed:

- objective parity
- H0-generated H1 basin audit
- robust 34-start reference
- set-cover analysis
- local stability
- seed-predictiveness analysis
- physical-domain DE test
- transformed-coordinate DE test
- piE-only DE test
- Sobol 6D + TRF test
- observational-quality audit
- observable-space decomposition

Not completed:

- profiled piE surface mapping
- final H1 production architecture
- throughput pilot
- alpha selection
- independent H0 calibration
- independent H1 holdout

The development sample must not be reused for final threshold calibration.

## 6. H0 calibration

### H0 calibration -- NOT the 1M Sedighe sample

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/H0_CALIBRATION.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### H0 calibration -- NOT the 1M Sedighe sample

Distinct, deterministic sample (seed 707070), `truth_parallax=False` (a
genuine no-parallax simulation, not a truth override), zero overlap with
the H1-generated profiling sample, the earlier 5-event H0-generated smoke
sample, or any development-contaminated row. Fit with the EXACT frozen
final policy (`final_policy.py`) that will be used in production -- same
bounds, same morphology estimator, same nested rescue, same sanity-flag
logic, nothing recalibrated or retuned for this step.

##### Sample size (explicit, time-boxed decision)

Target was N=150; the build was stopped at **N=60 materialized events**
(candidates evaluated: ~190, pass rate ~32%, `results/
h0_calibration_sample_candidate_log.csv` partial /
`results/h0_calibration_sample_frozen.csv` reconstructed from the 60 H5
files actually written to disk plus the build log, since the process was
stopped before its own end-of-run CSV write). This is a real time/scope
tradeoff made explicitly in this session, not a scientifically-driven
sample size -- it is enough to calibrate a workable threshold at a modest
alpha, but is explicitly **not** large enough for a well-resolved small-alpha
(e.g. 1%) tail estimate; see below.

Of 60, 1 event (865478) hit `morphology_not_measurable` (the H1 fit could
not run at all -- an honest estimator/domain inconsistency, not silently
substituted) -- **N=59 valid** for the calibration distribution, and this
1/60 = **1.7% estimator-failure rate** is itself a production-readiness
number worth carrying forward.

##### Empirical p(Delta_chi2_LRT | H0), n=59

Re-run with the v2 final policy (adds safeguard 1, same-point
continuation on catastrophic false convergence -- `FINAL_POLICY.md`):
distribution is numerically IDENTICAL to the v1 run below, because
continuation fired on 0/59 H0 fits and only 2/59 (3.4%) H1 fits under the
null, each with negligible chi2 change (consistent with 0/59 chi2-sanity
flags observed either version) -- `results/
h0_calibration_delta_lrt_v2_60events.csv`. Average TRF/event rises
slightly to 2.61 (from 2.58) from those 2 extra continuation fits;
rescue fraction unchanged.

`results/h0_calibration_delta_lrt_60events.csv`.

- range: `[0.0, 11.369]` (0.0 achievable exactly because the nested
  rescue guarantees `chi2_H1 <= chi2_H0`).
- mean = 2.392, median = 1.516, std = 2.307.
- rescue fraction under the null: **57.6%** (34/59) -- much higher than
  the 16% seen on H1-generated events (`PRODUCTION_PROFILING_FINAL.md`).
  This is expected and reassuring: under a true null, chi2_H0 and the
  morphology-seeded chi2_H1 are close by construction (no real parallax
  signal to separate them), so which one lands lower by chance is close
  to a coin flip -- exactly the regime the rescue safeguard exists for,
  and it is doing real, frequent work here to keep the null
  distribution's lower tail honestly bounded at 0.
- 0/59 chi2-sanity flags fired (no catastrophic false convergence
  observed in this null sample, vs 3/25=12% in the H1-generated basin-gap
  sample -- plausibly because H0-generated light curves are intrinsically
  simpler for both models to fit; not conclusively explained here).
- avg TRF/event = 2.58 (including rescues).

Quantiles and bootstrap threshold uncertainty (20000 resamples,
90% percentile interval):

| alpha | quantile | point estimate | 90% CI |
|---|---|---|---|
| 0.10 | 0.90 | 4.717 | [4.098, 6.130] |
| **0.05** | **0.95** | **5.851** | **[4.672, 8.759]** |
| 0.01 | 0.99 | 9.687 | [6.239, 11.369] |

##### CORRECTED (2026-09-15): alpha is NOT chosen here

An earlier version of this document picked alpha=5% and justified it by
what N=59 happens to resolve well. **That reasoning was backwards and has
been retracted.** Alpha is a scientific operating choice (how many false
positives are acceptable in the 1M-event population, and what that costs
in missed real detections) -- it must be specified independent of
whatever a convenience-sized calibration sample can currently measure,
not backed into from sample-size convenience.

**N=59 is retained only as a FIRST-PASS reference point**:
`q95 ~5.85, 90% bootstrap CI ~[4.67, 8.76]` -- not adopted as a threshold,
not implying alpha=5% is the chosen operating point.

###### Sample size required per candidate alpha

Tail count (expected number of null events at or above the threshold)
governs the precision of the quantile/threshold estimate -- roughly,
relative uncertainty on the estimated tail probability scales like
`1/sqrt(tail_count)`. Order-of-magnitude guide (`tail_count = N * alpha`):

| N | alpha=0.05 -> tail count | alpha=0.01 -> tail count | alpha=0.001 -> tail count |
|---|---|---|---|
| 200 | 10 | 2 | 0.2 |
| 1000 | 50 | 10 | 1 |
| 2000 | 100 | 20 | 2 |
| 5000 | 250 | 50 | 5 |
| 10000 | 500 | 100 | 10 |

Matches the values given in the closure instructions exactly (N=1000:
alpha=0.05->~50, alpha=0.01->~10; N=2000: alpha=0.05->~100, alpha=0.01->
~20; N=5000: alpha=0.01->~50). As a rule of thumb, a tail count of
~20-50+ gives a reasonably stable quantile estimate; single-digit tail
counts (this project's current N=59 at alpha=0.01, tail count~0.6) should
not be treated as a resolved threshold.

###### Stopping for the scientific alpha decision

**This is a stop point.** The calibration sample should not be extended
further, and no threshold should be adopted as final, until alpha is
explicitly specified (by the user / the science requirements this
detection is feeding into -- e.g. a target false-positive count in the 1M
population, or a specific p-value convention). Once alpha is specified,
the required N follows directly from the table above, and the H0
calibration sample can be extended to that N using the exact same,
unmodified procedure (`build_h0_calibration_sample.py`,
`final_policy.py`) -- no retuning, no algorithm changes.

### Alpha / threshold calibration plan (no new calibration run)

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/ALPHA_CALIBRATION_PLAN.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-16.*

#### Alpha / threshold calibration plan (no new calibration run)

This document does not choose alpha and does not run a new calibration.
It summarizes the existing first-pass H0 calibration result and lays out
the sample-size-vs-alpha trade-off so the user can make an informed,
explicit choice before the (separate, later) final calibration run.

##### Existing first-pass result (unchanged, not extended here)

From `H0_CALIBRATION.md` (N=60 built, N=59 valid, seed 707070, using the
final policy as it stood at that point -- see caveat below): empirical
`p(Delta_chi2_LRT | H0)`, mean 2.39, median 1.52, range [0, 11.37].

| alpha | quantile | point estimate | 90% bootstrap CI |
|---|---|---|---|
| 0.10 | 0.90 | 4.72 | [4.10, 6.13] |
| 0.05 | 0.95 | 5.85 | [4.67, 8.76] |
| 0.01 | 0.99 | 9.69 | [6.24, 11.37] |

**This is a stale point estimate**, not because the definition of the
test statistic changed, but because it predates the final scalable
fitter policy. In particular, H1-generated events now use the
truth-started-H1 projected second H0 start, while H0-generated
calibration events use a truth-started H0 followed by an exact nested
H1 start from the settled H0 solution. The H1-blind alternative was
tested and rejected. Therefore this table is retained only as a
first-pass reference point and must not be used as the final calibrated
threshold.

##### Sample-size-vs-alpha trade-off (tail-count table)

Tail count = number of null events at or above the candidate threshold
= `N_H0 * alpha`. Precision of the empirical quantile scales roughly
like `1/sqrt(tail_count)` -- a handful of order statistics (tail count
<10) gives a poorly resolved threshold; several dozen gives a
reasonably stable one.

| N_H0 | alpha=0.05 -> tail count | alpha=0.02 -> tail count | alpha=0.01 -> tail count |
|---|---|---|---|
| 1000 | 50 | 20 | 10 |
| 2000 | 100 | 40 | 20 |
| 5000 | 250 | 100 | 50 |
| 10000 | 500 | 200 | 100 |

As a rule of thumb: tail count >~20-50 gives a reasonably stable
quantile estimate for reporting a threshold with a defensible
confidence interval; tail count <10 (e.g. the current N=59 at
alpha=0.01, tail count~0.6) should not be treated as resolved.

##### Required order (unchanged from the earlier freeze)

```
1. choose alpha scientifically (a false-positive budget for the
   eventual 1M-event population, or an equivalent operating-point
   argument) -- USER DECISION, not made here or automatically;
2. use the frozen `lrt_simulation_policy_v1` fitter policy for the
   calibration. The H1-blind/H0_2-blind alternative has been tested and
   rejected;
3. run H0 calibration with that exact, frozen policy, at N_H0 sized
   from the table above for the chosen alpha;
4. derive the empirical D_threshold(alpha) from that run, with its own
   bootstrap CI;
5. only then is `[4,9]` replaced by a real, calibrated threshold.
```

`[4,9]` remains a development-only bookkeeping interval until this
sequence completes. No step of this sequence is executed in this
session's work -- this document is planning only.

### Fresh H1 holdout plan (selection specification only -- not executed)

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/HOLDOUT_PLAN.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-16.*

#### Fresh H1 holdout plan (selection specification only -- not executed)

No holdout is generated, materialized, or fit in this task. This
document specifies how it will be built later, so the selection rule is
frozen and reviewable before any holdout result is inspected.

##### Target size

`N_H1_holdout = 200-300` **fitted/passing events** (not raw catalog
draws -- see "raw vs fitted" distinction below). Exact N within this
range to be set when the holdout is actually built, based on how much
compute is available at that time; not decided here.

##### Selection procedure (to be executed later, exactly as specified)

1. Fixed random seed, distinct from every seed already used in this
   project (424242 profiling sample, 636363 H0-generated smoke sample,
   707070 H0-calibration sample, 838383 H1-basin-validation
   development sample). A new seed must be chosen and recorded at
   holdout-build time, before any candidate row is drawn.
2. Deterministic permutation over the full raw catalog (same mechanism
   as every other sample in this project: `np.random.default_rng(seed)
   .permutation(N_TOTAL_ROWS)`), walked in order, materializing
   `truth_parallax=True` (real catalog piE) events via the same
   `standalone_materialize.py` path already used and verified.
3. **Zero overlap**, verified programmatically (not by inspection)
   against:
   - the development N=100 sample (`h1_basin_validation_sample_frozen.csv`)
   - the 25-event profiling sample (`profiling_sample_frozen_100.csv`)
   - the H0-generated smoke sample (`h0_generated_sample_frozen.csv`)
   - the H0-calibration sample (`h0_calibration_sample_frozen.csv`)
   - the 134 development-contaminated rows (`extreme100` + tail/control)
4. IDs frozen (written to a manifest CSV) **before** any fit is run on
   the holdout -- no opportunistic selection after seeing results.
5. The holdout is fit with the frozen
   `lrt_simulation_policy_v1` policy only, plus an expensive independent
   reference (the same
   `old_final`-free controlled4-style multistart used throughout this
   session's validation work, or an equivalent), so the holdout
   provides a genuinely independent basin-gap/repair-rate estimate --
   not reusing the development-set trigger, panel, or any
   development-informed choice.

##### Explicit non-negotiables

- Holdout membership is determined by the frozen seed/rule BEFORE
  scientific results are inspected -- never selected opportunistically
  from already-materialized or already-fit events.
- The holdout is not used to tune anything; if it reveals problems, the
  response is to report them, not to iterate the fitter against the
  holdout itself (that would consume its independence).
- This holdout is separate from, and must not be confused with, the H0
  calibration sample (`ALPHA_CALIBRATION_PLAN.md`) or the eventual
  million-event Sedighe production population.

##### Not done in this task

No candidate rows drawn, no materialization, no fits. This is a
specification for later execution only.

## 7. Production profiling and handoff to che

### Final-policy production profiling (short representative benchmark)

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/PRODUCTION_PROFILING_FINAL.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-15.*

#### Final-policy production profiling (short representative benchmark)

##### CORRECTED (2026-09-15): the earlier "ready within a week" claim was fitting-only

An earlier version of this document reported ~8082 events/hour and
concluded the 1M-event run comfortably fits in a week. **That number
measured fitting time only, on already-materialized H5 light curves. It
is not the end-to-end production cost and the "ready" conclusion drawn
from it is retracted below.**

##### Fitting-only benchmark (kept for reference, NOT the production number)

Serial baseline (n=25, H1-generated profiling sample, 1 core), final
policy v2 (includes both adopted safeguards):

| | wall (s) | CPU (s) |
|---|---|---|
| mean | 0.450 | 0.366 |
| median | 0.376 | -- |
| p90 | 0.692 | -- |
| max | 0.879 | -- |

Average TRF/event = 2.28 (continuation fired 3/25=12%, rescue 4/25=16%).
Fitting-only throughput: `3600/0.450 ≈ 8000 events/hour` on 1 core. This
number is real and useful for capacity planning of the FITTING STAGE
ALONE, but is not, by itself, the answer to "does the 1M run fit in a
week" -- that depends on whether materialization is part of the
pipeline (see below).

##### End-to-end benchmark: catalog row -> simulation -> detectability gate -> H5 -> fit -> output

Production (`run_lsstmonts_catalog_hidden_parallax.py`'s own `main()`,
and this session's `standalone_materialize.py`, which reuses the same
`sim_event`/detectability-gate machinery) simulates and gates EVERY
catalog row it processes, not just the ones that end up fitted -- H5s do
**not** already exist for the 1M Sedighe population; they are produced by
the same run. Measured on 72 real candidate draws
(`results/profiling_sample_candidate_log.csv`, deterministic seed 424242):

| | value |
|---|---|
| mean wall / candidate (simulate + detectability gate, any outcome) | **6.60s** |
| mean wall / candidate that passes (materialize + save H5) | 7.23s |
| mean wall / candidate that fails detectability | 6.26s |
| detectability pass rate | **34.72%** |
| mean fit wall / passing event (final policy v2) | 0.450s |

**Materialization dominates total cost by ~14.7x over fitting.** The
fitting-only throughput number is therefore not representative of the
true per-event production cost whenever simulation is part of the
pipeline.

###### Two possible readings of "1M Sedighe population" -- both computed, ambiguity flagged

**(A) 1M raw catalog draws are processed** (most rejected by the
detectability gate, ~34.7% pass and get fitted -- the population-synthesis
reading, most consistent with how this project's driver treats "catalog
rows" throughout):

```
total = 1e6 * 6.60s (materialize/gate, all) + 0.3472e6 * 0.450s (fit, passers)
      = 6,600,000s + 156,240s = 6,756,240s = 1876.7 h = 78.2 days (1 core)
```

**(B) 1M DETECTABLE (fitted) events are required** (need
`1e6 / 0.3472 ≈ 2,880,184` raw draws to get there):

```
total = 2,880,184 * 6.60s + 1e6 * 0.450s = 19,009,214s + 450,000s
      = 19,459,214s = 5405.3 h = 225.2 days (1 core)
```

**Which reading applies is not decided here** -- it changes the answer
by ~2.9x and must be clarified before any final go/no-go on timeline.

###### Parallel scaling, measured (not just extrapolated)

- **Fitting stage**, 4 workers (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`,
  no oversubscription): 25 events in 5.87s vs 11.32s serial -- **1.93x
  speedup (~48% efficiency)**.
- **Materialization stage**, 2 workers, 10 fresh candidates each (20
  total, real live run, some contention from a concurrent unrelated
  background job so mildly conservative): 82.4s wall vs a 132.0s serial-
  equivalent estimate (20 x 6.60s) -- **1.60x speedup (~80% efficiency)**.
  Per-worker cost rose to 7.1-7.9s/candidate (vs the clean 6.60s serial
  baseline), consistent with real resource contention, not a pipeline
  defect.

###### Throughput verdict at measured efficiencies, 16 cores

Using the (A) reading (raw-draw population) and a deliberately
conservative blended efficiency (48%, the WORSE of the two measured
efficiencies, applied to both stages):

```
effective_cores ~= 16 * 0.48 ~= 7.7
(A) wall days ~= 78.2 / 7.7 ~= 10.2 days   -- EXCEEDS the 1-week target
(B) wall days ~= 225.2 / 7.7 ~= 29.2 days  -- far exceeds
```

Using the materialization stage's own (better) measured efficiency
(80%, `effective_cores ~= 12.8`):

```
(A) wall days ~= 78.2 / 12.8 ~= 6.1 days   -- borderline, roughly at target
(B) wall days ~= 225.2 / 12.8 ~= 17.6 days -- still exceeds
```

**Verdict: the 1M-event run does NOT clearly fit in one week once
materialization is counted, under either reading, at any efficiency
actually measured in this session.** Reading (A) is close to the
boundary depending on which measured efficiency is used; reading (B) is
not close under any of them. This directly overturns the earlier
"ready" conclusion, which was based on fitting-only throughput.

##### Memory / I/O

Materialization writes one H5 file per detected event -- no
shared-file/HDF5-locking risk observed at 2-4 concurrent workers, one
file per event by construction (`Event_{global_i}.h5`, unique per catalog
row). The fitting stage itself performs no I/O beyond reading these
already-written files. No swapping observed at 2-4 concurrent workers on
this 46GB-RAM machine; a full 16-worker memory/I/O check was not run in
this session (time-boxed).

##### What is NOT resolved here

- A dedicated 8/16-worker sweep for either stage (only 2- and 4-worker
  spot checks were run, time-boxed).
- Clarifying which of readings (A)/(B) is the actual production target.
- Whether materialization parallel efficiency holds up at higher worker
  counts, or degrades further (e.g. from `rubin_sim`/OpSim database read
  contention) -- only a 2-worker check was run.

Recommendation: before committing to a 1M-event launch date, run a
proper 8/16-worker end-to-end (materialize+fit) throughput measurement on
a larger sample (several hundred events), and get an explicit answer on
reading (A) vs (B).

### Local -> CHE handoff

*Source: `docs/history/Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/LOCAL_TO_CHE_HANDOFF.md`. Written in `Parallax_LSST/lsstmonts_catalog_sedighe/legacy/validation/production_profiling/`. Added 2026-09-16.*

#### Local -> CHE handoff

##### Frozen fitting policy

Implementation:

- `lrt_fit_policy.py`
- `run_lrt_policy_batch.py`

Nominal optimizer cost:

- H1-generated: 3 TRF/event;
- H0-generated: 2 TRF/event.

Conditional extra calls:

- one same-point continuation per catastrophically bad fit;
- one nested H1 rescue when final numerical nesting fails.

Numerical setup:

- bounds profile: `production_candidate`;
- coordinates: `physical`;
- x_scale: `jac`;
- bounded flux profiling enabled;
- EPSILON_NUMERIC = 1e-6.

The pending modifications in
`run_lsstmonts_catalog_hidden_parallax.py` belong to earlier
bounds/multistart development and are intentionally not part of this
LRT-policy freeze unless reviewed separately.

##### CHE sequence

1. Pull the committed local branch.

2. Activate the same pyLIMA/Rubin environment.

3. Run a tiny H0/H1 smoke test on materialized H5 events.

4. Run a modest pilot before any large production.

   Measure separately:

   - raw catalog rows inspected;
   - events passing the pre-fit selection;
   - fitted events;
   - wall time/event;
   - CPU time/event;
   - memory;
   - I/O;
   - nominal TRF/event;
   - continuation frequency;
   - nested-rescue frequency;
   - failed-event frequency.

5. Validate especially the new H0-generated branch:

   H0 truth fit -> settled H0 -> nested H1(piE=0).

6. Choose the false-positive level alpha.

7. Choose the required H0 calibration sample size from the desired
   precision in the relevant upper tail. Do not assume 100k a priori.

8. Generate the H0 calibration distribution and determine the empirical
   LRT threshold.

9. Evaluate the frozen threshold on an independent H1-generated holdout.

10. Only after these checks launch the main H1-generated production.

Always distinguish:

    N_raw_rows

from

    N_passing_fitted_events.

The final alpha, H0 calibration size, empirical threshold and main
production target are not frozen yet.

## 8. LRT analysis and paper figures

### LRT validation and event-characterization suite

*Source: `docs/history/analysis/lrt/README_LRT_ANALYSIS_SUITE.md`. Written in `analysis/lrt/`. Added 2026-09-24.*

#### LRT validation and event-characterization suite

This suite is analysis-only. It never simulates events and never runs an optimizer.
It reads the compact production Parquets already exported from CHE.

##### Inputs already available

- `data/h0_lrt_results_20260921.parquet`
- `data/h1_lrt_results_20260920.parquet`

##### Shared module

`lrt_common.py` centralizes paths, alpha levels, empirical thresholds, empirical
p-values, confidence intervals and robust column resolution.

##### LRT validation tests

Run these in numerical order from `validation_tests/`:

0. `00_input_audit.py`: integrity and nesting-violation counts.
1. `01_h0_survival_vs_chi2.py`: empirical H0 survival versus chi-square(df=2).
2. `02_bootstrap_thresholds.py`: Monte Carlo uncertainty of calibrated critical values.
3. `03_crossvalidated_fpr.py`: out-of-sample false-positive validation.
4. `04_conditional_h0_stability.py`: FPR stability versus sampling/peak coverage.
5. `05_negative_lrt_diagnostics.py`: characterize Delta chi2 < 0 numerical failures.
6. `06_h0_false_positive_tail.py`: characterize actual H0 false positives.
7. `07_roc_curve.py`: complete H0/H1 ROC and low-FPR region.
8. `08_lrt_vs_wald_piE.py`: compare LRT with local covariance/Wald pi_E significance.
9. `09_classify_h1_empirical.py`: attach empirical p-values and calibrated classes to H1.

`run_all.sh` executes tests 00--09.

The primary alpha is centralized in `lrt_common.py` as `PRIMARY_ALPHA = 0.001`.
Changing it there changes the primary event classification consistently.

##### Physical event characterization

The compact production export intentionally omitted generating truth. Before
physical characterization, create one joined table from the original generating
catalog:

```bash
python characterization/10_prepare_truth_join.py --catalog /path/to/original_H1_catalog.parquet
```

The join uses `catalog_row`. If the original raw catalog does not have an
explicit `catalog_row`, its row position is used, matching the production meaning
of `catalog_row`. The script records that choice and the resolved column mapping
in a metadata JSON and aborts if any H1 row cannot be matched.

Then run:

11. `11_detection_efficiency_1d.py`: efficiency versus truth and sampling variables.
12. `12_detection_efficiency_maps.py`: 2D efficiency maps in physical parameter space.
13. `13_parallax_recovery.py`: true versus fitted parallax-vector recovery.
14. `14_covariance_coverage.py`: 2D pi_E covariance coverage by LRT class.

or:

```bash
bash characterization/run_all_after_truth_join.sh
```

##### Outputs

Tables are written below:

- `analysis/lrt/results/lrt_validation/`
- `analysis/lrt/results/characterization/`

Figures are written below:

- `analysis/lrt/figures/lrt_validation/`
- `analysis/lrt/figures/characterization/`

Production inputs are never modified.

### LRT analysis report

*Source: `docs/history/analysis/lrt/report/README.md`. Written in `analysis/lrt/report/`. Added 2026-09-24.*

#### LRT analysis report

This directory contains the LaTeX report for the LSSTMONTS hidden-parallax likelihood-ratio analysis.

The current `build_figure_manifest.py` contains curated, figure-specific scientific interpretations for the LRT validation figures inspected on 2026-09-22. Future/unknown figures are still included automatically with a generic fallback note.

##### Build

From the repository root:

```bash
python analysis/lrt/report/build_figure_manifest.py
cd analysis/lrt/report
pdflatex lrt_analysis_report.tex
pdflatex lrt_analysis_report.tex
```

The report never reruns simulations or fits.

### LRT paper-figure formatting update

*Source: `README_PAPER_FIGURES.md`. Written in `./`. Added 2026-09-24.*

#### LRT paper-figure formatting update

This bundle is a presentation-only refactor of the existing LRT figure scripts.

##### Scientific invariants

The update does **not** change:
- datasets or input paths;
- event selections;
- calibrated LRT thresholds;
- bin edges or minimum-count rules;
- Monte-Carlo seeds/sample counts;
- fit parameters or covariance calculations;
- reported statistics.

It changes figure presentation only.

##### Global paper style

New helper:

`analysis/lrt/plotting/paper_style.py`

It provides:
- consistent serif/STIX typography;
- journal-scale font sizes and line weights;
- colorblind-safe line cycle;
- constrained layout;
- 300 dpi PNG output;
- vector PDF companions;
- panel labels `(a)`, `(b)`, ... for multi-panel figures.

All existing PNG filenames are preserved for backwards compatibility.
Every updated figure script also writes a PDF with the same stem.

##### Layout changes

- `tight_layout()` and figure-level `suptitle` calls were removed.
- Single-panel plot titles were removed; titles belong in the manuscript caption.
- Multi-panel headings were retained where they identify distinct panels.
- Multi-panel figures now receive compact panel labels.
- Optional free-text boxes that could cover data were removed.
- Figure dimensions were normalized for double-column journal use.
- Script 38 was re-laid out so the model/CV information is in a dedicated
  text area rather than on top of the data panel.
- Script 30 was formatted for consistency but remains scientifically
  excluded from the main narrative.

##### Installation

From the repository root, first make a safety copy or commit your current work.

Then copy the bundle over the repository tree, preserving paths.

After copying:

```bash
python -m compileall -q analysis/lrt
```

##### Regenerating figures

Run the figure scripts from the repository root as before. Existing PNGs are
overwritten with paper-formatted versions and vector PDFs are created next
to them.

Some scripts (notably the MC propagation / flexible-model diagnostics) do
more than simple plotting and may take longer to rerun. Their scientific
configuration was not changed.

##### Updating the presentation/manuscript to PDF figures

Use:

```bash
python tools/paperize_tex_figures.py path/to/presentation.tex
```

This changes figure references ending in `.png` to `.pdf` and makes a
`.bak` copy of the TeX file first.

Then compile with:

```bash
bash tools/compile_latex_clean.sh path/to/presentation.tex
```

The compile helper uses `latexmk -halt-on-error` and prints relevant layout
warnings from the log.

