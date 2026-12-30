"""Materialize one Sedighe catalogue event with roman_rubin main.

catalog row -> prepared row (sedighe_catalog) -> t0 from the first MAF
timestamp -> materialized roman_rubin row (fsource/ftotal/blend_ratio for
the catalogue-visible bands, piEN/piEE from xi) -> pre-fit detectability on
a no-parallax reference simulation -> H0 or H1 simulation with
simulation.simulate_event.sim_event -> Event_<row>.h5 (read_save.save_sim).

Same API as the historical validation/production_profiling/
standalone_materialize.py: preload_catalog_window() and materialize_event().
The photometric-noise seed is the catalogue row, as before.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sedighe_catalog as sc
import detectability as det
from photometry.constants import SIMULATION_BAND_ZERO_POINTS as ZP
from read_save import save_sim
from simulation.simulate_event import sim_event

CONFIG = sc.CONFIG
SIMULATION = CONFIG["simulation"]


def _expand(value):
    return os.path.expandvars(os.path.expanduser(str(value)))


COLUMNS_FILE = Path(_expand(CONFIG["input"]["columns_file"]))
DATA_FILE = Path(_expand(CONFIG["input"]["data_file"]))

WORKER_CONFIG = {
    "path_ephemerides": None,
    "use_roman": False,
    "use_rubin": True,
    "rubin_pointing_mode": SIMULATION["rubin_pointing_mode"],
    "rubin_cache_cell_deg": SIMULATION["rubin_cache_cell_deg"],
    "rubin_opsim_db_path": _expand(CONFIG["rubin"]["opsim_db_path"]),
    "rubin_sim_data_dir": _expand(CONFIG["rubin"]["sim_data_dir"]),
    "rubin_throughputs_dir": _expand(CONFIG["rubin"]["throughputs_dir"]),
}

if bool(CONFIG["observing"].get("use_roman", False)):
    raise NotImplementedError("This study is Rubin-only (use_roman=false).")

# How the catalogue event becomes pyLIMA parameters.
#   "geocentric_at_t0" (default, earlier runs): t0 = first visible MAF timestamp
#       of the field + t0_catalog_days; piE, xi taken as geocentric at t0_par = t0.
#   "catalog_heliocentric": Sedighe's trajectory (RubinMicroLF.cpp, lightcurve()),
#       heliocentric line + piE [D(t) - D(origin)] with the real Earth D (astropy),
#       origin = first night of the OpSim; converted to geocentric (t0, u0, tE,
#       piEN, piEE, t0_parallax) by sedighe_orbit.transform_catalog_parameters.
TRAJECTORY = str(CONFIG.get("sedighe", {}).get("trajectory", "geocentric_at_t0"))
T0_ORIGIN = str(CONFIG["input"].get("t0_origin", "first_maf_timestamp"))

if TRAJECTORY not in ("geocentric_at_t0", "catalog_heliocentric"):
    raise ValueError(f"unknown sedighe.trajectory {TRAJECTORY!r}")
if TRAJECTORY == "catalog_heliocentric" and T0_ORIGIN != "first_opsim_night":
    raise ValueError("sedighe.trajectory=catalog_heliocentric needs input.t0_origin=first_opsim_night")
if TRAJECTORY == "geocentric_at_t0" and T0_ORIGIN != "first_maf_timestamp":
    raise ValueError("sedighe.trajectory=geocentric_at_t0 needs input.t0_origin=first_maf_timestamp")

# Optional sample: only these catalogue rows are simulated (the others return
# status "not_detectable"). CSV with a column "catalog_row".
_SAMPLE_FILE = CONFIG.get("selection", {}).get("catalog_rows_file")
_SAMPLE_ROWS = None


def sample_rows():
    """Rows of the configured sample (read once), or None without a sample."""
    global _SAMPLE_ROWS

    if _SAMPLE_FILE and _SAMPLE_ROWS is None:
        _SAMPLE_ROWS = frozenset(
            pd.read_csv(Path(_expand(_SAMPLE_FILE)))["catalog_row"].astype(int).tolist()
        )
        print(f"[sample] {len(_SAMPLE_ROWS)} catalogue rows from {_expand(_SAMPLE_FILE)}", flush=True)

    return _SAMPLE_ROWS

_OPSIM_ORIGIN_JD = None


def first_opsim_night_jd():
    """JD of the first visit of the whole OpSim (Sedighe's t = 0)."""
    global _OPSIM_ORIGIN_JD

    if _OPSIM_ORIGIN_JD is None:
        import sqlite3

        con = sqlite3.connect(f"file:{WORKER_CONFIG['rubin_opsim_db_path']}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
            table = "observations" if "observations" in tables else "SummaryAllProps"
            (mjd,) = con.execute(f"select min(observationStartMJD) from {table}").fetchone()
        finally:
            con.close()
        _OPSIM_ORIGIN_JD = float(mjd) + 2400000.5
        print(f"[t0-origin] first OpSim night: MJD {mjd:.9f}", flush=True)

    return _OPSIM_ORIGIN_JD


def apply_t0_from_first_opsim_night(base_row):
    """t0_jd = first night of the OpSim + t0_catalog_days."""
    base_row = base_row.copy()
    t0_catalog_days = float(base_row["t0_catalog_days"])

    if not np.isfinite(t0_catalog_days):
        raise RuntimeError(f"t0_catalog_days not finite: {t0_catalog_days}")

    origin = first_opsim_night_jd()
    base_row["t0_reference_jd"] = origin
    base_row["t0_reference_mjd"] = origin - 2400000.5
    base_row["t0_reference_source"] = "min(observationStartMJD) of the whole OpSim"
    base_row["t0_origin"] = "first_opsim_night"
    base_row["t0_jd"] = origin + t0_catalog_days
    return base_row

_RUBIN_CONFIGURED = False
_RAW = None
_RAW_START = None
_RAW_STOP = None


def configure_rubin():
    """Point roman_rubin to the Rubin data of the production config."""
    global _RUBIN_CONFIGURED

    if not _RUBIN_CONFIGURED:
        sc.stp.configure_rubin_paths(
            rubin_sim_data_dir=WORKER_CONFIG["rubin_sim_data_dir"],
            rubin_throughputs_dir=WORKER_CONFIG["rubin_throughputs_dir"],
            rubin_opsim_db_path=WORKER_CONFIG["rubin_opsim_db_path"],
        )
        _RUBIN_CONFIGURED = True


def preload_catalog_window(row_start, row_stop):
    """Preload one contiguous raw-catalog window for repeated row access."""
    global _RAW, _RAW_START, _RAW_STOP

    row_start, row_stop = int(row_start), int(row_stop)

    if row_start < 0 or row_stop <= row_start:
        raise ValueError(f"invalid window [{row_start}, {row_stop})")

    raw = sc.load_raw_catalog(
        COLUMNS_FILE,
        DATA_FILE,
        nrows=row_stop - row_start,
        catalog_row_start=row_start,
        catalog_row_stop=row_stop,
    ).reset_index(drop=True)

    if len(raw) != row_stop - row_start:
        raise RuntimeError(
            f"preload returned {len(raw)} rows for [{row_start}, {row_stop})"
        )

    _RAW, _RAW_START, _RAW_STOP = raw, row_start, row_stop
    print(f"[catalog-cache] preloaded raw rows [{row_start}, {row_stop}) n={len(raw)}", flush=True)


def load_one_catalog_row(catalog_row):
    """Load and prepare exactly one raw catalogue row."""
    catalog_row = int(catalog_row)

    if _RAW is not None and _RAW_START <= catalog_row < _RAW_STOP:
        raw = _RAW.iloc[[catalog_row - _RAW_START]].copy().reset_index(drop=True)
    else:
        raw = sc.load_raw_catalog(
            COLUMNS_FILE,
            DATA_FILE,
            nrows=1,
            catalog_row_start=catalog_row,
            catalog_row_stop=catalog_row + 1,
        )

    return sc.prepare_catalog(raw, max_base_events=1, catalog_row_offset=catalog_row)


def event_row_from_catalog(base_row):
    """
    Materialized roman_rubin row of one prepared catalogue event.

    geocentric_at_t0: tE, u0, rho come from the catalogue; t0 = first visible
    MAF timestamp + t0_catalog_days; piEN/piEE from piE and xi.
    catalog_heliocentric: t0, u0, tE, piEN, piEE, t0_parallax from Sedighe's
    trajectory with the real Earth orbit (see TRAJECTORY above); rho as given. For every visible band,
    F_source = 10^(0.4 (ZP - m_source)) and F_total = F_source / f_s, with
    f_s = F_source / F_total the catalogue blending factor.
    """
    if TRAJECTORY == "catalog_heliocentric":
        from sedighe_orbit import transform_catalog_parameters

        geo = transform_catalog_parameters(
            {
                "t0": float(base_row["t0_jd"]),
                "tE": float(base_row["tE_catalog_days"]),
                "u0": float(base_row["u0"]),
                "piEN": float(base_row["piE"]),
                "piEE": 0.0,
            },
            {
                "xi_rad": float(base_row["xi_rad"]),
                "l_deg": float(base_row["l_deg"]),
                "b_deg": float(base_row["b_deg"]),
            },
            float(base_row["t0_reference_jd"]),
            orbit="astropy",
            verbose=False,
        )
        t0, u0, tE = geo["t0"], geo["u0"], geo["tE"]
        piEN, piEE, t0_parallax = geo["piEN"], geo["piEE"], geo["t0_parallax"]
    else:
        piEN, piEE, _ = sc.parallax_components_from_catalog(base_row)
        t0 = float(base_row["t0_jd"])
        u0 = float(base_row["u0"])
        tE = float(base_row["tE_catalog_days"])
        t0_parallax = t0

    active = sc._visible_bands_from_row(base_row, mode=sc.BAND_AVAILABILITY_MODE)

    if str(sc.BAND_AVAILABILITY_MODE).lower() == "all":
        # With every band allowed, a band whose catalogue source fraction is 0
        # (source absent there, e.g. MONTsave_2 row 54177 in u) is left out.
        active = [band for band in active if float(base_row[f"blend_{band}"]) > 0.0]
    mags = {band: float(base_row[band]) for band in sc.SOURCE_MAG_COLUMNS}

    row = {
        "catalog_row": int(base_row["catalog_row"]),
        "t0": float(t0),
        "t0_parallax": float(t0_parallax),
        "u0": float(u0),
        "tE": float(tE),
        "rho": float(base_row["rho"]),
        "piEN": float(piEN),
        "piEE": float(piEE),
        "ra": float(base_row["ra"]),
        "dec": float(base_row["dec"]),
        "maf_ra": float(base_row["ra"]),
        "maf_dec": float(base_row["dec"]),
        **mags,
        "y": mags["Y"],
        "W149": mags["Y"],
        "active_bands": list(active),
    }

    for band in active:
        source_fraction = float(base_row[f"blend_{band}"])

        if not (np.isfinite(source_fraction) and 0.0 < source_fraction <= 1.0):
            raise ValueError(f"invalid source fraction for {band}: {source_fraction}")

        fsource = sc._mag_to_flux(mags["Y" if band == "y" else band], ZP[band])
        ftotal = fsource / source_fraction
        row[f"fsource_{band}"] = fsource
        row[f"ftotal_{band}"] = ftotal
        row[f"blend_ratio_{band}"] = (ftotal - fsource) / fsource

    return row


def _simulate(i, row, truth_parallax):
    return sim_event(
        i,
        row,
        None,
        "FSPL",
        time_window=SIMULATION.get("time_window", None),
        use_roman=False,
        use_rubin=True,
        truth_parallax=bool(truth_parallax),
        rubin_pointing_mode=SIMULATION["rubin_pointing_mode"],
        rubin_cache_cell_deg=SIMULATION["rubin_cache_cell_deg"],
        apply_detection_criteria=False,
        apply_photometric_filter=bool(SIMULATION["apply_photometric_filter"]),
    )


def _detectability(i, row, generating_model):
    """Pre-fit gate on a reference simulation; the RNG state is restored."""
    detect_cfg = det._prefit_detectability_config()

    if not detect_cfg["enabled"]:
        return True, {}, None

    current_truth = detect_cfg["reference_model"] == "current_truth"
    reference_parallax = generating_model == "H1" if current_truth else False

    state = np.random.get_state()

    try:
        reference = _simulate(i, row, reference_parallax)
    finally:
        np.random.set_state(state)

    model, _, valid = reference
    metrics = det._compute_prefit_detectability_metrics(model, row, detect_cfg)
    metrics["detectability_reference_has_required_data"] = bool(valid)

    if not valid:
        metrics = det._prefit_force_failure(metrics, "no_required_data")

    passed = bool(metrics.get("detectability_pass", False)) and not detect_cfg["audit_only"]

    return passed, metrics, reference if current_truth else None


def materialize_event(catalog_row, out_dir, timing=None, generating_model="H1"):
    """Materialize one event; same return contract as standalone_materialize."""
    if generating_model not in ("H0", "H1"):
        raise ValueError(f"generating_model must be 'H0' or 'H1', got {generating_model!r}")

    t = timing if timing is not None else {}

    rows = sample_rows()
    if rows is not None and int(catalog_row) not in rows:
        return {"catalog_row": catalog_row, "status": "not_detectable", "not_in_sample": True, **t}

    configure_rubin()

    t0 = time.time()
    prepared, invalid = load_one_catalog_row(catalog_row)
    t["load_prepare_s"] = time.time() - t0

    if len(prepared) == 0:
        return {
            "catalog_row": catalog_row,
            "status": "invalid_catalog_row",
            "invalid_reason": invalid.iloc[0].to_dict() if len(invalid) else None,
        }

    t0 = time.time()
    if T0_ORIGIN == "first_opsim_night":
        base_row = apply_t0_from_first_opsim_night(prepared.iloc[0])
    else:
        base_row = sc.apply_t0_from_first_maf_timestamp(prepared.iloc[0].copy(), WORKER_CONFIG)
    t["t0_resolve_s"] = time.time() - t0

    t0 = time.time()
    row = event_row_from_catalog(base_row)
    i = int(catalog_row)
    t["setup_s"] = time.time() - t0

    t0 = time.time()
    passed, metrics, reused = _detectability(i, row, generating_model)
    # Scalar detectability metrics travel with the result (the runner writes them
    # to detectability_metrics.jsonl), also for rejected and audit-only rows.
    det_out = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in (metrics or {}).items()
               if k.startswith("detectability_") and np.isscalar(v)}

    if not passed:
        t["simulate_s"] = time.time() - t0
        return {"catalog_row": catalog_row, "status": "not_detectable", **det_out, **t}

    if reused is not None:
        model, params, valid = reused
    else:
        model, params, valid = _simulate(i, row, generating_model == "H1")

    t["simulate_s"] = time.time() - t0

    if not valid:
        return {"catalog_row": catalog_row, "status": "not_detectable", **t}

    t0 = time.time()
    catalog_frame = pd.DataFrame([dict(base_row)])
    save_sim(
        i, 0, 0, "sedighe_lsstmonts", "sedighe_lsstmonts", str(out_dir),
        model, params, row, catalog_frame, catalog_frame,
    )
    t["save_h5_s"] = time.time() - t0

    return {
        "catalog_row": catalog_row,
        "status": "materialized",
        "h5_path": os.path.join(str(out_dir), f"Event_{i}.h5"),
        "global_i": i,
        **det_out,
        **t,
    }
