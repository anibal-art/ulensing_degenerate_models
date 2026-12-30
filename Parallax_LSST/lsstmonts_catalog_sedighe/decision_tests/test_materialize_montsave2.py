#!/usr/bin/env python
"""End-to-end check of the catalog_heliocentric mode of lrt_engine/materialize.py.

For a few MONTsave_2 rows (10, 34 and 77 with a strong parallax: their closest
approach is far from the catalogue t0), the row that materialize builds
(event_row_from_catalog after apply_t0_from_first_opsim_night) must give, with
pyLIMA's annual parallax, the magnification of Sedighe's lightcurve() with the real
Earth orbit (oracle sajadian_u_real of test_sedighe_orbit.py). Only the model is
compared; no MAF, noise or fit is involved.

Run on che from Parallax_LSST/lsstmonts_catalog_sedighe, with the production
environment variables set (ROMAN_RUBIN_DIR, PARALLAX_LSST_BASE, RUBIN_SIM_DATA_DIR, ...):
  LRT_CONFIG=configs/production/LRT_TWO_FIT_V2_MONTSAVE2.json \
      python decision_tests/test_materialize_montsave2.py
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["ROMAN_RUBIN_DIR"])
sys.path.insert(0, str(Path.cwd() / "lrt_engine"))
sys.path.insert(0, str(Path.cwd() / "decision_tests"))

import materialize as mz                      # noqa: E402
import test_sedighe_orbit as tso              # noqa: E402  (helpers only; main() is guarded)

ROWS = [1, 4, 10, 34, 77]      # 0-based file rows; 10, 34, 77 (ids 11, 35, 78): strong parallax
TOL = 1e-6

if mz.TRAJECTORY != "catalog_heliocentric":
    raise SystemExit(f"config has sedighe.trajectory={mz.TRAJECTORY!r}; use LRT_TWO_FIT_V2_MONTSAVE2.json")

ok_all = True
for row_index in ROWS:
    prepared, invalid = mz.load_one_catalog_row(row_index)
    if len(prepared) == 0:
        print(f"row {row_index}: invalid catalogue row {invalid.iloc[0].to_dict() if len(invalid) else ''}")
        ok_all = False
        continue
    base = mz.apply_t0_from_first_opsim_night(prepared.iloc[0])
    r = mz.event_row_from_catalog(base)

    tso.ORIGIN_JD = float(base["t0_reference_jd"])          # oracle on the same origin
    e = dict(l=float(base["l_deg"]), b=float(base["b_deg"]), t0=float(base["t0_catalog_days"]),
             tE=float(base["tE_catalog_days"]), u0=float(base["u0"]), piE=float(base["piE"]),
             xi_deg=float(np.degrees(base["xi_rad"])))
    tau = np.unique(np.r_[np.linspace(e["t0"] - 5 * e["tE"], e["t0"] + 5 * e["tE"], 4001),
                          np.arange(0.0, 3653.0, 2.0)])
    jd = tso.ORIGIN_JD + tau

    A_ref = tso.A_pspl(tso.sajadian_u_real(tau, e, r["ra"], r["dec"]))
    A_row = tso.pylima_A(jd, r["ra"], r["dec"], r, kind="Annual")
    err = float(np.max(np.abs(A_row / A_ref - 1)))
    fallback = abs(r["t0"] - r["t0_parallax"]) > 1e-3
    grid = np.arange(-20.0, 3672.0, 0.05)
    t_min = grid[int(np.argmin(tso.sajadian_u_real(grid, e, r["ra"], r["dec"])))]
    ok_peak = abs((r["t0_parallax"] - tso.ORIGIN_JD) - t_min) < 0.1
    ok = (err < TOL) and ok_peak
    ok_all &= ok
    print(f"row {row_index} (id {int(base['catalog_event_id'])}): t0 = {r['t0'] - tso.ORIGIN_JD:.3f} d, "
          f"t0_parallax = {r['t0_parallax'] - tso.ORIGIN_JD:.3f} d{' (fallback)' if fallback else ''}, "
          f"u0 = {r['u0']:+.4f}, tE = {r['tE']:.3f} d, piEN = {r['piEN']:+.4f}, piEE = {r['piEE']:+.4f}, "
          f"bands {r['active_bands']} | max |A/A_ref - 1| = {err:.2e}, closest approach of the survey "
          f"{t_min:.2f} d [{'PASS' if ok else 'FAIL'}]")

print("\nRESULT:", "PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)
