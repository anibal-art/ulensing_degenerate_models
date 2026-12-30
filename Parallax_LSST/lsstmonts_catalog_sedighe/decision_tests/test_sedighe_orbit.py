#!/usr/bin/env python3
"""
End-to-end test of lrt_engine/sedighe_orbit.py.

Compares the PSPL magnification computed by pyLIMA with the Sedighe orbit patch
(earth_orbit("sedighe") + transform_catalog_parameters) against a direct evaluation of
lightcurve() in SSajadian54/Microlensing_LSST/RubinMicroLF.cpp, ported line by line below.
The port is only a reference (oracle) for this test, not a simulator.

Two controls show that the test is sensitive to the conventions it checks:
  * the same pyLIMA parameters without the patch (Astropy Earth orbit);
  * the patched model with u0 -> -u0 (mirrored trajectory).

Astropy (real) orbit, transform_catalog_parameters(..., orbit="astropy"):
  * annual_displacement(orbit="astropy") must reproduce pyLIMA's own annual deltas;
  * native pyLIMA (no patch, 'Annual' parallax) with the converted parameters must
    reproduce her trajectory with D(t) = real Earth position (pyLIMA ephemerides),
    anchored at the start of the survey, as in lightcurve().

Run from Parallax_LSST/lsstmonts_catalog_sedighe:
  python test_sedighe_orbit.py
"""
import sys
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

sys.path.insert(0, str(Path.cwd() / "lrt_engine"))
from sedighe_orbit import earth_orbit, transform_catalog_parameters, annual_displacement, gal_to_icrs   # noqa: E402
from pyLIMA.parallax.parallax import Earth_ephemerides                 # noqa: E402
from pyLIMA import event, telescopes                                   # noqa: E402
from pyLIMA.models import PSPL_model                                   # noqa: E402

ORIGIN_JD = 2461208.7013803166          # first night of baseline v5.3.0 / v5.3.5
YEAR = 365.2425
TOL = 1e-6

# MONTsave.dat values (days of t0 counted from the start of the survey)
EVENTS = {
    "LC2500": dict(l=272.50, b=-14.75, t0=2809.03879, tE=16.441593, u0=0.356705, piE=0.9750987, xi_deg=7.671840),
    "LC68900": dict(l=276.25, b=1.00, t0=1354.46512, tE=95.068397, u0=0.676134, piE=0.4436963, xi_deg=205.058488),
}


def sajadian_u(tau, e):
    """|u| of lightcurve() in RubinMicroLF.cpp; tau = days since the start of the survey."""
    tetp = np.pi / 3.0
    omegae = 2.0 * np.pi / YEAR
    vearth = omegae
    lon = e["l"]                                   # s.lon in [0, 360)
    TET = (360.0 - lon) * np.pi / 180.0
    tetd = TET - 2.0 * np.pi if TET > np.pi else TET
    deltao = np.pi - abs(tetd)
    if tetd < 0.0:
        deltao = -deltao
    FI = np.radians(e["b"])
    xi = np.radians(e["xi_deg"])

    def ve(tt):
        dvex = +vearth * np.sin(omegae * tt + np.pi / 2.0) / omegae
        dvey = -vearth * np.cos(omegae * tt + np.pi / 2.0) / omegae
        n1 = np.cos(tetp) * dvex * np.sin(deltao) - dvey * np.cos(deltao)
        vx = -np.cos(tetp) * dvex * np.cos(deltao) - dvey * np.sin(deltao)
        n2 = -np.sin(FI) * vx + np.cos(FI) * np.sin(tetp) * dvex
        return n1, n2

    n1, n2 = ve(tau)
    m1, m2 = ve(0.0)
    ux = -e["u0"] * np.sin(xi) + (tau - e["t0"]) * np.cos(xi) / e["tE"] + e["piE"] * (n1 - m1)
    uy = e["u0"] * np.cos(xi) + (tau - e["t0"]) * np.sin(xi) / e["tE"] + e["piE"] * (n2 - m2)
    return np.hypot(ux, uy)


def A_pspl(uu):
    return (uu ** 2 + 2) / (uu * np.sqrt(uu ** 2 + 4))


def sajadian_u_real(tau, e, ra, dec):
    """Her lightcurve() with D(t) = real Earth position (pyLIMA ephemerides), same anchoring."""
    lr, br = np.radians(e["l"]), np.radians(e["b"])
    e_l, e_b = gal_to_icrs([[-np.sin(lr), np.cos(lr), 0.0],
                            [-np.sin(br) * np.cos(lr), -np.sin(br) * np.sin(lr), np.cos(br)]])
    X, _ = Earth_ephemerides(ORIGIN_JD + np.asarray(tau, float))
    X0, _ = Earth_ephemerides(np.array([ORIGIN_JD]))
    dX = X - X0[0]
    xi = np.radians(e["xi_deg"])
    ux = -e["u0"] * np.sin(xi) + (tau - e["t0"]) * np.cos(xi) / e["tE"] + e["piE"] * (dX @ e_l)
    uy = e["u0"] * np.cos(xi) + (tau - e["t0"]) * np.sin(xi) / e["tE"] + e["piE"] * (dX @ e_b)
    return np.hypot(ux, uy)


def pylima_A(jd, ra, dec, p, kind="Full", return_event=False):
    order = np.argsort(jd)
    ts = jd[order]
    ev = event.Event(ra=ra, dec=dec)
    tel = telescopes.Telescope(name="T", camera_filter="r", location="Earth",
                               lightcurve=np.c_[ts, np.full_like(ts, 20.0), np.full_like(ts, 0.01)],
                               lightcurve_names=["time", "mag", "err_mag"], lightcurve_units=["JD", "mag", "mag"])
    ev.telescopes.append(tel)
    model = PSPL_model.PSPLmodel(ev, parallax=[kind, float(p.get("t0_parallax", p["t0"]))])
    vec = [p["t0"], p["u0"], p["tE"], p["piEN"], p["piEE"], 1.0, 1.0]
    a = np.asarray(model.model_magnification(tel, model.compute_pyLIMA_parameters(vec)), float)
    out = np.empty_like(a)
    out[order] = a
    if return_event:
        return out, ev, tel, order
    return out


# MONTsave_2 events with strong parallax (real orbit only): their closest approach is far
# from the catalogue t0 (MS2_78: catalogue t0 = 160 d, closest approach of the survey at
# about 529 d); transform_catalog_parameters must find the closest approach of the whole
# survey, which the check below compares with a brute-force search of |u|.
FALLBACK_EVENTS = {
    "MS2_11": dict(l=272.50, b=-20.0, t0=886.81185, tE=7.095324, u0=0.485835, piE=6.1039551, xi_deg=1.674027),
    "MS2_35": dict(l=272.50, b=-20.0, t0=509.62109, tE=20.036588, u0=0.116306, piE=7.2114888, xi_deg=163.804014),
    "MS2_78": dict(l=272.50, b=-20.0, t0=160.12842, tE=57.598053, u0=0.373008, piE=2.9089019, xi_deg=8.522239),
}


def main():
    ok_all = True
    for name, e in {**EVENTS, **FALLBACK_EVENTS}.items():
        c = SkyCoord(l=e["l"] * u.deg, b=e["b"] * u.deg, frame="galactic").icrs
        ra, dec = float(c.ra.deg), float(c.dec.deg)
        row = {"t0": ORIGIN_JD + e["t0"], "tE": e["tE"], "u0": e["u0"], "piEN": e["piE"], "piEE": 0.0}
        base = {"xi_rad": np.radians(e["xi_deg"]), "l_deg": e["l"], "b_deg": e["b"]}
        tau = np.unique(np.r_[np.linspace(e["t0"] - 5 * e["tE"], e["t0"] + 5 * e["tE"], 4001),
                              np.arange(0.0, 3653.0, 2.0)])
        jd = ORIGIN_JD + tau
        fallback = name in FALLBACK_EVENTS
        if fallback:
            print(f"\n{name} (strong parallax, real orbit only):")
        else:
            geo = transform_catalog_parameters(row, base, ORIGIN_JD)
        if not fallback:
            A_ref = A_pspl(sajadian_u(tau, e))
            with earth_orbit("sedighe", origin_jd=ORIGIN_JD):
                A_sed = pylima_A(jd, ra, dec, geo)
                A_mir = pylima_A(jd, ra, dec, dict(geo, u0=-geo["u0"]))
            A_ast = pylima_A(jd, ra, dec, geo)

            rel = lambda A: np.max(np.abs(A / A_ref - 1))
            ok = rel(A_sed) < TOL
            ok_all &= ok
            print(f"\n{name}: geocentric t0 = {geo['t0'] - ORIGIN_JD:.3f} d, u0 = {geo['u0']:+.4f}, tE = {geo['tE']:.3f} d, "
                  f"piEN = {geo['piEN']:+.4f}, piEE = {geo['piEE']:+.4f}")
            print(f"  Amax reference {A_ref.max():.5f} at t = {tau[np.argmax(A_ref)]:.2f} d | "
                  f"patched pyLIMA {A_sed.max():.5f} at t = {tau[np.argmax(A_sed)]:.2f} d")
            print(f"  max |A/A_ref - 1|: patched {rel(A_sed):.2e}  [{'PASS' if ok else 'FAIL'}] | "
                  f"controls: Astropy orbit {rel(A_ast):.2e}, mirrored u0 {rel(A_mir):.2e}")

        # ---- real (Astropy) orbit ----------------------------------------------------
        geo_r = transform_catalog_parameters(row, base, ORIGIN_JD, orbit="astropy", verbose=False)
        A_real_ref = A_pspl(sajadian_u_real(tau, e, ra, dec))
        A_real, ev, tel, order = pylima_A(jd, ra, dec, geo_r, kind="Annual", return_event=True)
        own = np.empty_like(tel.deltas_positions["photometry"])
        own[:, order] = tel.deltas_positions["photometry"]
        tref = geo_r.get("t0_parallax", geo_r["t0"])
        mine = (annual_displacement(jd, tref, ORIGIN_JD, orbit="astropy") @ np.column_stack([ev.North, ev.East])).T
        err_d = np.max(np.abs(mine - own))
        err_A = np.max(np.abs(A_real / A_real_ref - 1))
        ok_r = (err_d < 1e-9) and (err_A < TOL)
        if fallback:                                     # closest approach of the whole survey
            grid = np.arange(-20.0, 3672.0, 0.05)
            t_min = grid[int(np.argmin(sajadian_u_real(grid, e, ra, dec)))]
            ok_peak = abs((tref - ORIGIN_JD) - t_min) < 0.1
            ok_r &= ok_peak
            print(f"  t0_parallax = {tref - ORIGIN_JD:.3f} d, brute-force min |u| at {t_min:.2f} d "
                  f"[{'PASS' if ok_peak else 'FAIL'}], t0_parallax - geocentric t0 = {tref - geo_r['t0']:+.3f} d")
        ok_all &= ok_r
        print(f"  real orbit: geocentric t0 = {geo_r['t0'] - ORIGIN_JD:.3f} d, u0 = {geo_r['u0']:+.4f}, tE = {geo_r['tE']:.3f} d | "
              f"max |deltas - pyLIMA deltas| {err_d:.1e} AU | max |A/A_ref - 1| {err_A:.2e}  [{'PASS' if ok_r else 'FAIL'}] | "
              f"Amax real {A_real_ref.max():.4f}" + ("" if fallback else f" vs her orbit {A_ref.max():.4f}"))

    print("\nRESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
