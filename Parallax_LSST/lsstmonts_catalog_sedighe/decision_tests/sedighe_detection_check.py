#!/usr/bin/env python3
"""
Sajadian's detection criteria (RubinMicroLF.cpp, the code that wrote MONTsave*.dat),
applied to her catalogue events with her circular orbit and with the real (Astropy) orbit.

Only the magnification comes from pyLIMA (PSPL or FSPLarge, no limb darkening, as her
vbb.a1 = 0); the parameters are converted with transform_catalog_parameters of
lrt_engine/sedighe_orbit.py. Everything else follows her code:

  visits     OpSim visits whose pointing (fieldRA, fieldDec -> l, b) lies within 1.75 deg of
             the event node in a flat (l, b) distance; t = MJD - min(MJD of the OpSim);
             0 <= t <= Tobs. ndd = number of visits, timeobs = last - first visit.
  sampling   her time loop: tim from -20 d in steps dt (10 d far away, 3 d outside the
             visits, 0.1 x interval between visits inside: MONTsave rows have flagm = 1);
             a visit gi gives a point at the loop time tim when tim >= t[gi].
  points     magni = magb - 2.5 log10(A fb + 1 - fb) in the band of the visit; a point is
             kept if satu <= magni <= thre (fixed limits), error = Ivezic et al. (2019) with
             gamma = 0.038 (u) / 0.039, sigma_sys = 0.005 and the m5 of the visit; noise =
             Gaussian truncated at 3 sigma (the same draw per visit for every orbit).
  criteria   --criteria code (RubinMicroLF.cpp, what produced Flag_lensing of MONTsave*.dat):
             dchiL = |chi2(baseline) - chi2(true model)| >= 400, three consecutive points
             with |m - mbase| > 3 sigma, FWHM (catalogue) <= timeobs, ndd >= 10.
             --criteria manuscript (default; paperRubinML, Sect. 2.3-2.4): source detectable
             in >= 3 filters (DetectionFlag_*), N_data >= 10 kept points, >= 3 points brighter
             than the baseline by >= 5 sigma, FWHM < timeobs / 2, dchiL >= --dchi2-min (700),
             peak covered: >= 1 kept point on each side of the time of maximum magnification
             within FWHM / 2 (operational reading of "the peak is not in a seasonal gap"); the
             time of maximum magnification is the minimum of |u(t)| of her trajectory with the
             chosen orbit on a 0.25 d grid over the whole survey, not a sampled time.
             Both flags are written (flag_<orbit> = the chosen one, flagcode_<orbit>,
             flagms_<orbit>), with every component, so the sample can be rebuilt with
             another dchi2 threshold without simulating again.

Output: per-event CSV and a summary comparing with Flag_lensing, N_data and dchiLN of the
catalogue. With orbit "sedighe", N_data must agree exactly (it does not depend on noise)
and the flags up to noise: that validates this implementation. "astropy" gives the
effect of the real orbit. "none" (no parallax) is a reference.

Run from Parallax_LSST/lsstmonts_catalog_sedighe:
  python decision_tests/sedighe_detection_check.py --catalog <MONTsave_2.dat> \
      --opsim <baseline_v5.3.0_10yrs.db> --n 2000 --out decision_tests/results/detection_check
"""
import argparse, os, sqlite3, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

sys.path.insert(0, str(Path.cwd() / "lrt_engine"))
from sedighe_orbit import earth_orbit, ephemerides_for, gal_to_icrs, transform_catalog_parameters  # noqa: E402
from pyLIMA import event, telescopes                                   # noqa: E402
from pyLIMA.models import PSPL_model, FSPLarge_model                   # noqa: E402

YEAR = 365.2425
TOBS = 10.0 * YEAR
FOV = 1.75
THRE = np.array([23.8, 24.5, 24.0, 23.4, 22.7, 22.0])
SATU = np.array([16.0, 15.7, 15.1, 15.2, 14.5, 14.7])
GAMMA = np.array([0.038, 0.039, 0.039, 0.039, 0.039, 0.039])
SIGSYS = 0.005
BANDS = "ugrizy"
# MONTsave columns, 0-based (1-based list from S. Sajadian minus one)
C = dict(id=0, flag=1, lat=4, lon=5, tE=20, t0=22, u0=25, piE=28, rho=29, fwhm=30,
         magb=list(range(43, 49)), blend=list(range(49, 55)), ndata=67, dchiLN=68, xi=74,
         detflag=list(range(75, 81)))


def load_visits(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(observations)")]
    bcol = "band" if "band" in cols else "filter"
    o = pd.read_sql(f"SELECT fieldRA, fieldDec, {bcol} AS band, observationStartMJD AS mjd, "
                    f"fiveSigmaDepth AS m5 FROM observations", con)
    mjd0 = float(o.mjd.min())
    o["t"] = o.mjd - mjd0
    o = o[(o.t >= 0) & (o.t <= TOBS)].reset_index(drop=True)
    o["fi"] = o.band.astype(str).str.strip().str[0].str.lower().map({b: k for k, b in enumerate(BANDS)})
    o = o[o.fi.notna()].reset_index(drop=True)
    g = SkyCoord(ra=o.fieldRA.values * u.deg, dec=o.fieldDec.values * u.deg).galactic
    o["l"] = np.where(g.l.deg > 180, g.l.deg - 360, g.l.deg)
    o["b"] = g.b.deg
    return o, mjd0


def node_visits(o, lonn, lat):
    sel = (np.abs(o.b.values - lat) <= FOV) & (np.abs(o.l.values - lonn) <= FOV)
    sub = o[sel]
    sub = sub[np.hypot(sub.l.values - lonn, sub.b.values - lat) <= FOV]
    sub = sub.sort_values("t", kind="mergesort")
    return sub.t.values, sub.fi.values.astype(int), sub.m5.values


def sampling(t):
    """Her time loop (flagm = 1): returns, for each consumed visit, the loop time of its point."""
    ndd = len(t)
    if ndd == 0:
        return np.array([]), np.array([], int)
    minc = np.min(np.abs(np.diff(t))) if ndd > 1 else 10000.0
    tim, dt, gi = -20.0, 3.0, 0
    tend = float(np.float32(10.0 * YEAR + 20.0))
    tims, gis = [], []
    while tim < tend:
        if (tim >= 0.0 and tim <= TOBS and tim >= t[0] and tim <= t[ndd - 1]
                and 0 <= gi < ndd and tim >= t[gi]):
            tims.append(tim); gis.append(gi)
            gi += 1
        if tim < -50.0 or tim > 10.0 * YEAR + 50.0:
            dt = 10.0
        elif tim < t[0] or tim > t[ndd - 1]:
            dt = 3.0
        else:
            cade = (t[gi] - t[gi - 1]) if 0 < gi < ndd else minc
            dt = 0.1 * cade
        tim += dt
    return np.array(tims), np.array(gis, int)


def err_mag(m, fi, m5):
    x = 10.0 ** (0.4 * (m - m5))
    return np.sqrt(SIGSYS ** 2 + np.abs((0.04 - GAMMA[fi]) * x + GAMMA[fi] * x * x))


def truncated_normal(rng, n):
    out = np.empty(n)
    k = 0
    while k < n:
        z = rng.standard_normal(2 * (n - k) + 8)
        z = z[np.abs(z) <= 3.0]
        m = min(len(z), n - k)
        out[k:k + m] = z[:m]
        k += m
    return out


def magnification(jd, ra, dec, p, rho, parallax):
    order = np.argsort(jd, kind="mergesort")
    ts = jd[order]
    ev = event.Event(ra=ra, dec=dec)
    tel = telescopes.Telescope(name="T", camera_filter="r", location="Earth",
                               lightcurve=np.c_[ts, np.full_like(ts, 20.0), np.full_like(ts, 0.01)],
                               lightcurve_names=["time", "mag", "err_mag"], lightcurve_units=["JD", "mag", "mag"])
    ev.telescopes.append(tel)
    use_fs = rho > 0
    tpar = float(p.get("t0_parallax", p["t0"]))
    par = ["None", tpar] if parallax is None else [parallax, tpar]
    if use_fs:
        model = FSPLarge_model.FSPLargemodel(ev, parallax=par)
        vec = [p["t0"], p["u0"], p["tE"], rho]
    else:
        model = PSPL_model.PSPLmodel(ev, parallax=par)
        vec = [p["t0"], p["u0"], p["tE"]]
    if parallax is not None:
        vec += [p["piEN"], p["piEE"]]
    vec += [1.0, 1.0]
    a = np.asarray(model.model_magnification(tel, model.compute_pyLIMA_parameters(vec)), float)
    out = np.empty_like(a)
    out[order] = a
    return out


PEAK_STEP = 0.25
_EARTH_GRID = {}


def earth_grid(orbit, origin_jd):
    """Earth displacement D(t) - D(0) [AU, ICRS] on the peak-search grid, per orbit."""
    if orbit not in _EARTH_GRID:
        tau = np.arange(-20.0, TOBS + 20.0 + PEAK_STEP, PEAK_STEP)
        eph = ephemerides_for(orbit, origin_jd)
        pos, _ = eph(origin_jd + tau)
        pos0, _ = eph(np.array([origin_jd]))
        _EARTH_GRID[orbit] = (tau, np.asarray(pos) - np.asarray(pos0).reshape(1, 3))
    return _EARTH_GRID[orbit]


def peak_time(t0, tE, u0, piE, xi_deg, lonn, lat, orbit, origin_jd):
    """Time [d since origin] of the minimum of |u| of her lightcurve() trajectory."""
    tau, dX = earth_grid("astropy" if orbit == "none" else orbit, origin_jd)
    lr, br = np.radians(lonn), np.radians(lat)
    e_l, e_b = gal_to_icrs([[-np.sin(lr), np.cos(lr), 0.0],
                            [-np.sin(br) * np.cos(lr), -np.sin(br) * np.sin(lr), np.cos(br)]])
    xi = np.radians(xi_deg)
    p = 0.0 if orbit == "none" else piE
    ux = -u0 * np.sin(xi) + (tau - t0) * np.cos(xi) / tE + p * (dX @ e_l)
    uy = u0 * np.cos(xi) + (tau - t0) * np.sin(xi) / tE + p * (dX @ e_b)
    return float(tau[int(np.argmin(np.hypot(ux, uy)))])


def criteria(A, gis, tims, fi_v, m5_v, z_v, magb, fb, fwhm, tpk):
    fi = fi_v[gis]
    mag = magb[fi] - 2.5 * np.log10(A * fb[fi] + 1.0 - fb[fi])
    keep = (mag >= SATU[fi]) & (mag <= THRE[fi])
    tk = tims[keep]
    fi, mag, gk = fi[keep], mag[keep], gis[keep]
    e = err_mag(mag, fi, m5_v[gk])
    mo = mag + z_v[gk] * e
    chi1 = np.sum(((mo - mag) / e) ** 2)
    chi3 = np.sum(((mo - magb[fi]) / e) ** 2)
    big = np.abs(mo - magb[fi]) > 3.0 * e
    # her loop: flag_det when ndw > 2 (points already kept) and the last three kept points
    # deviate by > 3 sigma, i.e. triples (k-2, k-1, k) of kept points with k >= 3
    flag_det = bool(np.any(big[3:] & big[2:-1] & big[1:-2])) if len(big) >= 4 else False
    # manuscript: points brighter than the baseline by >= 5 sigma
    n5 = int(np.sum(magb[fi] - mo >= 5.0 * e))
    # manuscript: peak covered; tpk = time of maximum magnification of the model (peak_time)
    half = 0.5 * fwhm
    peak_cov = bool(np.any((tk >= tpk - half) & (tk <= tpk)) and np.any((tk >= tpk) & (tk <= tpk + half)))
    return dict(ndata=int(keep.sum()), dchiL=abs(chi3 - chi1), fdet=int(flag_det),
                n5sigma=n5, t_peak=tpk, peak_covered=int(peak_cov))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--opsim", required=True)
    ap.add_argument("--n", type=int, default=2000, help="events, half with Flag_lensing = 1 (0 = all)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--orbits", nargs="+", default=["sedighe", "astropy", "none"])
    ap.add_argument("--out", default="decision_tests/results/detection_check")
    ap.add_argument("--chunk", type=int, default=-1, help="process only this slice of the events (0-based)")
    ap.add_argument("--nchunks", type=int, default=1, help="number of contiguous slices")
    ap.add_argument("--criteria", choices=["manuscript", "code"], default="manuscript",
                    help="which flag goes into flag_<orbit> (both are always written)")
    ap.add_argument("--dchi2-min", type=float, default=700.0, help="manuscript dchi2 threshold")
    args, _ = ap.parse_known_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    cat = pd.read_csv(args.catalog, sep=r"\s+", header=None)
    rng = np.random.default_rng(args.seed)
    if args.n and args.n < len(cat):
        k = args.n // 2
        idx = np.r_[rng.choice(np.where(cat[C["flag"]] == 1)[0], k, replace=False),
                    rng.choice(np.where(cat[C["flag"]] == 0)[0], args.n - k, replace=False)]
        cat = cat.iloc[np.sort(idx)]
    tag = ""
    if args.chunk >= 0:
        cat = cat.iloc[np.array_split(np.arange(len(cat)), args.nchunks)[args.chunk]]
        tag = f"_{args.chunk:03d}"
    print(f"{len(cat)} events (Flag=1: {int((cat[C['flag']] == 1).sum())})", flush=True)

    visits, mjd0 = load_visits(args.opsim)
    origin_jd = mjd0 + 2400000.5
    print(f"OpSim {os.path.basename(args.opsim)}: {len(visits)} visits, origin MJD {mjd0:.6f}", flush=True)

    recs, cache, t_start = [], {}, time.time()
    for n_done, (_, r) in enumerate(cat.iterrows()):
        lonn = r[C["lon"]] - 360.0 if r[C["lon"]] > 180.0 else r[C["lon"]]
        lat = r[C["lat"]]
        key = (round(lonn, 2), round(lat, 2))
        if key not in cache:
            t_v, fi_v, m5_v = node_visits(visits, lonn, lat)
            tims, gis = sampling(t_v)
            cache[key] = (t_v, fi_v, m5_v, tims, gis)
        t_v, fi_v, m5_v, tims, gis = cache[key]
        ndd = len(t_v)
        timeobs = (t_v[-1] - t_v[0]) if ndd else 0.0
        magb = r[C["magb"]].values.astype(float)
        fb = r[C["blend"]].values.astype(float)
        rec = dict(id=int(r[C["id"]]), lon=lonn, lat=lat, flag_cat=int(r[C["flag"]]), ndata_cat=int(r[C["ndata"]]),
                   dchiL_cat=float(r[C["dchiLN"]]) * int(r[C["ndata"]]), ndd=ndd, n_points_loop=len(gis),
                   fwhm=float(r[C["fwhm"]]), timeobs=timeobs,
                   n_detflag_bands=int(np.sum(r[C["detflag"]].values.astype(float) == 1)))
        erng = np.random.default_rng([args.seed, int(r[C["id"]])])
        z_v = truncated_normal(erng, max(ndd, 1))
        if len(gis):
            c = SkyCoord(l=lonn * u.deg, b=lat * u.deg, frame="galactic").icrs
            row = {"t0": origin_jd + float(r[C["t0"]]), "tE": float(r[C["tE"]]), "u0": float(r[C["u0"]]),
                   "piEN": float(r[C["piE"]]), "piEE": 0.0}
            base = {"xi_rad": np.radians(float(r[C["xi"]])), "l_deg": lonn, "b_deg": lat}
            jd = origin_jd + tims
            for orb in args.orbits:
                try:
                    if orb == "none":
                        A = magnification(jd, c.ra.deg, c.dec.deg, row, float(r[C["rho"]]), None)
                    elif orb == "sedighe":
                        geo = transform_catalog_parameters(row, base, origin_jd, orbit="sedighe", verbose=False)
                        with earth_orbit("sedighe", origin_jd=origin_jd):
                            A = magnification(jd, c.ra.deg, c.dec.deg, geo, float(r[C["rho"]]), "Full")
                    else:
                        geo = transform_catalog_parameters(row, base, origin_jd, orbit="astropy", verbose=False)
                        A = magnification(jd, c.ra.deg, c.dec.deg, geo, float(r[C["rho"]]), "Annual")
                    tpk = peak_time(float(r[C["t0"]]), float(r[C["tE"]]), float(r[C["u0"]]),
                                    float(r[C["piE"]]), float(r[C["xi"]]), lonn, lat, orb, origin_jd)
                    k = criteria(A, gis, tims, fi_v, m5_v, z_v, magb, fb, rec["fwhm"], tpk)
                    fcode = int(rec["fwhm"] <= timeobs and k["dchiL"] >= 400.0 and k["fdet"] and ndd >= 10)
                    fms = int(rec["n_detflag_bands"] >= 3 and k["ndata"] >= 10 and k["n5sigma"] >= 3
                              and rec["fwhm"] < 0.5 * timeobs and k["dchiL"] >= args.dchi2_min
                              and k["peak_covered"])
                    rec.update({f"{name}_{orb}": val for name, val in k.items()})
                    rec.update({f"flagcode_{orb}": fcode, f"flagms_{orb}": fms,
                                f"flag_{orb}": fms if args.criteria == "manuscript" else fcode,
                                f"Amax_{orb}": float(A.max())})
                except Exception as exc:                                     # noqa: BLE001
                    rec[f"error_{orb}"] = repr(exc)[:200]
        recs.append(rec)
        if (n_done + 1) % 100 == 0:
            print(f"  {n_done + 1}/{len(cat)} events, {time.time() - t_start:.0f} s", flush=True)

    d = pd.DataFrame(recs)
    d.to_csv(out / f"detection_check{tag}.csv", index=False)
    lines = [f"events: {len(d)} | catalogue Flag=1: {int(d.flag_cat.sum())} | "
             f"flag_<orbit> = {args.criteria} criteria"
             + (f" (dchi2 >= {args.dchi2_min:g})" if args.criteria == "manuscript" else "")]
    for orb in args.orbits:
        if f"flag_{orb}" not in d:
            continue
        ok = d[f"flag_{orb}"].notna()
        f = d.loc[ok, f"flag_{orb}"].astype(int); fc = d.loc[ok, "flag_cat"]
        nd_eq = (d.loc[ok, f"ndata_{orb}"] == d.loc[ok, "ndata_cat"]).mean()
        lines.append(f"{orb:8s}: flag=1 {int(f.sum())} | agree with catalogue {np.mean(f == fc):.3f} | "
                     f"cat 1 -> 0: {int(((fc == 1) & (f == 0)).sum())} | cat 0 -> 1: {int(((fc == 0) & (f == 1)).sum())} | "
                     f"N_data equal to catalogue: {nd_eq:.3f} | errors: {int((~ok).sum())}")
    if {"flag_sedighe", "flag_astropy"} <= set(d.columns):
        s, a = d.flag_sedighe, d.flag_astropy
        lines.append(f"sedighe -> astropy (same noise): 1 -> 0: {int(((s == 1) & (a == 0)).sum())} | "
                     f"0 -> 1: {int(((s == 0) & (a == 1)).sum())} | unchanged: {np.mean(s == a):.3f}")
    txt = "\n".join(lines)
    (out / f"summary{tag}.txt").write_text(txt + "\n")
    print("\n" + txt)
    print(f"\nfiles in {out}/: detection_check{tag}.csv, summary{tag}.txt")


if __name__ == "__main__":
    main()
