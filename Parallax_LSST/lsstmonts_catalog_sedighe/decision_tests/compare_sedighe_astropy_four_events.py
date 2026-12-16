#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import astropy.units as units

from astropy.time import Time
from astropy.coordinates import (
    SkyCoord,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)

from pyLIMA.magnification.magnification_FSPL import (
    magnification_FSPL_Yoo,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "lrt_engine"))

from sedighe_orbit import (
    earth_ephemerides,
    gal_to_icrs,
)

CATALOG = ROOT.parent / "data_sedighe/MONTsave.dat"

REFERENCE = (
    ROOT / "decision_tests/results/sedighe_validation"
)

OUT = ROOT / "decision_tests/results/sedighe_vs_astropy"

OUT.mkdir(parents=True, exist_ok=True)

ORIGIN_JD = 2461208.7013803166

DEFAULT_EVENTS = [2500, 68900, 64800, 77500]


# ============================================================
# Original catalogue
# ============================================================

def load_catalog(event_ids):

    requested = set(event_ids)
    result = {}

    with CATALOG.open() as f:

        for line in f:

            fields = line.split()

            if not fields:
                continue

            eid = int(float(fields[0]))

            if eid not in requested:
                continue

            a = np.asarray(fields, dtype=float)

            assert len(a) == 104

            if eid in result:
                raise ValueError(f"Duplicate event {eid}")

            result[eid] = {
                "event": eid,
                "b": a[4],
                "l": a[5],
                "tE": a[20],
                "t0": a[22],
                "u0": a[25],
                "piE": a[28],
                "rho": a[29],
                "xi": a[74],
            }

    missing = requested - set(result)

    if missing:
        raise ValueError(f"Missing events: {missing}")

    return result


# ============================================================
# Earth heliocentric ephemerides
# ============================================================

def orbit_sedighe(jd):

    position, velocity = earth_ephemerides(
        jd,
        ORIGIN_JD,
    )

    return position


def orbit_astropy(jd):

    with solar_system_ephemeris.set("builtin"):

        time = Time(
            jd,
            format="jd",
            scale="utc",
        )

        earth, _ = get_body_barycentric_posvel(
            "earth",
            time,
        )

        sun, _ = get_body_barycentric_posvel(
            "sun",
            time,
        )

    return (
        earth.xyz - sun.xyz
    ).to_value(units.au).T


# ============================================================
# Coordinate transformations
# Same convention as the validated ABC experiment
# ============================================================

def geometry(p):

    l, b = np.deg2rad([
        p["l"],
        p["b"],
    ])

    sky = SkyCoord(
        l=l*units.rad,
        b=b*units.rad,
        frame="galactic",
    ).icrs

    ra, dec = sky.ra.rad, sky.dec.rad

    north = np.array([
        -np.sin(dec)*np.cos(ra),
        -np.sin(dec)*np.sin(ra),
        np.cos(dec),
    ])

    east = np.array([
        -np.sin(ra),
        np.cos(ra),
        0.0,
    ])

    basis = np.column_stack([
        north,
        east,
    ])

    e_l = np.array([
        -np.sin(l),
        np.cos(l),
        0.0,
    ])

    e_b = np.array([
        -np.sin(b)*np.cos(l),
        -np.sin(b)*np.sin(l),
        np.cos(b),
    ])

    R = basis.T @ gal_to_icrs([
        e_l,
        e_b,
    ]).T

    xi = np.deg2rad(p["xi"])

    direction = np.array([
        np.cos(xi),
        np.sin(xi),
    ])

    perp = np.array([
        -np.sin(xi),
        np.cos(xi),
    ])

    r_lin = -R @ (p["u0"]*perp)

    v_lin = -R @ direction/p["tE"]

    return basis, r_lin, v_lin


# ============================================================
# Physical trajectories
# ============================================================

def trajectories(t,p):

    t = np.asarray(t, dtype=float)

    jd = ORIGIN_JD+t

    basis,r_lin,v_lin = geometry(p)

    r_linear = (
        r_lin
        + (t-p["t0"])[:,None]*v_lin
    )

    # Original Sedighe orbital anchor.
    anchor = (
        orbit_sedighe(ORIGIN_JD) @ basis
    )

    P_s = orbit_sedighe(jd) @ basis

    P_a = orbit_astropy(jd) @ basis

    piE = p["piE"]

    # Same heliocentric trajectory for both orbits.
    r_hel = r_linear + piE*anchor

    r_sedighe = r_hel-piE*P_s

    r_astropy = r_hel-piE*P_a

    # Check that the difference is exclusively orbital.
    np.testing.assert_allclose(
        r_astropy-r_sedighe,
        -piE*(P_a-P_s),
        atol=1e-10,
        rtol=0,
    )

    return {
        "without": r_linear,
        "sedighe": r_sedighe,
        "astropy": r_astropy,
    }


# ============================================================
# Magnification
# ============================================================

def magnification(r,p):

    A = magnification_FSPL_Yoo(
        r[:,0],
        r[:,1],
        p["rho"],
        gamma=0.0,
    )

    return np.asarray(A).reshape(-1)


def curves(t,p):

    r = trajectories(t,p)

    A = {
        name: magnification(value,p)
        for name,value in r.items()
    }

    return A


# ============================================================
# Lightweight numerical check against existing simulations
# No simulation or figure regeneration
# ============================================================

def check_sedighe_reference(p):

    eid = p["event"]

    path = (
        REFERENCE / f"LC{eid}"
        / f"LC{eid}_patched_1.csv"
    )

    ref = np.loadtxt(
        path,
        delimiter=",",
        comments="#",
    )

    t = ref[:,0]

    A = curves(t,p)["sedighe"]

    error = np.max(
        np.abs(A-ref[:,1])
        / np.abs(ref[:,1])
    )

    print(
        f"  Sedighe reference MAXREL = {error:.6e}",
        flush=True,
    )

    # Small tolerance for differences in FSPL
    # limb-darkening implementation.
    if error > 1e-5:

        raise RuntimeError(
            "Sedighe convention mismatch: "
            f"MAXREL={error:.6e}"
        )

    return error


# ============================================================
# Four-event comparison
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--events",
        nargs="+",
        type=int,
        default=DEFAULT_EVENTS,
    )

    args = parser.parse_args()

    catalog = load_catalog(args.events)

    fig, axes = plt.subplots(
        (len(args.events)+1)//2,
        2,
        figsize=(14,10),
        squeeze=False,
    )

    summary = []

    for ax,eid in zip(
        axes.ravel(),
        args.events,
    ):

        p = catalog[eid]

        print(f"\nLC{eid}",flush=True)

        print(
            f"  t0={p['t0']:.6f} "
            f"tE={p['tE']:.6f} "
            f"u0={p['u0']:.6f} "
            f"rho={p['rho']:.7f} "
            f"piE={p['piE']:.6f} "
            f"xi={p['xi']:.6f}"
        )

        error = check_sedighe_reference(p)

        # Broad time grid to locate all peaks.
        t_coarse = np.linspace(
            0,
            3650,
            14601,
        )

        A_coarse = curves(
            t_coarse,p
        )

        peak_times = [
            t_coarse[np.argmax(value)]
            for value in A_coarse.values()
        ]

        left = max(
            0,
            min(peak_times)-3*p["tE"],
        )

        right = min(
            3650,
            max(peak_times)+3*p["tE"],
        )

        # Uniform dense grid for the comparison.
        t = np.linspace(
            left,
            right,
            20001,
        )

        A = curves(t,p)

        delta = A["astropy"]-A["sedighe"]

        result = {
            **p,
            "reference_maxrel": error,
            "RMS_delta_A": np.sqrt(
                np.mean(delta**2)
            ),
            "MAXABS_delta_A": np.max(
                np.abs(delta)
            ),
            "MAXABS_delta_mag": np.max(
                np.abs(
                    -2.5*np.log10(
                        A["astropy"]/A["sedighe"]
                    )
                )
            ),
        }

        for name,value in A.items():

            idx = np.argmax(value)

            result[f"Amax_{name}"] = value[idx]
            result[f"tmax_{name}"] = t[idx]

            print(
                f"  {name:8s}: "
                f"Amax={value[idx]:.8f} "
                f"tmax={t[idx]:.6f}"
            )

        result["delta_tmax"] = (
            result["tmax_astropy"]
            - result["tmax_sedighe"]
        )

        result["delta_Amax"] = (
            result["Amax_astropy"]
            - result["Amax_sedighe"]
        )

        print(
            "  RMS delta A:",
            result["RMS_delta_A"],
        )

        print(
            "  Delta tmax:",
            result["delta_tmax"],
        )

        summary.append(result)

        pd.DataFrame({
            "time_days": t,
            "A_without_parallax": A["without"],
            "A_sedighe": A["sedighe"],
            "A_astropy": A["astropy"],
            "delta_A": delta,
        }).to_csv(
            OUT/f"LC{eid}_comparison.csv",
            index=False,
        )

        ax.plot(
            t,
            A["without"],
            color="gray",
            ls=":",
            lw=1.8,
            label="Without parallax",
        )

        ax.plot(
            t,
            A["sedighe"],
            color="black",
            lw=2,
            label="Sedighe orbit",
        )

        ax.plot(
            t,
            A["astropy"],
            color="red",
            ls="--",
            lw=2,
            label="Astropy orbit",
        )

        ax.set_title(
            f"LC{eid} | "
            f"$t_E$={p['tE']:.1f} d | "
            f"$\\pi_E$={p['piE']:.3f}"
        )

        ax.set_xlabel(
            "Time since OpSim start [days]"
        )

        ax.set_ylabel("Magnification")

        ax.set_xlim(left,right)

        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)

    for ax in axes.ravel()[len(args.events):]:
        ax.set_visible(False)

    fig.suptitle(
        "Sedighe vs Astropy: same heliocentric trajectory",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        OUT/"four_events_lightcurves.png",
        dpi=220,
    )

    plt.close(fig)

    df = pd.DataFrame(summary)

    df.to_csv(
        OUT/"comparison_summary.csv",
        index=False,
    )

    print("\nSUMMARY")

    print(
        df[[
            "event",
            "tE",
            "u0",
            "piE",
            "Amax_sedighe",
            "Amax_astropy",
            "delta_tmax",
            "RMS_delta_A",
            "MAXABS_delta_A",
        ]].to_string(index=False)
    )

    print("\nOUTPUT:", OUT)


if __name__ == "__main__":
    main()
