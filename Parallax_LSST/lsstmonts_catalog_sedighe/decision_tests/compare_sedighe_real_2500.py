import os
import sys
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path.cwd()
event_id = 2500

out = root / "decision_tests/results/sedighe_examples"
out.mkdir(parents=True, exist_ok=True)

# Exact original catalogue row: Counter = 2500.
raw_row = """
2500 1 50 21 -14.75000 272.50000 120.27000 -59.11000 0 0.10604 0.8750 236.6745 2 0.09046 3.10938 140.7677 3.4460 5 0.1041 8.0 16.441593 0.736944 2809.03879 0.05123 77.60833 0.356705 0.0341574 0.8422215 0.9750987 0.0001848 14.520638 21.9710 12.7504 12.4860 17.4254 9.5193 6.6596 35.2386 25.8047 25.3953 30.2173 22.2097 19.3307 35.2386 25.8047 25.3953 30.2173 22.2097 19.3307 1.00000 1.00000 1.00000 1.00000 1.00000 1.00000 0.80425 0.59094 0.44594 0.32855 0.22704 0.20773 1.000 1.000 1.000 1.000 1.000 1.000 186 181.941 100317.3834320 158040.4503740 92.5000000 0.0507665 0.0068385 7.671840 0 0 0 0 1 1 -1.0000 -1.0000 -1.0000 -1.0000 -1.0000 -1.0000 -1.0000 -1.0000 -1.0000 2 0.04859 133.00958 0.00000 0.00000 0.00000 35.223 0.000 0.0 -0.00512 0.00184 -0.05588 -0.00500 0.054360
""".strip()

catalog = out / "LC2500_input.dat"
catalog.write_text(raw_row + "\n")

# Existing production configuration.
config = json.loads(
    (root / "configs/production/LRT_TWO_FIT_V2.json").read_text()
)

config["input"]["data_file"] = str(catalog)
config["sedighe"]["minimum_visible_filters"] = 1
config["selection"]["prefit_detectability"]["enabled"] = False

# Global OpSim time origin.
opsim_db = Path(os.path.expandvars(
    config["rubin"]["opsim_db_path"]
)).resolve()

assert opsim_db.is_file(), opsim_db

with sqlite3.connect(
    opsim_db.as_uri() + "?mode=ro",
    uri=True,
) as conn:
    origin_mjd = conn.execute(
        "SELECT MIN(observationStartMJD) FROM observations"
    ).fetchone()[0]

origin_jd = float(origin_mjd) + 2400000.5

config["input"]["t0_zero_jd"] = origin_jd


# Column mapping for the new 104-column Sedighe format.
names = [f"unused_{i+1}" for i in range(104)]

mapping = {
    1: "catalog_event_id",
    5: "b_deg",
    6: "l_deg",
    7: "ra_catalog_deg",
    8: "dec_catalog_deg",
    10: "lens_mass_msun",
    11: "lens_distance_kpc",
    15: "source_distance_kpc",
    17: "logTe",
    21: "tE_catalog_days",
    23: "t0_catalog_days",
    24: "mu_rel_catalog_masday",
    26: "u0",
    28: "thetaE_mas",
    29: "piE",
    30: "rho",
    31: "fwhm_catalog_days",
    68: "n_data_catalog",
    69: "delta_chi2_catalog",
    73: "murel_1_mas_per_day",
    74: "murel_2_mas_per_day",
    75: "xi_catalog",
}

for j, band in enumerate("ugrizy"):
    mapping[38 + j] = band if band != "y" else "Y"
    mapping[50 + j] = f"blend_{band}"
    mapping[76 + j] = f"DetectionFlag_{band}"

for index, name in mapping.items():
    names[index - 1] = name

assert len(raw_row.split()) == len(names) == 104
assert len(set(names)) == 104

columns_file = out / "columns_104"
columns_file.write_text("\n".join(names) + "\n")

config["input"]["columns_file"] = str(columns_file)

config_path = out / "diagnostic_config.json"
config_path.write_text(json.dumps(config, indent=2))

os.environ["LRT_CONFIG"] = str(config_path)
sys.path.insert(0, str(root / "lrt_engine"))

import materialize as mat

# Existing production loader.
mat.configure_rubin()

prepared, invalid = mat.load_one_catalog_row(0)

if len(prepared) != 1:
    raise RuntimeError(invalid.to_string())

base = prepared.iloc[0].copy()
base["t0_jd"] = origin_jd + float(base["t0_catalog_days"])

row = mat.event_row_from_catalog(base)

assert abs(row["t0"] - base["t0_jd"]) < 1e-8

print("Event:", event_id)
print("Origin MJD:", origin_mjd)
print("Origin JD:", origin_jd)
print("Event t0 JD:", row["t0"])
print("Active bands:", row["active_bands"])


import copy
import numpy as np


from scipy.optimize import brentq
from astropy.coordinates import SkyCoord
import astropy.units as u


def sedighe_to_pylima(row, base, origin_jd):

    from scipy.optimize import brentq
    from pyLIMA.parallax import parallax as pl
    from astropy.coordinates import SkyCoord
    import astropy.units as units

    t0 = float(row["t0"])
    tE = float(row["tE"])
    u0 = float(row["u0"])
    xi = float(base["xi_rad"])

    piE = np.hypot(row["piEN"], row["piEE"])

    l = np.deg2rad(float(base["l_deg"]))
    b = np.deg2rad(float(base["b_deg"]))

    # Galactic tangent basis.
    e_l = np.array([
        -np.sin(l), np.cos(l), 0
    ])

    e_b = np.array([
        -np.sin(b)*np.cos(l),
        -np.sin(b)*np.sin(l),
        np.cos(b),
    ])

    from astropy.coordinates import CartesianRepresentation

    def gal_to_icrs(x):

        rep = CartesianRepresentation(
            x[0]*units.au,
            x[1]*units.au,
            x[2]*units.au,
        )

        return SkyCoord(
            rep, frame="galactic"
        ).icrs.cartesian.xyz.to_value(units.au)

    e_l = gal_to_icrs(e_l)
    e_b = gal_to_icrs(e_b)

    sky = SkyCoord(
        l=l*units.rad,
        b=b*units.rad,
        frame="galactic",
    ).icrs

    ra = sky.ra.rad
    dec = sky.dec.rad

    north = np.array([
        -np.sin(dec)*np.cos(ra),
        -np.sin(dec)*np.sin(ra),
        np.cos(dec),
    ])

    east = np.array([
        -np.sin(ra), np.cos(ra), 0
    ])

    basis = np.column_stack([north, east])

    # Source-minus-lens -> lens-minus-source.
    R = basis.T @ np.column_stack([e_l,e_b])

    direction = np.array([
        np.cos(xi), np.sin(xi)
    ])

    perp = np.array([
        -np.sin(xi), np.cos(xi)
    ])

    r_hel = -R @ (u0*perp)
    v_hel = -R @ direction/tE

    # Real Earth ephemerides, using the same function
    # as the pyLIMA annual-parallax implementation.
    p_start, _ = pl.Earth_ephemerides(origin_jd)

    def state(jd):

        p, v = pl.Earth_ephemerides(jd)

        r = (
            r_hel
            + (jd-t0)*v_hel
            - piE*((p-p_start) @ basis)
        )

        velocity = v_hel - piE*(v @ basis)

        return r, velocity

    def closest_approach(jd):
        r,v = state(jd)
        return np.dot(r,v)

    # Search for all stationary points near the event.
    grid = np.linspace(t0-5*tE, t0+5*tE, 401)
    values = np.array([
        closest_approach(x) for x in grid
    ])

    roots = []

    for a,b,fa,fb in zip(
        grid[:-1], grid[1:],
        values[:-1], values[1:]
    ):

        if fa <= 0 and fb >= 0:
            roots.append(
                brentq(closest_approach, a, b)
            )

    if not roots:
        raise RuntimeError("No closest approach found")

    tref = min(
        roots,
        key=lambda x: np.linalg.norm(state(x)[0])
    )

    r,v = state(tref)

    speed = np.linalg.norm(v)
    e = v/speed
    e_perp = np.array([-e[1],e[0]])

    transformed = copy.deepcopy(row)

    transformed.update({
        "t0": float(tref),
        "u0": float(np.dot(r,e_perp)),
        "tE": float(1/speed),
        "piEN": float(piE*e[0]),
        "piEE": float(piE*e[1]),
    })

    # Verify invariance of the parallax amplitude.
    np.testing.assert_allclose(
        np.hypot(
            transformed["piEN"],
            transformed["piEE"]
        ),
        piE,
        rtol=1e-12,
    )

    # Independent trajectory consistency test.
    times = np.linspace(
        tref-2*tE, tref+2*tE, 1001
    )

    p, _ = pl.Earth_ephemerides(times)

    direct = (
        r_hel
        + (times-t0)[:,None]*v_hel
        - piE*((p-p_start) @ basis)
    )

    delta = (
        pl.annual_parallax(times,p,tref)
        @ basis
    )

    dtau, dbeta = pl.compute_parallax_curvature(
        piE*e, delta.T
    )

    reconstructed = (
        ((times-tref)*speed+dtau)[:,None]*e
        + (transformed["u0"]+dbeta)[:,None]*e_perp
    )

    error = np.max(
        np.linalg.norm(
            direct-reconstructed, axis=1
        )
    )

    print("Trajectory consistency error:", error)

    assert error < 1e-6

    print("REAL EPHEMERIDES TRANSFORMATION")

    for key in ["t0","u0","tE","piEN","piEE"]:
        print(
            f"{key}: {row[key]:.9f}"
            f" -> {transformed[key]:.9f}"
        )

    print("New t0 [days]:", tref-origin_jd)

    return transformed


row_transformed = sedighe_to_pylima(
    row, base, origin_jd
)

fig, ax = plt.subplots(figsize=(12, 5))

for parallax, color, style, label in [
    (False, "black", "-", "Without parallax"),
    (True, "blue", "--", "With parallax"),
    (True, "red", "-", "Real ephemerides"),
]:

    model, params, valid = mat.sim_event(
        0,
        copy.deepcopy(row_transformed if label == "Real ephemerides" else row),
        None,
        "FSPL",
        time_window=mat.SIMULATION.get("time_window"),
        use_roman=False,
        use_rubin=True,
        truth_parallax=parallax,
        rubin_pointing_mode=mat.SIMULATION["rubin_pointing_mode"],
        rubin_cache_cell_deg=mat.SIMULATION["rubin_cache_cell_deg"],
        apply_detection_criteria=False,
        apply_photometric_filter=False,
        add_photometric_noise=False,
    )

    assert model is not None


    from pyLIMA.toolbox import fake_telescopes

    t = np.arange(2700, 2920.025, 0.05)

    idx = next(
        j for j, tel in enumerate(model.event.telescopes)
        if tel.location == "Earth"
        and tel.lightcurve is not None
    )

    tel_dense = fake_telescopes.replicate_a_telescope(
        model,
        idx,
        lightcurve_time=t + origin_jd,
        astrometry_time=None,
    )

    A = np.asarray(
        model.model_magnification(tel_dense, params),
        dtype=float,
    ).reshape(-1)

    assert len(t) > 0

    order = np.argsort(t)
    t, A = t[order], A[order]

    ax.plot(
        t, A,
        color=color,
        linestyle=style,
        marker=None,
        markersize=3,
        label=label,
    )

    np.savetxt(
        out / f"LC2500_{label.replace(' ', '_')}.csv",
        np.column_stack([t, A]),
        delimiter=",",
        header="time_days,magnification",
    )

    print(label)
    print("Parameters:", params)
    print("Maximum magnification:", A.max())
    print("Time of maximum:", t[A.argmax()])

ax.set_xlabel("Time [days]")
ax.set_ylabel("Magnification")
ax.set_title("LC2500 — pyLIMA")
ax.set_xlim(2700, 2920)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(out / "LC2500_real_full.png", dpi=200)

ax.set_xlim(2770, 2860)
fig.savefig(out / "LC2500_real_peak.png", dpi=200)

plt.close(fig)
print("Figures saved in:", out)
