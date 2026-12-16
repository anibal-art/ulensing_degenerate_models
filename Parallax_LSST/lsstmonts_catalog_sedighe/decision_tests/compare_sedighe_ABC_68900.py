import os
import sys
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path.cwd()
event_id = 68900

out = root / "decision_tests/results/sedighe_examples"
out.mkdir(parents=True, exist_ok=True)

# Exact original catalogue row: Counter = 68900.
raw_row = """
68900 1 65 84 1.00000 276.25000 146.15000 -51.92000 0 0.27453 1.6406 242.8620 0 0.22060 5.90625 247.6330 3.5080 5 0.2460 5.0 95.068397 1.627740 1354.46512 0.01044 29.64604 0.676134 0.2714386 0.9921464 0.4436963 0.0001952 133.375281 16.7756 20.3863 22.1997 6.7281 5.1499 10.1772 36.5862 38.7303 39.3425 23.0481 20.7593 25.5531 36.5862 38.7303 39.3425 23.0481 20.7593 25.5531 1.00000 1.00000 1.00000 1.00000 1.00000 1.00000 5.95400 4.48743 3.28625 2.46342 1.75289 1.51936 1.000 1.000 1.000 1.000 1.000 1.000 256 12.901 3746357.8229481 6146641.7066124 96.2500000 -0.0094538 -0.0044202 205.058488 0 0 0 1 1 0 0.5277 1.7930 0.3332 98.0489 98.0494 70.8135 105.9828 4.4729 529774669.8453 2 0.07318 732.25550 0.00000 0.00000 0.00000 6.869 0.000 0.0 -0.01872 -0.00160 -0.00927 0.00282 0.082163
""".strip()

catalog = out / "LC68900_input.dat"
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

config_path = out / "diagnostic_config_68900.json"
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



from scipy.optimize import brentq
from astropy.coordinates import (
    SkyCoord,
    CartesianRepresentation,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
from astropy.time import Time
import astropy.units as units

from pyLIMA.parallax import parallax as pl
from pyLIMA.toolbox import fake_telescopes

t0 = float(row["t0"])
tE = float(row["tE"])
u0 = float(row["u0"])
rho = float(row["rho"])
piE = np.hypot(row["piEN"], row["piEE"])

xi = float(base["xi_rad"])
l = float(base["l_deg"])
b = float(base["b_deg"])

sky = SkyCoord(
    l=l*units.deg,
    b=b*units.deg,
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
    0,
])

basis = np.column_stack([north,east])

def gal_to_icrs(x):

    x = np.atleast_2d(x)

    rep = CartesianRepresentation(
        x[:,0]*units.au,
        x[:,1]*units.au,
        x[:,2]*units.au,
    )

    return SkyCoord(
        rep, frame="galactic"
    ).icrs.cartesian.xyz.to_value(units.au).T

lr, br = np.deg2rad([l,b])

e_l = np.array([
    -np.sin(lr),
    np.cos(lr),
    0,
])

e_b = np.array([
    -np.sin(br)*np.cos(lr),
    -np.sin(br)*np.sin(lr),
    np.cos(br),
])

R = basis.T @ gal_to_icrs([e_l,e_b]).T

direction = np.array([np.cos(xi),np.sin(xi)])
perp = np.array([-np.sin(xi),np.cos(xi)])

# Linear catalogue trajectory in lens-minus-source
# North-East coordinates.

r_lin = -R @ (u0*perp)
v_lin = -R @ direction/tE

# =====================================================
# Orbital positions and velocities
# =====================================================

omega = 2*np.pi/365.2425
incl = np.deg2rad(60)

p_s,q_s = gal_to_icrs([
    [np.cos(incl),0,np.sin(incl)],
    [0,1,0],
]) @ basis

def orbit_s(jd):

    jd = np.asarray(jd)
    phase = omega*(jd-origin_jd)

    p = (
        np.cos(phase)[...,None]*p_s
        + np.sin(phase)[...,None]*q_s
    )

    v = omega*(
        -np.sin(phase)[...,None]*p_s
        + np.cos(phase)[...,None]*q_s
    )

    return p,v

def orbit_real(jd):

    jd = np.asarray(jd)

    with solar_system_ephemeris.set("builtin"):

        time = Time(jd,format="jd",scale="utc")

        earth,vearth = get_body_barycentric_posvel(
            "earth",time
        )

        sun,vsun = get_body_barycentric_posvel(
            "sun",time
        )

    p = (earth.xyz-sun.xyz).to_value(units.au).T

    v = (
        vearth.xyz-vsun.xyz
    ).to_value(units.au/units.day).T

    return p @ basis,v @ basis

P_s0,_ = orbit_s(origin_jd)
P_r0,_ = orbit_real(origin_jd)

print("Sedighe initial position:",P_s0)
print("Real initial position:",P_r0)

print(
    "Constant B-C separation:",
    piE*np.linalg.norm(P_r0-P_s0)
)

# =====================================================
# Three physical configurations
# =====================================================

cases = [
    (
        "A",
        "Sedighe orbit",
        orbit_s,
        P_s0,
        "purple",
        "-"
    ),
    (
        "B",
        "Real orbit: initial apparent position fixed",
        orbit_real,
        P_r0,
        "orange",
        "--"
    ),
    (
        "C",
        "Real orbit: heliocentric trajectory fixed",
        orbit_real,
        P_s0,
        "red",
        "-"
    ),
]

def physical_state(jd,orbit,anchor):

    jd = np.asarray(jd)
    p,v = orbit(jd)

    r = (
        r_lin
        + (jd-t0)[...,None]*v_lin
        - piE*(p-anchor)
    )

    velocity = v_lin-piE*v

    return r,velocity

def transform(orbit,anchor):

    def stationary(jd):
        r,v = physical_state(jd,orbit,anchor)
        return np.dot(r,v)

    grid = np.linspace(t0-5*tE,t0+5*tE,1001)

    r,v = physical_state(grid,orbit,anchor)

    values = np.sum(r*v,axis=1)

    roots = []

    for j in range(len(grid)-1):

        if values[j] <= 0 <= values[j+1]:

            root = brentq(
                stationary,
                grid[j],
                grid[j+1],
                xtol=1e-8
            )

            roots.append(root)

    if not roots:
        raise RuntimeError("No minimum found")

    tref = min(
        roots,
        key=lambda x: np.linalg.norm(
            physical_state(x,orbit,anchor)[0]
        )
    )

    r,v = physical_state(tref,orbit,anchor)

    speed = np.linalg.norm(v)
    e = v/speed
    e_perp = np.array([-e[1],e[0]])

    result = copy.deepcopy(row)

    result.update({
        "t0":float(tref),
        "u0":float(r @ e_perp),
        "tE":float(1/speed),
        "piEN":float(piE*e[0]),
        "piEE":float(piE*e[1]),
    })

    return result,e,e_perp

# =====================================================
# Evaluate using production pipeline and pyLIMA
# =====================================================

t = np.arange(
    t0-origin_jd-5*tE,
    t0-origin_jd+5*tE+0.025,
    0.05,
)

jd = t+origin_jd

fig,(ax,ax_res) = plt.subplots(
    2,1,
    figsize=(13,8),
    sharex=True,
    gridspec_kw={"height_ratios":[3,1]},
)

results = {}

for key,label,orbit,anchor,color,ls in cases:

    pars,e,e_perp = transform(orbit,anchor)

    model,params,valid = mat.sim_event(
        0,
        copy.deepcopy(pars),
        None,
        "FSPL",
        time_window=mat.SIMULATION.get("time_window"),
        use_roman=False,
        use_rubin=True,
        truth_parallax=True,
        rubin_pointing_mode=mat.SIMULATION[
            "rubin_pointing_mode"
        ],
        rubin_cache_cell_deg=mat.SIMULATION[
            "rubin_cache_cell_deg"
        ],
        apply_detection_criteria=False,
        apply_photometric_filter=False,
        add_photometric_noise=False,
    )

    assert model is not None and valid

    tref = float(model.parallax_model[1])

    np.testing.assert_allclose(
        tref,pars["t0"],rtol=0,atol=1e-7
    )

    idx = next(
        j for j,tel in enumerate(model.event.telescopes)
        if tel.location == "Earth"
        and tel.lightcurve is not None
    )

    tel_dense = fake_telescopes.replicate_a_telescope(
        model,
        idx,
        lightcurve_time=jd,
        astrometry_time=None,
    )

    p,_ = orbit(jd)
    pref,vref = orbit(tref)

    delta = -(
        p-pref-(jd-tref)[:,None]*vref
    )

    # Independent vector trajectory check.

    dtau,dbeta = pl.compute_parallax_curvature(
        np.array([pars["piEN"],pars["piEE"]]),
        delta.T
    )

    reconstructed = (
        (
            (jd-tref)/pars["tE"]+dtau
        )[:,None]*e
        + (
            pars["u0"]+dbeta
        )[:,None]*e_perp
    )

    direct,_ = physical_state(jd,orbit,anchor)

    error = np.max(
        np.linalg.norm(
            reconstructed-direct,axis=1
        )
    )

    assert error < 1e-6,error

    # Inject only the annual orbital displacement.

    original = np.array(
        tel_dense.deltas_positions["photometry"],
        copy=True
    )

    assert original.shape == delta.T.shape

    try:

        tel_dense.deltas_positions["photometry"] = delta.T

        A = np.asarray(
            model.model_magnification(
                tel_dense,params
            ),
            dtype=float
        ).reshape(-1)

    finally:

        tel_dense.deltas_positions["photometry"] = original

    results[key] = A

    print("\nCASE",key,label)
    print("Trajectory error:",error)

    for name in ["t0","u0","tE","piEN","piEE"]:
        print(name,pars[name])

    print("Amax:",A.max())
    print("Peak time:",t[A.argmax()])

    ax.plot(
        t,A,
        color=color,
        ls=ls,
        lw=2,
        label=key+": "+label
    )

    np.savetxt(
        out/f"LC{event_id}_case_{key}.csv",
        np.column_stack([t,A,direct]),
        delimiter=",",
        header="time_days,magnification,u_N,u_E",
    )

# =====================================================
# Quantitative comparison
# =====================================================

window = np.abs(jd-t0)<=2*tE

for key,color in [("B","orange"),("C","red")]:

    diff = results[key]-results["A"]

    ax_res.plot(
        t,diff,
        color=color,
        label=key+" - A",
    )

    print(
        key,"vs A RMS:",
        np.sqrt(np.mean(diff[window]**2))
    )

    print(
        key,"vs A MAXABS:",
        np.max(np.abs(diff[window]))
    )

# Verify that B-C differs only by a constant vector.

rB,_ = physical_state(jd,orbit_real,P_r0)
rC,_ = physical_state(jd,orbit_real,P_s0)

expected = piE*(P_r0-P_s0)

np.testing.assert_allclose(
    rB-rC,
    np.broadcast_to(expected,rB.shape),
    atol=1e-10,
    rtol=0,
)

print("PASS: B-C constant displacement")

ax.set_ylabel("Magnification")
ax.set_title(f"LC{event_id}: orbital and position conventions")
ax.legend(fontsize=9)

ax_res.set_ylabel("Delta A")
ax_res.set_xlabel("Time [days]")
ax_res.axhline(0,color="gray",ls=":")
ax_res.legend()

for axis in [ax,ax_res]:
    axis.grid(alpha=0.2)
    axis.set_xlim(
        t0-origin_jd-3*tE,
        t0-origin_jd+3*tE
    )

fig.tight_layout()

fig.savefig(
    out/f"LC{event_id}_ABC_comparison.png",
    dpi=200,
)

plt.close(fig)

print("Results saved in:",out)
