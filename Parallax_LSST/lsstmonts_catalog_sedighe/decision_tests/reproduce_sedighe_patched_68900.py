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



import copy
import numpy as np

from sedighe_orbit import (
    earth_orbit,
    transform_catalog_parameters,
    annual_displacement,
)

from pyLIMA.toolbox import fake_telescopes
from pyLIMA.telescopes import Telescope

row_transformed = transform_catalog_parameters(
    row, base, origin_jd
)

print("\nTRANSFORMED PARAMETERS")

for key in ["t0", "u0", "tE", "piEN", "piEE"]:

    print(
        key,
        row[key],
        "->",
        row_transformed[key]
    )

t0_rel = row["t0"]-origin_jd

t = np.arange(
    t0_rel-5*row["tE"],
    t0_rel+5*row["tE"]+0.025,
    0.05,
)

jd = t+origin_jd

fig, ax = plt.subplots(figsize=(12, 6))

original_method = Telescope.compute_parallax

# The patch remains active during model construction
# and dense evaluation.

with earth_orbit("sedighe", origin_jd):

    for parallax, pars, color, ls, label in [
        (False, row, "black", "-", "Without parallax"),
        (
            True, row_transformed,
            "royalblue", "--",
            "Sedighe orbit + pyLIMA"
        ),
    ]:

        model, params, valid = mat.sim_event(
            0,
            copy.deepcopy(pars),
            None,
            "FSPL",
            time_window=mat.SIMULATION.get("time_window"),
            use_roman=False,
            use_rubin=True,
            truth_parallax=parallax,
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

        idx = next(
            j for j, tel in enumerate(model.event.telescopes)
            if tel.location == "Earth"
            and tel.lightcurve is not None
        )

        tel_dense = fake_telescopes.replicate_a_telescope(
            model,
            idx,
            lightcurve_time=jd,
            astrometry_time=None,
        )

        if parallax:

            tref = float(model.parallax_model[1])

            np.testing.assert_allclose(
                tref, pars["t0"], atol=1e-7, rtol=0
            )

            basis = np.column_stack([
                model.event.North,
                model.event.East,
            ])

            # Confirm that pyLIMA received the patched
            # displacement, without manually injecting it.

            for telescope in [
                *model.event.telescopes,
                tel_dense,
            ]:

                lc = telescope.lightcurve

                if lc is None or len(lc) == 0:
                    continue

                times = np.asarray(lc["time"])

                expected = (
                    annual_displacement(
                        times, tref, origin_jd
                    ) @ basis
                ).T

                np.testing.assert_allclose(
                    telescope.deltas_positions["photometry"],
                    expected,
                    atol=1e-10,
                    rtol=0,
                )

            print("PASS: patched orbital displacements")

        A = np.asarray(
            model.model_magnification(
                tel_dense, params
            ),
            dtype=float,
        ).reshape(-1)

        assert len(A) == len(t)

        print("\n", label)
        print("Amax:", A.max())
        print("Peak time:", t[A.argmax()])

        ax.plot(
            t, A,
            color=color,
            ls=ls,
            lw=2,
            label=label,
        )

        np.savetxt(
            out / f"LC{event_id}_patched_{int(parallax)}.csv",
            np.column_stack([t, A]),
            delimiter=",",
            header="time_days,magnification",
        )

# Verify that pyLIMA was restored.
assert Telescope.compute_parallax is original_method

print("PASS: original pyLIMA method restored")

ax.set_xlabel("Time [days]")
ax.set_ylabel("Magnification")
ax.set_title(f"LC{event_id} — Sedighe orbital provider")
ax.set_xlim(
    t0_rel-3*row["tE"],
    t0_rel+3*row["tE"],
)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    out / f"LC{event_id}_patched.png",
    dpi=200,
)

plt.close(fig)

print("Results saved in:", out)
