"""Optional Sedighe orbital geometry for pyLIMA."""

from contextlib import contextmanager

import numpy as np

from astropy.coordinates import (
    SkyCoord,
    CartesianRepresentation,
)

import astropy.units as units

from scipy.optimize import brentq
from pyLIMA.telescopes import Telescope
from pyLIMA.parallax.parallax import Earth_ephemerides as pylima_earth_ephemerides


PERIOD = 365.2425
OMEGA = 2*np.pi/PERIOD
INCL = np.pi/3


def gal_to_icrs(x):

    x = np.atleast_2d(x)

    rep = CartesianRepresentation(
        x[:, 0]*units.au,
        x[:, 1]*units.au,
        x[:, 2]*units.au,
    )

    return SkyCoord(
        rep, frame="galactic"
    ).icrs.cartesian.xyz.to_value(units.au).T


P, Q = gal_to_icrs([
    [np.cos(INCL), 0, np.sin(INCL)],
    [0, 1, 0],
])


def earth_ephemerides(jd, origin_jd):
    """Sedighe Earth position [AU] and velocity [AU/day]."""

    phase = OMEGA*(np.asarray(jd)-origin_jd)

    position = (
        np.cos(phase)[..., None]*P
        + np.sin(phase)[..., None]*Q
    )

    velocity = OMEGA*(
        -np.sin(phase)[..., None]*P
        + np.cos(phase)[..., None]*Q
    )

    return position, velocity


def ephemerides_for(orbit, origin_jd):
    """Earth position [AU] and velocity [AU/day] in ICRS as a function of JD.

    orbit = "sedighe": circular orbit reconstructed from RubinMicroLF.cpp;
    orbit = "astropy": the Earth ephemerides that pyLIMA itself uses (barycentric,
    astropy 'builtin'), so that the conversion is consistent with pyLIMA's native
    annual parallax.
    """
    if orbit == "sedighe":
        return lambda jd: earth_ephemerides(jd, origin_jd)
    if orbit == "astropy":
        def eph(jd):
            pos, vel = pylima_earth_ephemerides(np.atleast_1d(np.asarray(jd, dtype=float)))
            if np.ndim(jd) == 0:
                return pos[0], vel[0]
            return pos, vel
        return eph
    raise ValueError(orbit)


def annual_displacement(jd, tref, origin_jd, orbit="sedighe"):

    jd = np.asarray(jd, dtype=float)
    eph = ephemerides_for(orbit, origin_jd)

    position, _ = eph(jd)

    pref, vref = eph(tref)

    return -(
        position-pref
        -(jd-tref)[..., None]*vref
    )


@contextmanager
def earth_orbit(mode="astropy", origin_jd=None):

    if mode == "astropy":
        yield
        return

    if mode != "sedighe":
        raise ValueError(mode)

    if origin_jd is None:
        raise ValueError("Sedighe mode requires origin_jd")

    original = Telescope.compute_parallax

    def compute_parallax(
        self,
        parallax_model,
        North_vector,
        East_vector,
    ):

        kind = parallax_model[0]

        if kind == "None":
            return original(
                self,
                parallax_model,
                North_vector,
                East_vector,
            )

        if self.location != "Earth":
            raise NotImplementedError(
                "Sedighe mode is Rubin/Earth only"
            )

        if kind not in ("Annual", "Full"):
            raise ValueError(
                f"Unsupported parallax mode: {kind}"
            )

        if self.astrometry is not None and len(self.astrometry):
            raise NotImplementedError(
                "Sedighe mode currently supports photometry only"
            )

        # Compute pyLIMA's regular telescope attributes.
        result = original(
            self,
            parallax_model,
            North_vector,
            East_vector,
        )

        tref = float(parallax_model[1])

        basis = np.column_stack([
            North_vector,
            East_vector,
        ])

        if self.lightcurve is not None:

            jd = np.asarray(
                self.lightcurve["time"],
                dtype=float,
            )

            delta = annual_displacement(
                jd, tref, origin_jd
            )

            projected = (delta @ basis).T

            assert projected.shape == (2, len(jd))

            # Replace annual + terrestrial displacement
            # by Sedighe's annual displacement.
            self.deltas_positions["photometry"] = projected

        return result

    Telescope.compute_parallax = compute_parallax

    try:
        yield

    finally:
        Telescope.compute_parallax = original


SURVEY_SPAN_DAYS = (-20.0, 10.0*365.2425 + 20.0)
SURVEY_GRID_STEP = 0.25
_SURVEY_EPHEMERIDES = {}


def _survey_grid(origin_jd):
    return origin_jd + np.arange(SURVEY_SPAN_DAYS[0], SURVEY_SPAN_DAYS[1] + SURVEY_GRID_STEP,
                                 SURVEY_GRID_STEP)


def _survey_ephemerides(orbit, origin_jd):
    """Earth position and velocity on the survey grid (cached per orbit and origin)."""
    key = (orbit, float(origin_jd))
    if key not in _SURVEY_EPHEMERIDES:
        p, v = ephemerides_for(orbit, origin_jd)(_survey_grid(origin_jd))
        _SURVEY_EPHEMERIDES[key] = (np.asarray(p), np.asarray(v))
    return _SURVEY_EPHEMERIDES[key]


def transform_catalog_parameters(row, base, origin_jd, orbit="sedighe", verbose=True):
    """Sedighe catalogue -> geocentric pyLIMA parameters.

    Her trajectory (RubinMicroLF.cpp, lightcurve()) is a heliocentric straight line
    plus piE * [D(t) - D(origin)], D = Earth position, anchored at the start of the
    survey. orbit selects D: "sedighe" (her circular orbit) or "astropy" (real Earth,
    the ephemerides used by pyLIMA).
    """
    eph = ephemerides_for(orbit, origin_jd)

    t0 = float(row["t0"])
    tE = float(row["tE"])
    u0 = float(row["u0"])

    piE = np.hypot(row["piEN"], row["piEE"])

    xi = float(base["xi_rad"])

    l, b = np.deg2rad([
        base["l_deg"],
        base["b_deg"],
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
        0,
    ])

    basis = np.column_stack([north, east])

    e_l = np.array([
        -np.sin(l), np.cos(l), 0
    ])

    e_b = np.array([
        -np.sin(b)*np.cos(l),
        -np.sin(b)*np.sin(l),
        np.cos(b),
    ])

    R = basis.T @ gal_to_icrs([e_l, e_b]).T

    direction = np.array([
        np.cos(xi), np.sin(xi)
    ])

    perp = np.array([
        -np.sin(xi), np.cos(xi)
    ])

    r0 = -R @ (u0*perp)
    v0 = -R @ direction/tE

    pstart, _ = eph(origin_jd)

    def state(jd):

        jd = np.asarray(jd)

        p, v = eph(jd)

        r = (
            r0
            + (jd-t0)[..., None]*v0
            - piE*((p-pstart) @ basis)
        )

        velocity = v0-piE*(v @ basis)

        return r, velocity

    def stationary(jd):
        r, v = state(jd)
        return np.dot(r, v)

    # Closest approach over the whole survey (not only t0 +- 5 tE: with a strong
    # parallax the trajectory can come closer far from the catalogue t0). Coarse
    # 0.25 d grid, then the stationary point of |r| next to the coarse minimum.
    coarse = _survey_grid(origin_jd)
    p_c, v_c = _survey_ephemerides(orbit, origin_jd)
    r_c = r0 + (coarse-t0)[:, None]*v0 - piE*((p_c-pstart) @ basis)
    k = int(np.argmin(np.linalg.norm(r_c, axis=1)))

    lo, hi = coarse[max(k-2, 0)], coarse[min(k+2, len(coarse)-1)]
    grid = np.linspace(lo, hi, max(41, int(np.ceil((hi-lo)/(tE/40)))+1))

    r, v = state(grid)

    values = np.sum(r*v, axis=1)

    roots = []

    for j in range(len(grid)-1):

        if values[j] <= 0 <= values[j+1]:

            roots.append(
                brentq(
                    stationary,
                    grid[j],
                    grid[j+1],
                    xtol=1e-8,
                )
            )

    if roots:
        # Closest approach of the survey: t0 = t0_parallax = tref.
        tref = min(
            roots,
            key=lambda x: np.linalg.norm(state(x)[0])
        )
    else:
        # No stationary point (the closest approach is at an edge of the
        # survey): tref = that edge; the geocentric t0 below then differs
        # from t0_parallax.
        tref = float(grid[int(np.argmin(np.linalg.norm(r, axis=1)))])

    r, v = state(tref)

    speed = np.linalg.norm(v)

    e = v/speed
    e_perp = np.array([-e[1], e[0]])

    # u(t) = (t - t0g)*speed*e + u0g*e_perp + piE*delta(t; tref), delta(tref) = 0
    t0g = tref if roots else tref - float(r @ e)/speed

    result = row.copy()

    result.update({
        "t0": float(t0g),
        "t0_parallax": float(tref),
        "u0": float(r @ e_perp),
        "tE": float(1/speed),
        "piEN": float(piE*e[0]),
        "piEE": float(piE*e[1]),
    })

    # Independent trajectory consistency test.
    jd = np.linspace(t0-3*tE, t0+3*tE, 2001)

    direct, _ = state(jd)

    delta = annual_displacement(
        jd, tref, origin_jd, orbit=orbit
    ) @ basis

    reconstructed = (
        ((jd-t0g)*speed)[:, None]*e
        + result["u0"]*e_perp
        + piE*delta
    )

    error = np.max(
        np.linalg.norm(
            reconstructed-direct, axis=1
        )
    )

    assert error < 1e-6, error

    np.testing.assert_allclose(
        np.hypot(result["piEN"], result["piEE"]),
        piE,
        rtol=1e-12,
    )

    if verbose:
        print("Trajectory consistency error:", error)

    return result
