import numpy as np
from pathlib import Path
from astropy.coordinates import SkyCoord
import astropy.units as units

from pyLIMA.parallax import parallax as pl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("decision_tests/results/sedighe_examples")
out.mkdir(parents=True, exist_ok=True)

# LC68900: original catalogue parameters.
l = 276.25
b = 1.0
t0 = 1354.46512
tE = 95.068397
u0 = 0.676134
piE = 0.4436963
xi = np.deg2rad(205.058488)

origin_jd = 2461208.7013803166
tref = t0
tref_jd = origin_jd + tref

dt = 0.1
t = tref + np.arange(-7300, 7301) * dt
jd = origin_jd + t

# ==========================================================
# 1. Sedighe: orbital projection from RubinMicroLF.cpp
# ==========================================================

omega = 2*np.pi / 365.2425
incl = np.pi / 3
FI = np.deg2rad(b)

tet = np.deg2rad((360-l) % 360)

if tet > np.pi:
    tet -= 2*np.pi

deltao = np.pi - abs(tet)

if tet < 0:
    deltao *= -1

def sedighe_projection(x, y):

    n1 = (
        np.cos(incl)*x*np.sin(deltao)
        - y*np.cos(deltao)
    )

    vx = (
        -np.cos(incl)*x*np.cos(deltao)
        - y*np.sin(deltao)
    )

    n2 = (
        -np.sin(FI)*vx
        + np.cos(FI)*np.sin(incl)*x
    )

    return np.stack([n1, n2], axis=-1)

def sedighe_position(t):
    return sedighe_projection(
        np.cos(omega*t),
        np.sin(omega*t),
    )

def sedighe_velocity(t):
    return sedighe_projection(
        -omega*np.sin(omega*t),
        omega*np.cos(omega*t),
    )

P_s = sedighe_position(t)
P_s_ref = sedighe_position(tref)
V_s_ref = sedighe_velocity(tref)

# ==========================================================
# 2. Galactic tangent basis -> ICRS North-East
# ==========================================================

sky = SkyCoord(
    l=l*units.deg,
    b=b*units.deg,
    frame="galactic",
)

eps = 1e-5

sky_l = SkyCoord(
    l=(l+eps/np.cos(FI))*units.deg,
    b=b*units.deg,
    frame="galactic",
)

sky_b = SkyCoord(
    l=l*units.deg,
    b=(b+eps)*units.deg,
    frame="galactic",
)

pa_l = sky.icrs.position_angle(sky_l.icrs).rad
pa_b = sky.icrs.position_angle(sky_b.icrs).rad

R = np.array([
    [np.cos(pa_l), np.cos(pa_b)],
    [np.sin(pa_l), np.sin(pa_b)],
])

np.testing.assert_allclose(
    R.T @ R, np.eye(2), atol=1e-6
)

print("Rotation matrix:")
print(R)
print("Determinant:", np.linalg.det(R))

# Sedighe uses source-minus-lens.
# pyLIMA annual_parallax uses negative Earth displacement.
D_s_native = (
    P_s - P_s_ref
    - (t-tref)[:, None]*V_s_ref
)

D_s = -D_s_native @ R.T

# ==========================================================
# 3. pyLIMA: actual annual parallax implementation
# ==========================================================

ra = sky.icrs.ra.rad
dec = sky.icrs.dec.rad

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

basis = np.column_stack([north, east])

earth_pos, earth_vel = pl.Earth_ephemerides(jd)

D_p = pl.annual_parallax(
    jd,
    earth_pos,
    tref_jd,
) @ basis

assert D_s.shape == D_p.shape

# ==========================================================
# 4. SAME-ORBIT control
# ==========================================================

# Sedighe's source-minus-lens trajectory.
direction = np.array([np.cos(xi), np.sin(xi)])
perp = np.array([-np.sin(xi), np.cos(xi)])

r_s = (
    u0*perp
    + (t-t0)[:, None]*direction/tE
    + piE*(P_s-sedighe_position(0))
)

# Express the identical trajectory in the lens-minus-source
# convention and the North-East basis.

r_direct = -r_s @ R.T

r_ref = -R @ (
    u0*perp
    + (tref-t0)*direction/tE
    + piE*(P_s_ref-sedighe_position(0))
)

v_ref = -R @ (
    direction/tE + piE*V_s_ref
)

speed = np.linalg.norm(v_ref)
e = v_ref/speed
e_perp = np.array([-e[1], e[0]])

tE_geo = 1/speed
t0_geo = tref - np.dot(r_ref, e)/speed
u0_geo = np.dot(r_ref, e_perp)

pi_vector = piE*e

# Actual pyLIMA function, using Sedighe's orbital displacement
# instead of the real Earth ephemerides.

d_tau, d_beta = pl.compute_parallax_curvature(
    pi_vector,
    D_s.T,
)

tau = (t-t0_geo)/tE_geo + d_tau
beta = u0_geo + d_beta

r_control = (
    tau[:, None]*e
    + beta[:, None]*e_perp
)

error = np.linalg.norm(
    r_control-r_direct, axis=1
)

print("\nSAME-ORBIT CONTROL")
print("Maximum trajectory error:", error.max())

assert error.max() < 1e-9

print("PASS: identical physical trajectory")

# ==========================================================
# 5. Replace ONLY Sedighe's orbit with pyLIMA's orbit
# ==========================================================

d_tau_p, d_beta_p = pl.compute_parallax_curvature(
    pi_vector,
    D_p.T,
)

tau_p = (t-t0_geo)/tE_geo + d_tau_p
beta_p = u0_geo + d_beta_p

r_real = (
    tau_p[:, None]*e
    + beta_p[:, None]*e_perp
)

u_s = np.linalg.norm(r_direct, axis=1)
u_control = np.linalg.norm(r_control, axis=1)
u_real = np.linalg.norm(r_real, axis=1)

# ==========================================================
# 6. Compare orbital position, velocity and acceleration
# ==========================================================

def derivative(x):
    return np.gradient(
        x, dt, axis=0, edge_order=2
    )

V_s = derivative(D_s)
V_p = derivative(D_p)

a_s = derivative(V_s)
a_p = derivative(V_p)

window = np.abs(t-t0) <= 2*tE

print("\nORBITAL DIFFERENCES WITHIN +/- 2 tE")

for name, x, y in [
    ("Displacement [AU]", D_s, D_p),
    ("Velocity [AU/day]", V_s, V_p),
    ("Acceleration [AU/day^2]", a_s, a_p),
]:
    d = np.linalg.norm(x-y, axis=1)[window]

    print(name)
    print("  RMS:", np.sqrt(np.mean(d**2)))
    print("  MAX:", d.max())

du = u_real[window]-u_s[window]

print("RMS separation difference:", np.sqrt(np.mean(du**2)))

# ==========================================================
# 7. Figures
# ==========================================================

fig, axes = plt.subplots(
    3, 2, figsize=(13, 10), sharex=True
)

for i, (name, x, y) in enumerate([
    ("Displacement [AU]", D_s, D_p),
    ("Velocity [AU/day]", V_s, V_p),
    ("Acceleration [AU/day²]", a_s, a_p),
]):
    for j, component in enumerate(["North", "East"]):

        ax = axes[i, j]

        ax.plot(
            t, x[:, j],
            color="black",
            label="Sedighe",
        )

        ax.plot(
            t, y[:, j],
            color="red",
            ls="--",
            label="pyLIMA",
        )

        ax.axvline(tref, color="gray", ls=":")
        ax.set_ylabel(name)
        ax.set_title(component)
        ax.set_xlim(t0-2*tE, t0+2*tE)
        ax.grid(alpha=0.2)
        ax.legend()

for ax in axes[-1]:
    ax.set_xlabel("Time [days]")

fig.tight_layout()

fig.savefig(
    out / "LC68900_orbital_comparison.png",
    dpi=200,
)

plt.close(fig)

# Compare trajectories.
fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    t, u_s,
    color="black",
    lw=3,
    label="Sedighe original",
)

ax.plot(
    t, u_control,
    color="cyan",
    ls="--",
    label="pyLIMA convention, same orbit",
)

ax.plot(
    t, u_real,
    color="red",
    label="pyLIMA convention, real orbit",
)

ax.set_xlim(t0-2*tE, t0+2*tE)
ax.set_xlabel("Time [days]")
ax.set_ylabel("Lens-source separation [theta_E]")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    out / "LC68900_trajectory_comparison.png",
    dpi=200,
)

plt.close(fig)

np.savetxt(
    out / "LC68900_orbital_comparison.csv",
    np.column_stack([
        t, D_s, D_p,
        V_s, V_p,
        a_s, a_p,
        u_s, u_control, u_real,
    ]),
    delimiter=",",
    header=(
        "time,"
        "DS_N,DS_E,DP_N,DP_E,"
        "VS_N,VS_E,VP_N,VP_E,"
        "AS_N,AS_E,AP_N,AP_E,"
        "u_sedighe,u_control,u_real"
    ),
)

print("\nResults saved in:", out)
