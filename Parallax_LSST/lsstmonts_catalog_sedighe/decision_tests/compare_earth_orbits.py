import numpy as np
from pathlib import Path

from astropy.coordinates import (
    SkyCoord,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
from astropy.time import Time
import astropy.units as u

from pyLIMA.parallax import parallax as pl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("decision_tests/results/sedighe_examples")
out.mkdir(parents=True, exist_ok=True)

origin_jd = 2461208.7013803166
year = 365.2425
omega = 2*np.pi/year

t = np.linspace(0, year, 3653)
jd = origin_jd + t

def unit(x):
    return x / np.linalg.norm(x)

def rms(a, b):
    return np.sqrt(np.mean(np.sum((a-b)**2, axis=1)))

def angle(a, b):
    return np.degrees(np.arccos(
        np.clip(np.dot(unit(a), unit(b)), -1, 1)
    ))

# =====================================================
# 1. Sedighe orbit in Galactic Cartesian coordinates
# =====================================================

incl = np.deg2rad(60)

p_s = np.array([np.cos(incl), 0, np.sin(incl)])
q_s = np.array([0, 1, 0])

normal_s = unit(np.cross(p_s, q_s))

def circular_orbit(p, q):
    return (
        np.cos(omega*t)[:, None]*p
        + np.sin(omega*t)[:, None]*q
    )

orbit_s = circular_orbit(p_s, q_s)

# =====================================================
# 2. Real Earth orbit from pyLIMA
# =====================================================

earth, vearth = pl.Earth_ephemerides(jd)

# pyLIMA returns barycentric positions.
# Subtract the Sun to compare heliocentric orbits.

with solar_system_ephemeris.set("builtin"):
    sun, vsun = get_body_barycentric_posvel(
        "sun", Time(jd, format="jd")
    )

earth_helio = earth - sun.xyz.to_value(u.au).T

vearth_helio = (
    vearth - vsun.xyz.to_value(u.au/u.day).T
)

def icrs_to_galactic(x):
    c = SkyCoord(
        x=x[:, 0]*u.au,
        y=x[:, 1]*u.au,
        z=x[:, 2]*u.au,
        representation_type="cartesian",
        frame="icrs",
    )
    return c.galactic.cartesian.xyz.to_value(u.au).T

orbit_p = icrs_to_galactic(earth_helio)
velocity_p = icrs_to_galactic(vearth_helio)

normal_p = unit(np.cross(
    orbit_p[0], velocity_p[0]
))

# =====================================================
# 3. Circular orbit with real orientation and phase
# =====================================================

p_c = unit(orbit_p[0])
q_c = unit(np.cross(normal_p, p_c))

orbit_c = circular_orbit(p_c, q_c)

# =====================================================
# 4. Sedighe plane, with phase aligned to real Earth
# =====================================================

phase = np.arctan2(
    np.dot(orbit_p[0], q_s),
    np.dot(orbit_p[0], p_s),
)

orbit_sp = (
    np.cos(omega*t+phase)[:, None]*p_s
    + np.sin(omega*t+phase)[:, None]*q_s
)

# =====================================================
# 5. Orbital geometry
# =====================================================

z_gal = np.array([0, 0, 1])

nodes_s = unit(np.cross(z_gal, normal_s))
nodes_p = unit(np.cross(z_gal, normal_p))

print("\nORBITAL GEOMETRY")

for name, normal, nodes in [
    ("Sedighe", normal_s, nodes_s),
    ("pyLIMA", normal_p, nodes_p),
]:
    inclination = angle(normal, z_gal)

    print("\n", name)
    print("Normal:", normal)
    print("Inclination [deg]:", inclination)
    print("Ascending node longitude [deg]:",
          np.degrees(np.arctan2(nodes[1], nodes[0])) % 360)

print("\nAngle between normals [deg]:",
      angle(normal_s, normal_p))

print("Angle between orbital planes [deg]:",
      min(angle(normal_s, normal_p),
          180-angle(normal_s, normal_p)))

print("Initial phase correction [deg]:",
      np.degrees(phase))

print("\nRMS POSITION DIFFERENCES [AU]")

print("Sedighe vs real:",
      rms(orbit_s, orbit_p))

print("Sedighe phase-aligned vs real:",
      rms(orbit_sp, orbit_p))

print("Real circular vs real ephemerides:",
      rms(orbit_c, orbit_p))

# =====================================================
# 6. Plot 3D orbits
# =====================================================

curves = [
    ("Sedighe", orbit_s, "black", "-"),
    ("Sedighe phase-aligned", orbit_sp, "orange", "--"),
    ("Real circular", orbit_c, "blue", "--"),
    ("pyLIMA", orbit_p, "red", "-"),
]

fig = plt.figure(figsize=(10, 9))
ax = fig.add_subplot(111, projection="3d")

for name, r, color, ls in curves:

    ax.plot(*r.T, color=color, ls=ls, label=name)

    # Position at t=0
    ax.scatter(*r[0], color=color, s=65)

ax.scatter(0, 0, 0, color="gold", s=120, label="Sun")

ax.set_xlabel("Galactic X [AU]")
ax.set_ylabel("Galactic Y [AU]")
ax.set_zlabel("Galactic Z [AU]")

ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_zlim(-1.1, 1.1)
ax.set_box_aspect([1, 1, 1])

ax.legend()
ax.set_title("Earth heliocentric orbit")

fig.tight_layout()
fig.savefig(out / "earth_orbits_3D.png", dpi=200)
plt.close(fig)

# =====================================================
# 7. Cartesian projections
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (i, j) in zip(axes, [(0,1), (0,2), (1,2)]):

    for name, r, color, ls in curves:
        ax.plot(r[:, i], r[:, j],
                color=color, ls=ls, label=name)

        ax.scatter(r[0, i], r[0, j], color=color, s=30)

    ax.set_xlabel("XYZ"[i] + " [AU]")
    ax.set_ylabel("XYZ"[j] + " [AU]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

axes[0].legend(fontsize=8)

fig.tight_layout()
fig.savefig(out / "earth_orbits_projections.png", dpi=200)
plt.close(fig)

# =====================================================
# 8. Position versus time
# =====================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for j, ax in enumerate(axes):

    for name, r, color, ls in curves:
        ax.plot(t, r[:, j], color=color, ls=ls, label=name)

    ax.set_ylabel("XYZ"[j] + " [AU]")
    ax.grid(alpha=0.2)

axes[0].legend(ncol=2)
axes[-1].set_xlabel("Time since OpSim start [days]")

fig.tight_layout()
fig.savefig(out / "earth_orbits_time.png", dpi=200)
plt.close(fig)

np.savetxt(
    out / "earth_orbits.csv",
    np.column_stack([t, orbit_s, orbit_sp, orbit_c, orbit_p]),
    delimiter=",",
    header="t,S_X,S_Y,S_Z,SP_X,SP_Y,SP_Z,C_X,C_Y,C_Z,P_X,P_Y,P_Z",
)

print("\nResults saved in:", out)
