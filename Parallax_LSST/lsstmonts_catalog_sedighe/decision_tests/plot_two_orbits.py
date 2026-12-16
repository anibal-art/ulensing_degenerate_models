import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# BEGIN GALACTIC BULGE ANNOTATIONS

from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

_BULGE_COLOR = "forestgreen"

_original_savefig_bulge = Figure.savefig


def _annotate_bulge_direction(fig):

    if getattr(fig, "_bulge_annotated", False):
        return

    fig._bulge_annotated = True

    for ax in fig.axes:

        # -----------------------------------------
        # 3D orbit
        # -----------------------------------------

        if isinstance(ax, Axes3D):

            ax.quiver(
                0, 0, 0,
                1, 0, 0,
                color=_BULGE_COLOR,
                linewidth=2.5,
                arrow_length_ratio=0.12,
                label="Toward Galactic bulge",
            )

            ax.text(
                1.05, 0, 0,
                "Galactic\nbulge",
                color=_BULGE_COLOR,
                fontsize=10,
                fontweight="bold",
            )

            lo, hi = ax.get_xlim3d()

            ax.set_xlim3d(
                min(lo, -1.1),
                max(hi, 1.25),
            )

            ax.legend(loc="best")

            continue

        # -----------------------------------------
        # Identify 2D panels
        # -----------------------------------------

        title = ax.get_title().strip().upper()

        xlabel = ax.get_xlabel().strip().upper()
        ylabel = ax.get_ylabel().strip().upper()

        is_xy = (
            title == "XY"
            or (
                xlabel.startswith("X ")
                and ylabel.startswith("Y ")
            )
        )

        is_xz = (
            title == "XZ"
            or (
                xlabel.startswith("X ")
                and ylabel.startswith("Z ")
            )
        )

        is_yz = (
            title == "YZ"
            or (
                xlabel.startswith("Y ")
                and ylabel.startswith("Z ")
            )
        )

        # -----------------------------------------
        # XY and XZ projections
        # -----------------------------------------

        if is_xy or is_xz:

            ax.annotate(
                "",
                xy=(1.0, 0.0),
                xytext=(0.0, 0.0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": _BULGE_COLOR,
                    "lw": 2.5,
                    "mutation_scale": 18,
                },
                zorder=20,
            )

            ax.text(
                0.52, 0.08,
                "Galactic bulge",
                color=_BULGE_COLOR,
                fontsize=9,
                fontweight="bold",
                ha="center",
                zorder=21,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.8,
                    "pad": 2,
                },
            )

            continue

        # -----------------------------------------
        # YZ projection:
        # +X perpendicular to the plane
        # -----------------------------------------

        if is_yz:

            ax.scatter(
                [0], [0],
                s=180,
                facecolors="none",
                edgecolors=_BULGE_COLOR,
                linewidths=2,
                zorder=20,
            )

            ax.scatter(
                [0], [0],
                s=20,
                color=_BULGE_COLOR,
                zorder=21,
            )

            ax.annotate(
                "Galactic bulge\nout of plane (+X)",
                xy=(0, 0),
                xytext=(0.12, 0.25),
                color=_BULGE_COLOR,
                fontsize=9,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "-",
                    "color": _BULGE_COLOR,
                },
                zorder=22,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.8,
                    "pad": 2,
                },
            )

            continue

        # -----------------------------------------
        # Cartesian coordinates versus time
        # -----------------------------------------

        if ylabel.startswith("X "):

            component = 1.0
            coordinate = "X"

        elif ylabel.startswith("Y "):

            component = 0.0
            coordinate = "Y"

        elif ylabel.startswith("Z "):

            component = 0.0
            coordinate = "Z"

        else:

            continue

        ax.axhline(
            component,
            color=_BULGE_COLOR,
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
            zorder=1,
        )

        ax.text(
            0.98,
            0.94,
            f"Bulge direction: {coordinate} = {component:g}",
            transform=ax.transAxes,
            color=_BULGE_COLOR,
            fontsize=9,
            fontweight="bold",
            ha="right",
            va="top",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )


def _savefig_with_bulge(self, *args, **kwargs):

    _annotate_bulge_direction(self)

    return _original_savefig_bulge(
        self, *args, **kwargs
    )


Figure.savefig = _savefig_with_bulge

# END GALACTIC BULGE ANNOTATIONS



from astropy.coordinates import SkyCoord, get_body_barycentric_posvel
from astropy.time import Time
import astropy.units as u

out = Path("decision_tests/results/sedighe_examples")
out.mkdir(parents=True, exist_ok=True)

# Mismo origen que venimos usando
origin_jd = 2461208.7013803166

# Un año
t = np.linspace(0.0, 365.2425, 1001)
omega = 2.0 * np.pi / 365.2425

# =========================
# 1) Órbita de Sedighe
# =========================
# Normal del plano obtenida de la traducción literal del formalismo de Sedighe
n_sed = np.array([-np.sqrt(3)/2.0, 0.0, 0.5])
n_sed = n_sed / np.linalg.norm(n_sed)

# Base ortonormal del plano
u_sed = np.array([0.5, 0.0, np.sqrt(3)/2.0])   # punto inicial
u_sed = u_sed / np.linalg.norm(u_sed)

v_sed = np.cross(n_sed, u_sed)
v_sed = v_sed / np.linalg.norm(v_sed)

# r(t) = cos(wt) u + sin(wt) v
xyz_sed = (
    np.cos(omega*t)[:, None] * u_sed[None, :]
    + np.sin(omega*t)[:, None] * v_sed[None, :]
)

# =========================
# 2) Órbita real Astropy
# =========================
times = Time(origin_jd + t, format="jd", scale="tdb")

earth_bary = get_body_barycentric_posvel("earth", times)[0]
sun_bary   = get_body_barycentric_posvel("sun",   times)[0]

earth_helio_icrs = earth_bary - sun_bary
sc_icrs = SkyCoord(earth_helio_icrs, frame="icrs")
sc_gal  = sc_icrs.galactic.cartesian

xyz_real = np.column_stack([
    sc_gal.x.to_value(u.au),
    sc_gal.y.to_value(u.au),
    sc_gal.z.to_value(u.au),
])

# =========================
# 3) Plano medio de Astropy
# =========================
# Ajuste por SVD para visualizar la inclinación efectiva
_, _, vh = np.linalg.svd(xyz_real, full_matrices=False)
n_real = vh[-1]
n_real = n_real / np.linalg.norm(n_real)
if n_real[2] < 0:
    n_real = -n_real

angle = np.degrees(np.arccos(np.clip(np.abs(np.dot(n_sed, n_real)), -1.0, 1.0)))

print("Sedighe normal :", n_sed)
print("Astropy normal  :", n_real)
print("Angle between orbital planes [deg]:", angle)

# =========================
# 4) Figura XYZ vs tiempo
# =========================
fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

labels = ["X [AU]", "Y [AU]", "Z [AU]"]
for i in range(3):
    axes[i].plot(t, xyz_sed[:, i],  label="Sedighe", color="black", lw=2)
    axes[i].plot(t, xyz_real[:, i], label="Astropy", color="red",   lw=2, ls="--")
    axes[i].set_ylabel(labels[i])
    axes[i].grid(True, alpha=0.25)

axes[0].legend()
axes[0].set_title("Earth heliocentric orbit in Galactic coordinates")
axes[-1].set_xlabel("Time since OpSim start [days]")

fig.tight_layout()
fig.savefig(out / "orbit_compare_xyz_vs_time.png", dpi=200)
plt.close(fig)

# =========================
# 5) Proyecciones 2D
# =========================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

pairs = [
    (0, 1, "X [AU]", "Y [AU]", "XY"),
    (0, 2, "X [AU]", "Z [AU]", "XZ"),
    (1, 2, "Y [AU]", "Z [AU]", "YZ"),
]

for ax, (i, j, xl, yl, title) in zip(axes, pairs):
    ax.plot(xyz_sed[:, i],  xyz_sed[:, j],  color="black", lw=2, label="Sedighe")
    ax.plot(xyz_real[:, i], xyz_real[:, j], color="red",   lw=2, ls="--", label="Astropy")

    # marcar t=0
    ax.scatter(xyz_sed[0, i],  xyz_sed[0, j],  color="black", s=50)
    ax.scatter(xyz_real[0, i], xyz_real[0, j], color="red",   s=50)

    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")

axes[0].legend()
fig.suptitle(f"Sedighe vs Astropy orbit projections\nPlane-angle difference = {angle:.3f} deg")
fig.tight_layout()
fig.savefig(out / "orbit_compare_projections.png", dpi=200)
plt.close(fig)

# =========================
# 6) Vista 3D
# =========================
fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot(xyz_sed[:, 0],  xyz_sed[:, 1],  xyz_sed[:, 2],  color="black", lw=2, label="Sedighe")
ax.plot(xyz_real[:, 0], xyz_real[:, 1], xyz_real[:, 2], color="red",   lw=2, ls="--", label="Astropy")

ax.scatter([0], [0], [0], s=120, label="Sun")
ax.scatter([xyz_sed[0,0]],  [xyz_sed[0,1]],  [xyz_sed[0,2]],  color="black", s=60)
ax.scatter([xyz_real[0,0]], [xyz_real[0,1]], [xyz_real[0,2]], color="red",   s=60)

ax.set_xlabel("Galactic X [AU]")
ax.set_ylabel("Galactic Y [AU]")
ax.set_zlabel("Galactic Z [AU]")
ax.set_title("Earth heliocentric orbit")
ax.legend()

fig.tight_layout()
fig.savefig(out / "orbit_compare_3d.png", dpi=200)
plt.close(fig)

print("Saved:")
print(out / "orbit_compare_xyz_vs_time.png")
print(out / "orbit_compare_projections.png")
print(out / "orbit_compare_3d.png")
