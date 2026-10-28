#!/usr/bin/env python3
"""
Politica de ajuste sin la verdad, probada sobre UN evento del experimento
Sedighe (LRT de paralaje oculta, solo Rubin).

Compara, sobre la misma curva de luz:

* produccion (lrt_two_fit_policy_v2): 1 TRF H1 desde la verdad y
  1 TRF H0 desde la verdad compartida (lrt_engine.lrt_fit_policy);
* politica ciega (este script), que no usa ningun valor verdadero:
    1. t0 candidatos desde los datos (puntos mas significativos);
    2. grilla H0 en (t0, u0, tE, rho) con flujos perfilados
       (fitting.flux_profile, sin optimizador);
    3. TRF H0 desde los K mejores puntos distintos de la grilla
       (coordenadas log_te_rho, como H0 de produccion);
    4. grilla de piE para H1 alrededor del mejor H0, para u0 > 0 y u0 < 0;
    5. TRF H1 desde: el mejor H0 con piE = 0 (anidado) y el mejor punto de
       la grilla de piE de cada signo de u0;
    6. TRF H0 "proyectado" desde el mejor H1 con piE = 0.

Todos los ajustes son fit_lc.fit_rubin_roman via lrt_engine.run_one_fit_full,
con los bounds de produccion (independientes de la verdad). Las grillas solo
evaluan el chi2 del modelo pyLIMA de roman_rubin con flujos perfilados.
La verdad se usa solo para la corrida de produccion y como marca en los
graficos.

Uso en CHE (mismas variables de entorno que la produccion):

    export ROMAN_RUBIN_DIR=...  ULENSING_DEGENERATE_MODELS_ROOT=...
    export PARALLAX_LSST_BASE=...  OUTPUT_ROOT=...  RUBIN_SIM_DATA_DIR=...
    python blind_fit_policy_one_event.py \
        --config <config congelada LRT_TWO_FIT_V2.json> \
        --h5 <RUN_DIR>/h5/Event_<row>.h5 \
        --out-dir <carpeta de salida>
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BANDS = ("u", "g", "r", "i", "z", "y")


# ============================================================
# Datos
# ============================================================

def rubin_points(meta):
    """Lista de (banda, t, mag, err) con todos los puntos de Rubin."""
    out = []
    for b in BANDS:
        lc = meta["curves"].get(b, np.empty((0, 3)))
        for t, m, e in np.asarray(lc, dtype=float).reshape(-1, 3):
            out.append((b, t, m, e))
    return out


def t0_candidates(meta, n_max=4, min_sep_days=1.0):
    """
    t0 candidatos desde los datos: tiempos de los puntos con mayor
    abrillantamiento significativo respecto de la mediana de su banda.
    """
    scored = []
    for b in BANDS:
        lc = np.asarray(meta["curves"].get(b, np.empty((0, 3))), dtype=float).reshape(-1, 3)
        if len(lc) < 3:
            continue
        base = np.median(lc[:, 1])
        z = (base - lc[:, 1]) / lc[:, 2]
        for t, zz in zip(lc[:, 0], z):
            scored.append((float(zz), float(t)))
    scored.sort(reverse=True)
    chosen = []
    for zz, t in scored:
        if all(abs(t - c) > min_sep_days for c in chosen):
            chosen.append(t)
        if len(chosen) >= n_max:
            break
    return chosen, scored[:20]


# ============================================================
# Modelos pyLIMA de roman_rubin para evaluar chi2 en grillas
# ============================================================

def lsst_dict(meta):
    return {b: np.asarray(meta["curves"].get(b, np.empty((0, 3))), dtype=float) for b in BANDS}


def build_eval_model(meta, parallax, t0_ref, ephemerides=None):
    """Modelo FSPL (con o sin paralaje) con flujos perfilados, sobre los datos."""
    from fitting.fit_event import create_fit_event
    from fitting.fit_parameters import build_fit_pyLIMA_model
    from fitting.flux_profile import enable_bounded_flux_profile

    e = create_fit_event(
        meta["Source"], ephemerides, np.asarray(meta["curves"].get("W149", np.empty((0, 3)))),
        lsst_dict(meta), ra=meta["event_ra"], dec=meta["event_dec"], roman_name="Roman",
    )
    model = build_fit_pyLIMA_model(
        e, "FSPL", {"t0": float(t0_ref), "piEN": 0.0, "piEE": 0.0}, fit_parallax=parallax,
    )
    enable_bounded_flux_profile(model)
    return model


def chi2_at(model, vector):
    """chi2 con flujos perfilados (vector sin flujos)."""
    from pyLIMA.fits import objective_functions as of
    try:
        p = model.compute_pyLIMA_parameters(np.asarray(vector, dtype=float))
        res, _ = of.all_telescope_photometric_residuals(model, p, norm=True)
        r = np.concatenate([np.asarray(x, dtype=float) for x in res if len(x)])
        r = r[np.isfinite(r)]
        return float(np.sum(r * r)) if len(r) else np.inf
    except Exception:
        return np.inf


# ============================================================
# Grillas
# ============================================================

def h0_grid(model_h0, t0s, u0s, tEs, rhos):
    chi2 = np.full((len(t0s), len(u0s), len(tEs), len(rhos)), np.inf)
    for a, t0 in enumerate(t0s):
        for b, u0 in enumerate(u0s):
            for c, tE in enumerate(tEs):
                for d, rho in enumerate(rhos):
                    chi2[a, b, c, d] = chi2_at(model_h0, [t0, u0, tE, rho])
    return chi2


def distinct_minima(chi2, t0s, u0s, tEs, rhos, k, min_dlog=0.3, min_dt0=1.0):
    """Los k mejores puntos de la grilla que no son vecinos entre si."""
    order = np.argsort(chi2, axis=None)
    picked = []
    for flat in order:
        if not np.isfinite(chi2.flat[flat]):
            break
        a, b, c, d = np.unravel_index(flat, chi2.shape)
        cand = dict(t0=t0s[a], u0=u0s[b], tE=tEs[c], rho=rhos[d], chi2=float(chi2[a, b, c, d]))
        close = False
        for q in picked:
            if (abs(cand["t0"] - q["t0"]) < min_dt0
                    and abs(np.log10(cand["u0"] / q["u0"])) < min_dlog
                    and abs(np.log10(cand["tE"] / q["tE"])) < min_dlog):
                close = True
                break
        if not close:
            picked.append(cand)
        if len(picked) >= k:
            break
    return picked


def pie_grid(model_h1, h0_best, radii, n_angles):
    """chi2 de H1 en una grilla polar de piE, para u0 > 0 y u0 < 0."""
    pts = [(0.0, 0.0)]
    for r in radii:
        for ang in np.linspace(0.0, 2 * np.pi, n_angles, endpoint=False):
            pts.append((r * np.cos(ang), r * np.sin(ang)))  # (piEN, piEE)
    out = {}
    for sign in (+1, -1):
        rows = []
        for piEN, piEE in pts:
            v = [h0_best["t0"], sign * abs(h0_best["u0"]), h0_best["tE"], h0_best["rho"], piEN, piEE]
            rows.append((piEN, piEE, chi2_at(model_h1, v)))
        out[sign] = np.array(rows)
    return out


# ============================================================
# Ajustes TRF (roman_rubin via lrt_engine.run_one_fit_full)
# ============================================================

def make_trf(core, fit_lc, run_one_fit_full, meta_blind, log):
    def trf(hyp, initial, label, coords):
        w0 = time.time()
        try:
            rec = run_one_fit_full(core, fit_lc, meta_blind, hyp, dict(initial), label,
                                   coordinate_mode=coords)
            out = {"label": label, "hypothesis": hyp, "coords": coords, "initial": dict(initial),
                   "chi2": float(rec["chi2"]), "t0": rec["t0"], "u0": rec["u0"], "tE": rec["tE"],
                   "rho": rec["rho"], "piEN": rec.get("piEN"), "piEE": rec.get("piEE"),
                   "nfev": rec.get("optimizer_nfev"), "status": "success"}
        except Exception as exc:
            out = {"label": label, "hypothesis": hyp, "coords": coords, "initial": dict(initial),
                   "chi2": np.inf, "status": f"error: {type(exc).__name__}: {exc}"}
        out["wall_s"] = time.time() - w0
        log.append(out)
        print(f"[TRF] {label:28s} {hyp} chi2={out['chi2']:.4f}  ({out['wall_s']:.1f} s)  {out['status']}",
              flush=True)
        return out
    return trf


def run_blind_policy(meta, core, fit_lc, run_one_fit_full, args):
    timing = {}
    fits = []

    # 1. t0 candidatos desde los datos
    t0s, top_scores = t0_candidates(meta, n_max=args.n_t0)
    print("[blind] t0 candidatos:", [round(t, 3) for t in t0s])

    # 2. grilla H0
    u0s = np.logspace(np.log10(args.u0_min), np.log10(args.u0_max), args.n_u0)
    tEs = np.logspace(np.log10(args.te_min), np.log10(args.te_max), args.n_te)
    rhos = np.array(args.rhos, dtype=float)
    model_h0 = build_eval_model(meta, parallax=False, t0_ref=t0s[0], ephemerides=core.EPHEMERIDES)
    w0 = time.time()
    grid0 = h0_grid(model_h0, t0s, u0s, tEs, rhos)
    timing["h0_grid_s"] = time.time() - w0
    timing["h0_grid_n"] = int(grid0.size)
    print(f"[blind] grilla H0: {grid0.size} puntos en {timing['h0_grid_s']:.1f} s, "
          f"chi2_min={np.nanmin(grid0):.3f}")

    starts = distinct_minima(grid0, t0s, u0s, tEs, rhos, args.k_h0)

    # El evento "ciego": la referencia de paralaje y el centro de los bounds
    # angostos (que luego se reemplazan por los de produccion) salen de los datos.
    meta_blind = dict(meta)
    meta_blind["true_params"] = {"t0": starts[0]["t0"], "u0": starts[0]["u0"], "tE": starts[0]["tE"],
                                 "rho": starts[0]["rho"], "piEN": 0.0, "piEE": 0.0}
    trf = make_trf(core, fit_lc, run_one_fit_full, meta_blind, fits)

    # 3. TRF H0 desde la grilla
    w0 = time.time()
    h0_fits = [trf("H0", {k: s[k] for k in ("t0", "u0", "tE", "rho")}, f"H0_grid_{j}", "log_te_rho")
               for j, s in enumerate(starts)]
    h0_best = min(h0_fits, key=lambda f: f["chi2"])

    # 4. grilla de piE alrededor del mejor H0 (referencia de paralaje = t0 del mejor H0)
    t0_ref = h0_best["t0"]
    meta_blind["true_params"] = {"t0": t0_ref, "u0": abs(h0_best["u0"]), "tE": h0_best["tE"],
                                 "rho": h0_best["rho"], "piEN": 0.0, "piEE": 0.0}
    model_h1 = build_eval_model(meta, parallax=True, t0_ref=t0_ref, ephemerides=core.EPHEMERIDES)
    radii = np.logspace(np.log10(args.pie_min), np.log10(args.pie_max), args.n_pie_r)
    w1 = time.time()
    gridp = pie_grid(model_h1, h0_best, radii, args.n_pie_ang)
    timing["pie_grid_s"] = time.time() - w1
    timing["pie_grid_n"] = int(sum(len(v) for v in gridp.values()))
    print(f"[blind] grilla piE: {timing['pie_grid_n']} puntos en {timing['pie_grid_s']:.1f} s")

    # 5. TRF H1
    base = {"t0": h0_best["t0"], "tE": h0_best["tE"], "rho": h0_best["rho"]}
    h1_fits = [trf("H1", {**base, "u0": abs(h0_best["u0"]), "piEN": 0.0, "piEE": 0.0},
                   "H1_embedded_H0", "physical")]
    for sign in (+1, -1):
        g = gridp[sign]
        j = int(np.argmin(g[:, 2]))
        h1_fits.append(trf("H1", {**base, "u0": sign * abs(h0_best["u0"]),
                                  "piEN": float(g[j, 0]), "piEE": float(g[j, 1])},
                           f"H1_pie_grid_u0{'+' if sign > 0 else '-'}", "physical"))
    h1_best = min(h1_fits, key=lambda f: f["chi2"])

    # 6. H0 proyectado desde el mejor H1
    h0_fits.append(trf("H0", {k: h1_best[k] for k in ("t0", "u0", "tE", "rho")},
                       "H0_projected_from_H1", "log_te_rho"))
    h0_best = min(h0_fits, key=lambda f: f["chi2"])
    timing["trf_total_s"] = time.time() - w0 - timing["pie_grid_s"]

    return {
        "t0_candidates": t0s,
        "top_point_scores": top_scores,
        "grid_axes": {"t0": list(map(float, t0s)), "u0": u0s.tolist(), "tE": tEs.tolist(),
                      "rho": rhos.tolist(), "pie_radii": radii.tolist(), "n_pie_angles": args.n_pie_ang},
        "h0_grid_chi2": grid0,
        "pie_grid": gridp,
        "h0_grid_starts": starts,
        "t0_ref_parallax": t0_ref,
        "fits": fits,
        "h0_best": h0_best,
        "h1_best": h1_best,
        "chi2_h0": h0_best["chi2"],
        "chi2_h1": h1_best["chi2"],
        "delta_chi2_lrt": h0_best["chi2"] - h1_best["chi2"],
        "n_trf": len(fits),
        "timing": timing,
    }


# ============================================================
# Graficos
# ============================================================

def model_mag_curves(meta, vector, parallax, t0_ref, times, ephemerides=None):
    """Magnitudes del modelo por banda en tiempos densos (flujos perfilados en los datos)."""
    from fitting.fit_event import create_fit_event
    from fitting.fit_parameters import build_fit_pyLIMA_model
    from pyLIMA.toolbox import brightness_transformation as bt

    data_model = build_eval_model(meta, parallax, t0_ref, ephemerides)
    chi2_at(data_model, vector)
    fluxes = getattr(data_model, "_bounded_profile_last_fluxes", {})

    dense = {b: np.column_stack([times, np.full_like(times, 20.0), np.full_like(times, 0.01)])
             if b in fluxes else np.empty((0, 3)) for b in BANDS}
    e = create_fit_event(meta["Source"], ephemerides, np.empty((0, 3)), dense,
                         ra=meta["event_ra"], dec=meta["event_dec"], roman_name="Roman")
    m = build_fit_pyLIMA_model(e, "FSPL", {"t0": float(t0_ref)}, fit_parallax=parallax)
    p = m.compute_pyLIMA_parameters(np.asarray(vector, dtype=float))
    out = {}
    for tel in m.event.telescopes:
        f = fluxes[tel.name]
        p["fsource_" + tel.name] = f["fsource"]
        p["ftotal_" + tel.name] = f["ftotal"]
        flux = m.compute_the_microlensing_model(tel, p)["photometry"]
        out[tel.name] = bt.flux_to_magnitude(np.asarray(flux, dtype=float))
    return out


def make_plots(meta, blind, prod, out_dir, tag, ephemerides=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    truth = meta.get("truth", {})
    out_dir = Path(out_dir)
    paths = []

    # ---------- 1. grilla H0: perfil en (tE, u0) ----------
    ax_u0 = np.array(blind["grid_axes"]["u0"])
    ax_te = np.array(blind["grid_axes"]["tE"])
    g = blind["h0_grid_chi2"]
    prof = np.min(g, axis=(0, 3))  # min sobre t0 y rho -> (u0, tE)
    dchi = prof - np.min(prof) + 1.0
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.pcolormesh(ax_te, ax_u0, dchi, norm=LogNorm(vmin=1, vmax=max(10, np.nanmax(dchi[np.isfinite(dchi)]))),
                       shading="nearest", cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"$\chi^2-\chi^2_{\min,grid}+1$ (min. sobre $t_0,\rho$)")
    for j, s in enumerate(blind["h0_grid_starts"]):
        ax.plot(s["tE"], s["u0"], "wx", ms=10, mew=2, label="arranques de la grilla" if j == 0 else None)
    lines = []
    for f in blind["fits"]:
        if f["hypothesis"] == "H0" and f["status"] == "success":
            j = len(lines) + 1
            ini = f["initial"]
            ax.annotate("", (f["tE"], abs(f["u0"])), (ini["tE"], abs(ini["u0"])),
                        arrowprops=dict(arrowstyle="->", color="orange", lw=1.2))
            ax.plot(f["tE"], abs(f["u0"]), "o", mfc="none", mec="orange", ms=10, mew=2)
            ax.text(f["tE"], abs(f["u0"]), f" {j}", color="orange", fontsize=9, fontweight="bold")
            lines.append(f"{j}: {f['label']}  $\\chi^2$={f['chi2']:.2f}")
    ax.text(0.99, 0.99, "TRF H0 (flecha: arranque -> final)\n" + "\n".join(lines), transform=ax.transAxes,
            ha="right", va="top", fontsize=7, bbox=dict(fc="white", alpha=0.85))
    if prod is not None and prod.get("final_h0"):
        ax.plot(prod["final_h0"]["tE"], abs(prod["final_h0"]["u0"]), "s", mfc="none", mec="red",
                ms=11, mew=2, label=f"H0 produccion $\\chi^2$={prod['chi2_h0']:.1f}")
    if truth:
        ax.plot(truth["tE"], abs(truth["u0"]), "*", color="magenta", ms=14, label="verdad (solo referencia)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$t_E$ [d]"); ax.set_ylabel(r"$|u_0|$")
    ax.set_title(f"{tag}: grilla H0 (flujos perfilados)")
    ax.legend(fontsize=8, loc="lower left")
    p = out_dir / f"{tag}_h0_grid.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # ---------- 2. grilla de piE ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    allg = np.concatenate([blind["pie_grid"][s][:, 2] for s in (1, -1)])
    cmin = np.nanmin(allg[np.isfinite(allg)])
    vmax = max(10, np.nanmax((allg - cmin + 1)[np.isfinite(allg)]))
    for ax, sign in zip(axes, (1, -1)):
        gp = blind["pie_grid"][sign]
        sc = ax.scatter(gp[:, 1], gp[:, 0], c=gp[:, 2] - cmin + 1, norm=LogNorm(1, vmax), cmap="viridis", s=28)
        lines = []
        for f in blind["fits"]:
            if f["hypothesis"] == "H1" and f["status"] == "success" and np.sign(f["u0"]) == sign:
                j = len(lines) + 1
                ax.plot(f["initial"]["piEE"], f["initial"]["piEN"], "x", color="orange", ms=9, mew=2)
                ax.annotate("", (f["piEE"], f["piEN"]), (f["initial"]["piEE"], f["initial"]["piEN"]),
                            arrowprops=dict(arrowstyle="->", color="orange"))
                ax.plot(f["piEE"], f["piEN"], "o", mfc="none", mec="orange", ms=10, mew=2)
                ax.text(f["piEE"], f["piEN"], f" {j}", color="orange", fontsize=9, fontweight="bold")
                lines.append(f"{j}: {f['label']}  $\\chi^2$={f['chi2']:.2f}")
        if lines:
            ax.text(0.99, 0.99, "TRF H1 que terminan con este signo de u0\n" + "\n".join(lines),
                    transform=ax.transAxes, ha="right", va="top", fontsize=7, bbox=dict(fc="white", alpha=0.85))
        if prod is not None and prod.get("final_h1") and np.sign(prod["final_h1"]["u0"]) == sign:
            ax.plot(prod["final_h1"]["piEE"], prod["final_h1"]["piEN"], "s", mfc="none", mec="red", ms=11,
                    mew=2, label=f"H1 produccion $\\chi^2$={prod['chi2_h1']:.1f}")
        if truth.get("piEN") is not None and np.sign(truth["u0"]) == sign:
            ax.plot(truth["piEE"], truth["piEN"], "*", color="magenta", ms=14, label="verdad (solo referencia)")
        ax.set_xscale("symlog", linthresh=0.03); ax.set_yscale("symlog", linthresh=0.03)
        ax.grid(alpha=0.3)
        ax.set_xlabel(r"$\pi_{E,E}$"); ax.set_title(f"u0 {'> 0' if sign > 0 else '< 0'}")
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel(r"$\pi_{E,N}$")
    fig.colorbar(sc, ax=axes, label=r"$\chi^2-\chi^2_{\min}+1$ (resto en el mejor H0)")
    fig.suptitle(f"{tag}: grilla de $\\pi_E$ para H1 (cruces: arranques; circulos: TRF)")
    p = out_dir / f"{tag}_pie_grid.png"; fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # ---------- 3. chi2 de todos los ajustes ----------
    rows = [(f["label"], f["chi2"], "C0" if f["hypothesis"] == "H0" else "C1") for f in blind["fits"]]
    if prod is not None:
        rows += [("H0 produccion (verdad)", prod.get("chi2_h0", np.nan), "red"),
                 ("H1 produccion (verdad)", prod.get("chi2_h1", np.nan), "darkred")]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.5))
    vals = np.array([r[1] for r in rows], dtype=float)
    ref = np.nanmin(vals[np.isfinite(vals)])
    ax.barh([r[0] for r in rows], vals - ref + 1e-3, color=[r[2] for r in rows])
    ax.set_xscale("log"); ax.set_xlabel(r"$\chi^2-\chi^2_{\min}$ (+1e-3)")
    txt = f"ciega: T={blind['delta_chi2_lrt']:.3f}"
    if prod is not None and "delta_chi2_lrt" in prod:
        txt += f"   produccion: T={prod['delta_chi2_lrt']:.3f}"
    ax.set_title(f"{tag}: {txt}")
    p = out_dir / f"{tag}_fits_chi2.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # ---------- 4. curvas de luz ----------
    pts = rubin_points(meta)
    times = np.array([q[1] for q in pts])
    tmin, tmax = times.min(), times.max()
    h0, h1 = blind["h0_best"], blind["h1_best"]
    tc = h1["t0"]; half = float(np.clip(2 * h1["tE"], 30.0, 400.0))
    dense = np.unique(np.concatenate([np.linspace(tmin, tmax, 1500),
                                      np.linspace(max(tmin, tc - half), min(tmax, tc + half), 1500)]))
    curves = {
        "H0 ciego": model_mag_curves(meta, [h0["t0"], h0["u0"], h0["tE"], h0["rho"]], False, h0["t0"], dense,
                                     ephemerides),
        "H1 ciego": model_mag_curves(meta, [h1["t0"], h1["u0"], h1["tE"], h1["rho"], h1["piEN"], h1["piEE"]],
                                     True, blind["t0_ref_parallax"], dense, ephemerides),
    }
    used = [b for b in BANDS if len(meta["curves"].get(b, [])) > 0]
    fig, axes = plt.subplots(len(used), 2, figsize=(13, 2.6 * len(used)), squeeze=False)
    for row, b in enumerate(used):
        lc = np.asarray(meta["curves"][b])
        for col, (lo, hi) in enumerate([(tmin, tmax), (max(tmin, tc - half), min(tmax, tc + half))]):
            ax = axes[row, col]
            ax.errorbar(lc[:, 0], lc[:, 1], lc[:, 2], fmt=".", color="k", ms=4, label=f"datos {b}")
            for (lab, cv), sty in zip(curves.items(), ("-", "--")):
                if b in cv:
                    ax.plot(dense, cv[b], sty, lw=1.2, label=lab)
            ax.set_xlim(lo, hi); ax.invert_yaxis()
            ax.set_ylabel(f"{b} [mag]")
            if row == 0:
                ax.set_title("curva completa" if col == 0 else f"zoom t0 +- {half:.0f} d")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel("JD"); axes[-1, 1].set_xlabel("JD")
    fig.suptitle(f"{tag}: datos y mejores modelos ciegos (H0 y H1)")
    p = out_dir / f"{tag}_lightcurves.png"; fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)
    return paths


# ============================================================
# Salida
# ============================================================

def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def summarize(meta, blind, prod):
    print("\n" + "=" * 78)
    print(f"Evento {meta['row']}  (generado con {meta.get('generating_model')})")
    if meta.get("truth"):
        print("verdad (referencia):", {k: round(v, 6) for k, v in meta["truth"].items()})
    print(f"\nCIEGA: {blind['n_trf']} TRF, grilla H0 {blind['timing']['h0_grid_n']} pts "
          f"({blind['timing']['h0_grid_s']:.1f} s), grilla piE {blind['timing']['pie_grid_n']} pts "
          f"({blind['timing']['pie_grid_s']:.1f} s), TRF {blind['timing']['trf_total_s']:.1f} s")
    print(f"  chi2_H0 = {blind['chi2_h0']:.4f}  ({blind['h0_best']['label']})")
    print(f"  chi2_H1 = {blind['chi2_h1']:.4f}  ({blind['h1_best']['label']})")
    print(f"  T       = {blind['delta_chi2_lrt']:.4f}")
    if prod is not None:
        print(f"\nPRODUCCION (verdad): 2 TRF, {prod.get('wall_s', float('nan')):.1f} s")
        print(f"  chi2_H0 = {prod.get('chi2_h0', float('nan')):.4f}")
        print(f"  chi2_H1 = {prod.get('chi2_h1', float('nan')):.4f}")
        print(f"  T       = {prod.get('delta_chi2_lrt', float('nan')):.4f}")
        print(f"\nciega - produccion:  dchi2_H0 = {blind['chi2_h0'] - prod['chi2_h0']:+.4f}   "
              f"dchi2_H1 = {blind['chi2_h1'] - prod['chi2_h1']:+.4f}   "
              f"dT = {blind['delta_chi2_lrt'] - prod['delta_chi2_lrt']:+.4f}")
    print("=" * 78)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config congelada de produccion (LRT_TWO_FIT_V2.json)")
    ap.add_argument("--h5", required=True, help="Event_<row>.h5 materializado por la produccion")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-production", action="store_true", help="no correr la politica de produccion")
    ap.add_argument("--k-h0", type=int, default=3, help="arranques H0 desde la grilla")
    ap.add_argument("--n-t0", type=int, default=4)
    ap.add_argument("--u0-min", type=float, default=1e-3)
    ap.add_argument("--u0-max", type=float, default=3.0)
    ap.add_argument("--n-u0", type=int, default=14)
    ap.add_argument("--te-min", type=float, default=0.5)
    ap.add_argument("--te-max", type=float, default=3000.0)
    ap.add_argument("--n-te", type=int, default=28)
    ap.add_argument("--rhos", type=float, nargs="+", default=[1e-4, 3e-3, 3e-2, 0.3])
    ap.add_argument("--pie-min", type=float, default=0.01)
    ap.add_argument("--pie-max", type=float, default=30.0)
    ap.add_argument("--n-pie-r", type=int, default=14)
    ap.add_argument("--n-pie-ang", type=int, default=12)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    missing = [n for n in ("ROMAN_RUBIN_DIR", "ULENSING_DEGENERATE_MODELS_ROOT", "PARALLAX_LSST_BASE",
                           "OUTPUT_ROOT", "RUBIN_SIM_DATA_DIR") if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"Faltan variables de entorno de produccion: {missing}")

    engine = Path(os.environ["PARALLAX_LSST_BASE"]) / "lsstmonts_catalog_sedighe" / "lrt_engine"
    sys.path.insert(0, os.environ["ROMAN_RUBIN_DIR"])
    sys.path.insert(0, str(engine))
    os.environ["LRT_CONFIG"] = str(Path(args.config).expanduser().resolve())
    os.environ["HIDDEN_PARALLAX_TRF_COORDS"] = "physical"
    os.environ["HIDDEN_PARALLAX_TRF_X_SCALE"] = "jac"
    os.environ["HIDDEN_PARALLAX_T0_MARGIN_FACTOR"] = "0"

    from astropy.utils import iers
    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = "warn"

    import fit_core as core
    import fit_lc
    from load_new_event import load_new_case
    from run_one_fit_full import run_one_fit_full
    from lrt_fit_policy import run_lrt_fit_policy

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_new_case(str(args.h5), core)
    tag = f"Event_{meta['row']}"
    print(f"[load] {args.h5}: row={meta['row']}, generado con {meta['generating_model']}, "
          f"puntos Rubin={len(rubin_points(meta))}, bounds={core.BOUNDS_PROFILE}")

    prod = None
    if not args.no_production:
        w0 = time.time()
        prod = run_lrt_fit_policy(meta, core, fit_lc)
        prod["wall_s"] = time.time() - w0

    blind = run_blind_policy(meta, core, fit_lc, run_one_fit_full, args)
    summarize(meta, blind, prod)
    paths = make_plots(meta, blind, prod, out_dir, tag, ephemerides=core.EPHEMERIDES)

    record = {"h5": str(args.h5), "row": meta["row"], "truth": meta.get("truth"),
              "blind": {k: v for k, v in blind.items() if k not in ("h0_grid_chi2", "pie_grid")},
              "production": None if prod is None else {
                  k: prod.get(k) for k in ("chi2_h0", "chi2_h1", "delta_chi2_lrt", "final_nesting_ok", "wall_s")},
              "plots": [str(p) for p in paths]}
    jpath = out_dir / f"{tag}_blind_policy.json"
    jpath.write_text(json.dumps(to_jsonable(record), indent=1))
    np.savez_compressed(out_dir / f"{tag}_grids.npz", h0_grid_chi2=blind["h0_grid_chi2"],
                        pie_grid_u0pos=blind["pie_grid"][1], pie_grid_u0neg=blind["pie_grid"][-1])
    print("guardado:", jpath)
    for p in paths:
        print("grafico:", p)


if __name__ == "__main__":
    main()
