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
    3. TRF H0 desde el mejor punto de cada capa de rho de la grilla y los
       K mejores puntos distintos en (t0, log tE, log rho) (coordenadas
       log_te_rho, como H0 de produccion);
    4. grilla de piE para H1 alrededor del mejor H0, para u0 > 0 y u0 < 0;
    5. TRF H1 desde: cada H0 final distinto con piE = 0 (anidado) y el mejor
       punto de la grilla de piE de cada signo de u0;
    6. TRF H0 "proyectado" (piE = 0) desde cada H1 final distinto.
  Esos pasos son la etapa S1. Etapas que se agregan para medir si valen
  su costo (el resumen da chi2_H0, chi2_H1, T y tiempo acumulados por etapa):
    S2: --s2-extra arranques H1 mas por signo de u0 desde la grilla de piE;
    S3: perfil de piE: TRF con piE fijo (bounds de ancho 2e-6) en una red
        polar (--s3-radii x --s3-angles, ambos signos de u0) y TRF libres
        desde los --s3-top mejores por signo.
  En S2 se agrega un H0 proyectado si mejora el H1; en S3, un H0 proyectado
  desde cada H1 libre final distinto. S2 esta apagada por defecto.
  Con --s3-skip-above X, S3 se saltea si T antes de S3 supera X.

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
        --h5 <RUN_DIR>/h5/Event_<row>.h5 [mas H5 ...] \
        --out-dir <carpeta de salida> [--no-plots] [--summary-csv resumen.csv]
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


def t0_candidates(meta, n_max=4, min_sep_days=1.0, n_total=8, z_min=3.0):
    """
    t0 candidatos desde los datos:
      * los n_max puntos con mayor abrillantamiento significativo respecto de
        la mediana de su banda (separados por mas de min_sep_days);
      * el centroide de los puntos con z > z_min, pesado por z;
      * los puntos medios entre candidatos vecinos (el pico puede caer entre
        observaciones).
    Hasta n_total candidatos.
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
    extra = []
    sig = [(zz, t) for zz, t in scored if zz > z_min]
    if sig:
        w = np.array([zz for zz, _ in sig])
        tt = np.array([t for _, t in sig])
        extra.append(float(np.sum(w * tt) / np.sum(w)))
    srt = sorted(chosen)
    extra += [0.5 * (a + b) for a, b in zip(srt[:-1], srt[1:])]
    for t in extra:
        if len(chosen) >= n_total:
            break
        if all(abs(t - c) > min_sep_days for c in chosen):
            chosen.append(t)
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


def h0_grid_starts(chi2, t0s, u0s, tEs, rhos, k, min_dlog=0.3, min_dt0=1.0):
    """
    Arranques H0 desde la grilla:
      * el mejor punto de cada capa de rho (siempre hay arranques con rho chico);
      * los k mejores puntos restantes que no son vecinos de los ya elegidos en
        (t0, log tE, log rho). u0 no entra en la distancia: con u0 << rho la
        curva no depende de u0 (lente dentro de la fuente).
    """
    def cand(a, b, c, d, origin):
        return dict(t0=float(t0s[a]), u0=float(u0s[b]), tE=float(tEs[c]), rho=float(rhos[d]),
                    chi2=float(chi2[a, b, c, d]), origin=origin)

    picked = []
    for d in range(len(rhos)):
        sub = np.where(np.isfinite(chi2[:, :, :, d]), chi2[:, :, :, d], np.inf)
        if np.isfinite(sub).any():
            a, b, c = np.unravel_index(int(np.argmin(sub)), sub.shape)
            picked.append(cand(a, b, c, d, f"rho_layer_{d}"))

    def close(x, q):
        return (abs(x["t0"] - q["t0"]) < min_dt0 and abs(np.log10(x["tE"] / q["tE"])) < min_dlog
                and abs(np.log10(x["rho"] / q["rho"])) < min_dlog)

    n_extra = 0
    for flat in np.argsort(chi2, axis=None):
        if n_extra >= k or not np.isfinite(chi2.flat[flat]):
            break
        x = cand(*np.unravel_index(flat, chi2.shape), "top")
        if not any(close(x, q) for q in picked):
            picked.append(x)
            n_extra += 1
    return picked


def distinct_finals(fits, keys=("t0", "u0", "tE", "rho")):
    """Ajustes con parametros finales distintos (t0 a 0.5 d, |u0| a 0.01, log tE y log rho a 0.05)."""
    out, seen = [], set()
    for f in sorted(fits, key=lambda f: f["chi2"]):
        if not np.isfinite(f["chi2"]):
            continue
        key = (round(f["t0"] / 0.5), round(f["u0"] / 0.01), round(np.log10(max(f["tE"], 1e-9)) / 0.05),
               round(np.log10(max(f["rho"], 1e-12)) / 0.05))
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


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
    def trf(hyp, initial, label, coords, stage, core_use=None):
        w0 = time.time()
        h1_like = hyp in ("H1", "H1fix")
        try:
            rec = run_one_fit_full(core_use or core, fit_lc, meta_blind, "H1" if h1_like else "H0",
                                   dict(initial), label, coordinate_mode=coords)
            out = {"label": label, "hypothesis": hyp, "stage": stage, "coords": coords,
                   "initial": dict(initial), "chi2": float(rec["chi2"]), "t0": rec["t0"], "u0": rec["u0"],
                   "tE": rec["tE"], "rho": rec["rho"], "piEN": rec.get("piEN"), "piEE": rec.get("piEE"),
                   "nfev": rec.get("optimizer_nfev"), "status": "success"}
        except Exception as exc:
            out = {"label": label, "hypothesis": hyp, "stage": stage, "coords": coords,
                   "initial": dict(initial), "chi2": np.inf, "status": f"error: {type(exc).__name__}: {exc}"}
        out["wall_s"] = time.time() - w0
        log.append(out)
        if hyp != "H1fix":
            print(f"[TRF {stage}] {label:30s} {hyp} chi2={out['chi2']:.4f}  ({out['wall_s']:.1f} s)  "
                  f"{out['status']}", flush=True)
        return out
    return trf


class CoreView:
    """core con apply_bounds_profile reemplazado; el resto de los atributos se lee de core."""

    def __init__(self, core, apply_bounds_profile):
        self.__dict__["_core"] = core
        self.__dict__["apply_bounds_profile"] = apply_bounds_profile

    def __getattr__(self, name):
        return getattr(self.__dict__["_core"], name)


def fixed_pie_core(core, piEN, piEE, eps=1e-6):
    """
    Vista de core con los bounds de produccion salvo piEN/piEE, que quedan
    fijos (intervalo de ancho 2*eps). El ajuste sigue siendo
    fit_lc.fit_rubin_roman via run_one_fit_full; lrt_engine no se modifica.
    """
    def apply_bounds_profile(bounds, *, h1, profile):
        out = core.apply_bounds_profile(bounds, h1=h1, profile=profile)
        if h1:
            out["piEN"] = [piEN - eps, piEN + eps]
            out["piEE"] = [piEE - eps, piEE + eps]
        return out

    return CoreView(core, apply_bounds_profile)


def bounded_rho_core(core, rho_max):
    """
    Vista de core con los bounds de produccion salvo el maximo de rho
    (H0 y H1). Se usa para la politica ciega y para la corrida de produccion
    con la que se compara, asi ambas tienen el mismo espacio de hipotesis.
    lrt_engine y la config de produccion no se modifican.
    """
    def apply_bounds_profile(bounds, *, h1, profile):
        out = core.apply_bounds_profile(bounds, h1=h1, profile=profile)
        lo, hi = out["rho"]
        out["rho"] = [lo, min(hi, rho_max)]
        return out

    return CoreView(core, apply_bounds_profile)


def distinct_pie_points(rows, k, skip=0):
    """Los k mejores puntos (piEN, piEE, chi2) separados entre si, salteando los 'skip' primeros."""
    order = np.argsort(rows[:, 2])
    picked = []
    for j in order:
        if not np.isfinite(rows[j, 2]):
            break
        a = rows[j, :2]
        if all(np.hypot(*(a - rows[q, :2])) > 0.5 * max(np.hypot(*a), np.hypot(*rows[q, :2]), 0.02)
               for q in picked):
            picked.append(j)
        if len(picked) >= k + skip:
            break
    return [rows[j] for j in picked[skip:]]


def best_of(fits, hyp, stages):
    c = [f for f in fits if f["hypothesis"] == hyp and f["stage"] in stages and np.isfinite(f["chi2"])]
    return min(c, key=lambda f: f["chi2"]) if c else None


STAGES = ("S1", "S2", "S3")


def run_blind_policy(meta, core, fit_lc, run_one_fit_full, args):
    timing = {}
    fits = []

    # 1. t0 candidatos desde los datos
    t0s, top_scores = t0_candidates(meta, n_max=args.n_t0, n_total=args.n_t0_total)
    print("[blind] t0 candidatos:", [round(t, 3) for t in t0s])

    # 2. grilla H0
    u0s = np.logspace(np.log10(args.u0_min), np.log10(args.u0_max), args.n_u0)
    tEs = np.logspace(np.log10(args.te_min), np.log10(args.te_max), args.n_te)
    rhos = np.array(args.rhos, dtype=float)
    if args.rho_max is not None:
        # capas por debajo del maximo y una capa en el maximo (si no esta)
        rhos = rhos[rhos <= args.rho_max]
        if len(rhos) == 0 or rhos.max() < args.rho_max:
            rhos = np.append(rhos, args.rho_max)
    print("[blind] capas de rho en la grilla:", rhos.tolist())
    model_h0 = build_eval_model(meta, parallax=False, t0_ref=t0s[0], ephemerides=core.EPHEMERIDES)
    w0 = time.time()
    grid0 = h0_grid(model_h0, t0s, u0s, tEs, rhos)
    timing["h0_grid_s"] = time.time() - w0
    timing["h0_grid_n"] = int(grid0.size)
    print(f"[blind] grilla H0: {grid0.size} puntos en {timing['h0_grid_s']:.1f} s, "
          f"chi2_min={np.nanmin(grid0):.3f}")

    starts = h0_grid_starts(grid0, t0s, u0s, tEs, rhos, args.k_h0)
    s_best = min(starts, key=lambda s: s["chi2"])

    # El evento "ciego": la referencia de paralaje y el centro de los bounds
    # angostos (que luego se reemplazan por los de produccion) salen de los datos.
    meta_blind = dict(meta)
    meta_blind["true_params"] = {"t0": s_best["t0"], "u0": s_best["u0"], "tE": s_best["tE"],
                                 "rho": s_best["rho"], "piEN": 0.0, "piEE": 0.0}
    trf = make_trf(core, fit_lc, run_one_fit_full, meta_blind, fits)
    p4 = ("t0", "u0", "tE", "rho")
    p6 = p4 + ("piEN", "piEE")

    # ---------------- S1: politica base ----------------
    # 3. TRF H0 desde la grilla
    for j, s in enumerate(starts):
        trf("H0", {k: s[k] for k in p4}, f"H0_grid_{j}", "log_te_rho", "S1")
    h0_best = best_of(fits, "H0", ("S1",))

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

    # 5. TRF H1: anidado desde cada H0 final distinto (el mejor primero) y
    #    desde la grilla de piE alrededor del mejor H0
    base = {"t0": h0_best["t0"], "tE": h0_best["tE"], "rho": h0_best["rho"]}
    s1_h0 = [f for f in fits if f["hypothesis"] == "H0" and f["stage"] == "S1"]
    for j, f0 in enumerate(distinct_finals(s1_h0)):
        trf("H1", {"t0": f0["t0"], "u0": abs(f0["u0"]), "tE": f0["tE"], "rho": f0["rho"], "piEN": 0.0, "piEE": 0.0},
            "H1_embedded_H0" if j == 0 else f"H1_embedded_H0_{j}", "physical", "S1")
    for sign in (+1, -1):
        for pt in distinct_pie_points(gridp[sign], 1):
            trf("H1", {**base, "u0": sign * abs(h0_best["u0"]), "piEN": float(pt[0]), "piEE": float(pt[1])},
                f"H1_pie_grid_u0{'+' if sign > 0 else '-'}_0", "physical", "S1")

    # 6. H0 proyectado desde cada H1 final distinto
    h1_best = best_of(fits, "H1", ("S1",))
    s1_h1 = [f for f in fits if f["hypothesis"] == "H1" and f["stage"] == "S1"]
    for j, f1 in enumerate(distinct_finals(s1_h1)):
        trf("H0", {k: f1[k] for k in p4}, f"H0_projected_S1_{j}", "log_te_rho", "S1")

    # ---------------- S2: mas arranques desde la grilla de piE ----------------
    if args.s2_extra > 0:
        for sign in (+1, -1):
            for j, pt in enumerate(distinct_pie_points(gridp[sign], args.s2_extra, skip=1), start=1):
                trf("H1", {**base, "u0": sign * abs(h0_best["u0"]), "piEN": float(pt[0]), "piEE": float(pt[1])},
                    f"H1_pie_grid_u0{'+' if sign > 0 else '-'}_{j}", "physical", "S2")
        h1_new = best_of(fits, "H1", ("S1", "S2"))
        if h1_new["chi2"] < h1_best["chi2"] - 1e-6:
            trf("H0", {k: h1_new[k] for k in p4}, "H0_projected_S2", "log_te_rho", "S2")

    # ---------------- S3: perfil de piE (TRF con piE fijo) ----------------
    prof = []
    b0, b1 = best_of(fits, "H0", ("S1", "S2")), best_of(fits, "H1", ("S1", "S2"))
    t_before_s3 = b0["chi2"] - b1["chi2"]
    s3_skipped = bool(args.s3_skip_above is not None and t_before_s3 > args.s3_skip_above)
    if s3_skipped:
        print(f"[blind] S3 salteada: T antes de S3 = {t_before_s3:.3f} > {args.s3_skip_above}")
    if args.s3_radii and not s3_skipped:
        w3 = time.time()
        h0b = best_of(fits, "H0", ("S1", "S2"))
        for sign in (+1, -1):
            for r in args.s3_radii:
                for ang in np.linspace(0.0, 2 * np.pi, args.s3_angles, endpoint=False):
                    piEN, piEE = r * np.cos(ang), r * np.sin(ang)
                    f = trf("H1fix", {"t0": h0b["t0"], "u0": sign * abs(h0b["u0"]), "tE": h0b["tE"],
                                      "rho": h0b["rho"], "piEN": piEN, "piEE": piEE},
                            f"H1fix_u0{'+' if sign > 0 else '-'}_r{r:g}_a{ang:.2f}", "physical", "S3",
                            core_use=fixed_pie_core(core, piEN, piEE))
                    prof.append((sign, piEN, piEE, f["chi2"], f))
        timing["s3_profile_s"] = time.time() - w3
        print(f"[blind] perfil piE: {len(prof)} TRF con piE fijo en {timing['s3_profile_s']:.1f} s")
        for sign in (+1, -1):
            rows = np.array([(q[1], q[2], q[3]) for q in prof if q[0] == sign])
            fby = {(q[1], q[2]): q[4] for q in prof if q[0] == sign}
            for j, pt in enumerate(distinct_pie_points(rows, args.s3_top)):
                f0 = fby[(pt[0], pt[1])]
                trf("H1", {k: f0[k] for k in p6}, f"H1_from_profile_u0{'+' if sign > 0 else '-'}_{j}",
                    "physical", "S3")
        s3_h1 = [f for f in fits if f["hypothesis"] == "H1" and f["stage"] == "S3"]
        for j, f1 in enumerate(distinct_finals(s3_h1)):
            trf("H0", {k: f1[k] for k in p4}, f"H0_projected_S3_{j}", "log_te_rho", "S3")

    # ---------------- resumen acumulado por etapa ----------------
    by_stage = {}
    for i, s in enumerate(STAGES):
        st = STAGES[: i + 1]
        b0, b1 = best_of(fits, "H0", st), best_of(fits, "H1", st)
        trf_s = sum(f["wall_s"] for f in fits if f["stage"] in st)
        by_stage[s] = {"chi2_h0": b0["chi2"], "chi2_h1": b1["chi2"], "T": b0["chi2"] - b1["chi2"],
                       "h0_label": b0["label"], "h1_label": b1["label"],
                       "n_trf": sum(1 for f in fits if f["stage"] in st),
                       "time_s": timing["h0_grid_s"] + timing["pie_grid_s"] + trf_s}

    h0_best, h1_best = best_of(fits, "H0", STAGES), best_of(fits, "H1", STAGES)
    return {
        "t0_candidates": t0s,
        "top_point_scores": top_scores,
        "grid_axes": {"t0": list(map(float, t0s)), "u0": u0s.tolist(), "tE": tEs.tolist(),
                      "rho": rhos.tolist(), "pie_radii": radii.tolist(), "n_pie_angles": args.n_pie_ang},
        "h0_grid_chi2": grid0,
        "pie_grid": gridp,
        "pie_profile": np.array([(q[0], q[1], q[2], q[3]) for q in prof]) if prof else np.empty((0, 4)),
        "h0_grid_starts": starts,
        "t0_ref_parallax": t0_ref,
        "fits": fits,
        "h0_best": h0_best,
        "h1_best": h1_best,
        "chi2_h0": h0_best["chi2"],
        "chi2_h1": h1_best["chi2"],
        "delta_chi2_lrt": h0_best["chi2"] - h1_best["chi2"],
        "by_stage": by_stage,
        "t_before_s3": t_before_s3,
        "s3_skipped": s3_skipped,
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

    # ---------- 2b. perfil de piE (S3: TRF con piE fijo) ----------
    pr = blind.get("pie_profile")
    if pr is not None and len(pr):
        h1min = blind["chi2_h1"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
        vals = pr[:, 3] - h1min + 1
        ok = np.isfinite(vals)
        vmax = max(10, np.nanmax(vals[ok])) if ok.any() else 10
        for ax, sign in zip(axes, (1, -1)):
            q = pr[(pr[:, 0] == sign) & ok]
            sc = ax.scatter(q[:, 2], q[:, 1], c=q[:, 3] - h1min + 1, norm=LogNorm(1, vmax), cmap="viridis",
                            s=60, marker="D", edgecolors="k")
            for f in blind["fits"]:
                if f["hypothesis"] == "H1" and f["stage"] == "S3" and f["status"] == "success":
                    if np.sign(f["initial"]["u0"]) != sign:
                        continue
                    ax.annotate("", (f["piEE"], f["piEN"]), (f["initial"]["piEE"], f["initial"]["piEN"]),
                                arrowprops=dict(arrowstyle="->", color="orange"))
                    ax.plot(f["piEE"], f["piEN"], "o", mfc="none", mec="orange", ms=10, mew=2)
            if prod is not None and prod.get("final_h1") and np.sign(prod["final_h1"]["u0"]) == sign:
                ax.plot(prod["final_h1"]["piEE"], prod["final_h1"]["piEN"], "s", mfc="none", mec="red", ms=11,
                        mew=2, label=f"H1 produccion $\\chi^2$={prod['chi2_h1']:.1f}")
            if truth.get("piEN") is not None and np.sign(truth["u0"]) == sign:
                ax.plot(truth["piEE"], truth["piEN"], "*", color="magenta", ms=14, label="verdad (solo referencia)")
            ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
            ax.set_xlabel(r"$\pi_{E,E}$"); ax.set_title(f"arranque u0 {'> 0' if sign > 0 else '< 0'}")
            ax.legend(fontsize=8, loc="lower left")
        axes[0].set_ylabel(r"$\pi_{E,N}$")
        fig.colorbar(sc, ax=axes, label=r"$\chi^2(\pi_E\ \mathrm{fijo})-\chi^2_{H1,\min}+1$")
        fig.suptitle(f"{tag}: perfil de $\\pi_E$ (rombos: TRF con $\\pi_E$ fijo; circulos: TRF libres desde los mejores)")
        p = out_dir / f"{tag}_pie_profile.png"; fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
        paths.append(p)

    # ---------- 3. chi2 de todos los ajustes ----------
    rows = [(f"{f['stage']} {f['label']}", f["chi2"], "C0" if f["hypothesis"] == "H0" else "C1")
            for f in blind["fits"] if f["hypothesis"] in ("H0", "H1")]
    if prod is not None:
        rows += [("H0 produccion (verdad)", prod.get("chi2_h0", np.nan), "red"),
                 ("H1 produccion (verdad)", prod.get("chi2_h1", np.nan), "darkred")]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.5))
    vals = np.array([r[1] for r in rows], dtype=float)
    ref = np.nanmin(vals[np.isfinite(vals)])
    ax.barh([r[0] for r in rows], vals - ref + 1e-3, color=[r[2] for r in rows])
    ax.set_xscale("log"); ax.set_xlabel(r"$\chi^2-\chi^2_{\min}$ (+1e-3)")
    txt = "ciega: " + "  ".join(f"T({s})={v['T']:.2f}" for s, v in blind["by_stage"].items())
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
          f"({blind['timing']['pie_grid_s']:.1f} s)")
    if "s3_profile_s" in blind["timing"]:
        print(f"  perfil piE (S3): {blind['timing']['s3_profile_s']:.1f} s")
    print(f"  {'etapa':5s} {'nTRF':>4s} {'tiempo_s':>8s} {'chi2_H0':>11s} {'chi2_H1':>11s} {'T':>9s}  mejor H0 / mejor H1")
    for s, v in blind["by_stage"].items():
        print(f"  {s:5s} {v['n_trf']:4d} {v['time_s']:8.1f} {v['chi2_h0']:11.4f} {v['chi2_h1']:11.4f} "
              f"{v['T']:9.4f}  {v['h0_label']} / {v['h1_label']}")
    if prod is not None:
        print(f"\nPRODUCCION (verdad): 2 TRF, {prod.get('wall_s', float('nan')):.1f} s")
        print(f"  chi2_H0 = {prod.get('chi2_h0', float('nan')):.4f}")
        print(f"  chi2_H1 = {prod.get('chi2_h1', float('nan')):.4f}")
        print(f"  T       = {prod.get('delta_chi2_lrt', float('nan')):.4f}")
        print("\nciega - produccion:")
        for s, v in blind["by_stage"].items():
            print(f"  {s}: dchi2_H0 = {v['chi2_h0'] - prod['chi2_h0']:+.4f}   "
                  f"dchi2_H1 = {v['chi2_h1'] - prod['chi2_h1']:+.4f}   dT = {v['T'] - prod['delta_chi2_lrt']:+.4f}")
    print("=" * 78)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="config congelada de produccion (LRT_TWO_FIT_V2.json)")
    ap.add_argument("--h5", required=True, nargs="+", help="uno o mas Event_<row>.h5 materializados")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-production", action="store_true", help="no correr la politica de produccion")
    ap.add_argument("--k-h0", type=int, default=3,
                    help="arranques H0 de la grilla ademas del mejor de cada capa de rho")
    ap.add_argument("--n-t0", type=int, default=4, help="t0 candidatos desde los puntos mas significativos")
    ap.add_argument("--n-t0-total", type=int, default=8, help="t0 candidatos en total (con centroide y puntos medios)")
    ap.add_argument("--u0-min", type=float, default=1e-3)
    ap.add_argument("--u0-max", type=float, default=3.0)
    ap.add_argument("--n-u0", type=int, default=10)
    ap.add_argument("--te-min", type=float, default=0.5)
    ap.add_argument("--te-max", type=float, default=3000.0)
    ap.add_argument("--n-te", type=int, default=20)
    ap.add_argument("--rhos", type=float, nargs="+", default=[1e-4, 3e-3, 3e-2, 0.3])
    ap.add_argument("--pie-min", type=float, default=0.01)
    ap.add_argument("--pie-max", type=float, default=30.0)
    ap.add_argument("--n-pie-r", type=int, default=14)
    ap.add_argument("--n-pie-ang", type=int, default=12)
    ap.add_argument("--s2-extra", type=int, default=0,
                    help="S2: arranques H1 extra por signo desde la grilla de piE (0 = sin S2)")
    ap.add_argument("--s3-radii", type=float, nargs="*", default=[0.1, 0.3, 1.0, 3.0],
                    help="S3: radios |piE| del perfil con piE fijo (vacio = sin S3)")
    ap.add_argument("--s3-angles", type=int, default=8)
    ap.add_argument("--s3-top", type=int, default=2, help="S3: TRF libres por signo desde el perfil")
    ap.add_argument("--s3-skip-above", type=float, default=None,
                    help="saltear S3 si T (mejor H0 - mejor H1) antes de S3 supera este valor; "
                         "la regla depende solo de los datos y se aplica igual a eventos H0 y H1")
    ap.add_argument("--rho-max", type=float, default=None,
                    help="maximo de rho en H0 y H1 (politica ciega y produccion); por defecto el de produccion")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--summary-csv", default=None, help="agrega una fila por evento a este CSV")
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

    if args.rho_max is not None:
        core = bounded_rho_core(core, args.rho_max)
    probe = core.apply_bounds_profile({}, h1=True, profile=core.BOUNDS_PROFILE)
    print(f"[bounds] {core.BOUNDS_PROFILE}: rho={probe['rho']} u0={probe['u0']} tE={probe['tE']} "
          f"piEN={probe.get('piEN')} piEE={probe.get('piEE')}", flush=True)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for h5 in args.h5:
        try:
            run_event(h5, args, out_dir, core, fit_lc, load_new_case, run_one_fit_full, run_lrt_fit_policy)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"[ERROR] {h5}: {type(exc).__name__}: {exc}", flush=True)


def run_event(h5, args, out_dir, core, fit_lc, load_new_case, run_one_fit_full, run_lrt_fit_policy):
    meta = load_new_case(str(h5), core)
    tag = f"Event_{meta['row']}"
    print(f"\n[load] {h5}: row={meta['row']}, generado con {meta['generating_model']}, "
          f"puntos Rubin={len(rubin_points(meta))}, bounds={core.BOUNDS_PROFILE}", flush=True)

    prod = None
    if not args.no_production:
        w0 = time.time()
        prod = run_lrt_fit_policy(meta, core, fit_lc)
        prod["wall_s"] = time.time() - w0

    blind = run_blind_policy(meta, core, fit_lc, run_one_fit_full, args)
    summarize(meta, blind, prod)
    paths = [] if args.no_plots else make_plots(meta, blind, prod, out_dir, tag, ephemerides=core.EPHEMERIDES)

    record = {"h5": str(h5), "row": meta["row"], "generating_model": meta["generating_model"],
              "rho_max": args.rho_max,
              "truth": meta.get("truth"),
              "blind": {k: v for k, v in blind.items() if k not in ("h0_grid_chi2", "pie_grid", "pie_profile")},
              "production": None if prod is None else {
                  k: prod.get(k) for k in ("chi2_h0", "chi2_h1", "delta_chi2_lrt", "final_nesting_ok", "wall_s",
                                           "final_h0", "final_h1")},
              "plots": [str(p) for p in paths]}
    jpath = out_dir / f"{tag}_blind_policy.json"
    jpath.write_text(json.dumps(to_jsonable(record), indent=1))
    np.savez_compressed(out_dir / f"{tag}_grids.npz", h0_grid_chi2=blind["h0_grid_chi2"],
                        pie_grid_u0pos=blind["pie_grid"][1], pie_grid_u0neg=blind["pie_grid"][-1],
                        pie_profile=blind["pie_profile"])
    print("guardado:", jpath)
    for p in paths:
        print("grafico:", p)

    if args.summary_csv:
        import csv
        row = {"row": meta["row"], "generating_model": meta["generating_model"],
               "rho_max": args.rho_max, "s3_skip_above": args.s3_skip_above,
               "s3_skipped": blind["s3_skipped"], "n_rubin": len(rubin_points(meta)),
               "grid_s": blind["timing"]["h0_grid_s"] + blind["timing"]["pie_grid_s"]}
        if prod is not None:
            row.update(prod_chi2_h0=prod.get("chi2_h0"), prod_chi2_h1=prod.get("chi2_h1"),
                       prod_T=prod.get("delta_chi2_lrt"), prod_s=prod.get("wall_s"))
        for s, v in blind["by_stage"].items():
            row.update({f"{s}_chi2_h0": v["chi2_h0"], f"{s}_chi2_h1": v["chi2_h1"], f"{s}_T": v["T"],
                        f"{s}_n_trf": v["n_trf"], f"{s}_time_s": v["time_s"]})
        cpath = Path(args.summary_csv).expanduser()
        new = not cpath.exists()
        with cpath.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

if __name__ == "__main__":
    main()
