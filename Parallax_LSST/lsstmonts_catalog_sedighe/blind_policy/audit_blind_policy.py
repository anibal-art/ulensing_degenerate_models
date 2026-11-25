#!/usr/bin/env python3
"""
Auditoria de la politica de ajuste ciega a partir de salidas ya existentes.
No ajusta nada: solo lee los summary_all.csv y los Event_<row>_blind_policy.json.

Parte A (historia): para cada carpeta de resultados, resume la version de la
politica que se probo ahi: eventos, ajustes locales (TRF) por evento, tiempo,
cuantiles del nulo, detecciones a c de referencia y comparacion con la
politica anclada en la verdad (produccion).

Parte B (justificacion del numero de TRF): en una carpeta con JSON por evento
(el piloto), agrupa los ajustes en familias de arranque (hipotesis | etapa |
etiqueta sin numeros) y mide para cada familia:
  - n_trf medio por evento y costo (si el JSON guarda tiempos o nfev);
  - en cuantos eventos alcanza el minimo de su hipotesis (empate < tol);
  - en cuantos es la UNICA familia que lo alcanza (indispensable);
  - que pasa al quitarla: cambio de T, cambio de cuantiles del nulo
    (eventos H0) y decisiones que cambian para varios umbrales c.
La regla de salteo del perfil (T de la primera parte > skip) se emula.

Limitacion: quitar una familia de los ajustes ya hechos no rehace los ajustes
que dependen de ella (p. ej. H1 arrancado desde un minimo H0). El resultado
mide que familias entregan los minimos; una familia que nunca es indispensable
es redundante en primer orden.

Uso:
  python audit_blind_policy.py --root "$B" --pilot out_pilot500_v5 --out-dir "$B/audit"
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

Q = [0.5, 0.9, 0.95, 0.99]
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
COST_KEYS = ("time_s", "wall_s", "elapsed_s", "nfev")


# ------------------------------------------------------------------ parte A
def final_from_csv(d, skip):
    """Columnas finales de la politica: ultima etapa disponible, con salteo."""
    stages = [s for s in ("S1", "S2", "S3") if f"{s}_T" in d]
    if not stages:
        return None
    last = stages[-1]
    out = pd.DataFrame(index=d.index)
    use_skip = "S1_T" in d and last != "S1" and skip is not None
    sk = (d["S1_T"] > skip) if use_skip else pd.Series(False, index=d.index)
    for k in ("chi2_h0", "chi2_h1", "T", "n_trf", "time_s"):
        if f"{last}_{k}" in d:
            # columnas S* acumulativas: la ultima etapa ya incluye a las anteriores
            out[k] = np.where(sk, d.get(f"S1_{k}"), d[f"{last}_{k}"])
    out["skipped"] = sk
    out["last_stage"] = last
    return out


def part_a(root, skip, c_list, out_dir):
    rows = []
    for csv in sorted(root.glob("out*/summary_all.csv")):
        d = pd.read_csv(csv)
        if "row" in d:
            d = d.drop_duplicates("row", keep="last").reset_index(drop=True)
        f = final_from_csv(d, skip)
        rec = {"dir": csv.parent.name, "n": len(d)}
        gm = d["generating_model"] if "generating_model" in d else pd.Series("?", index=d.index)
        h0, h1 = gm == "H0", gm == "H1"
        rec["n_H0"], rec["n_H1"] = int(h0.sum()), int(h1.sum())
        if f is None:
            rows.append(rec)
            continue
        rec["stage_cols"] = f["last_stage"].iloc[0]
        rec["profile_skipped_H1"] = int(f.loc[h1, "skipped"].sum())
        for lab, m in (("H0", h0), ("H1", h1)):
            if m.sum() == 0:
                continue
            if "n_trf" in f:
                rec[f"n_trf_med_{lab}"] = float(np.median(f.loc[m, "n_trf"]))
                rec[f"n_trf_mean_{lab}"] = float(np.mean(f.loc[m, "n_trf"]))
            if "time_s" in f:
                tot = f.loc[m, "time_s"] + (d.loc[m, "grid_s"] if "grid_s" in d else 0)
                rec[f"time_med_{lab}"] = float(np.median(tot))
            for hyp in ("h0", "h1"):
                if f"prod_chi2_{hyp}" in d and f"chi2_{hyp}" in f:
                    dd = f.loc[m, f"chi2_{hyp}"] - d.loc[m, f"prod_chi2_{hyp}"]
                    rec[f"{lab}_chi2{hyp}_better"] = int((dd < -0.01).sum())
                    rec[f"{lab}_chi2{hyp}_worse"] = int((dd > 0.01).sum())
                    rec[f"{lab}_chi2{hyp}_maxworse"] = float(dd.max())
        if h0.sum():
            qs = np.quantile(f.loc[h0, "T"], Q)
            for q, v in zip(Q, qs):
                rec[f"null_q{int(q*100)}"] = round(float(v), 2)
            rec["null_Tneg"] = int((f.loc[h0, "T"] < -1e-6).sum())
        if h1.sum():
            for c in c_list:
                rec[f"det_c{c:g}"] = int((f.loc[h1, "T"] > c).sum())
                if "prod_T" in d:
                    rec[f"det_prod_c{c:g}"] = int((d.loc[h1, "prod_T"] > c).sum())
        rows.append(rec)
    A = pd.DataFrame(rows)
    A.to_csv(out_dir / "A_history_by_dir.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print("\n=== A. Historia: una fila por carpeta de resultados ===")
        print(A.T.to_string())
    return A


# ------------------------------------------------------------------ parte B
def find_fits(obj):
    """Lista de ajustes: primera lista de dicts con 'hypothesis' y 'chi2'."""
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj) \
            and all("hypothesis" in x and "chi2" in x for x in obj[:5]):
        return obj
    if isinstance(obj, dict):
        if "fits" in obj:
            r = find_fits(obj["fits"])
            if r is not None:
                return r
        for v in obj.values():
            r = find_fits(v)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = find_fits(v)
            if r is not None:
                return r
    return None


def family(fit):
    lab = NUM.sub("#", str(fit.get("label", "")))
    return f"{fit['hypothesis']}|{fit.get('stage', '?')}|{lab}"


def load_pilot(pdir, csv_gm):
    recs, n_bad = [], 0
    for p in sorted(pdir.rglob("Event_*_blind_policy.json")):
        m = re.search(r"Event_(\d+)_blind_policy", p.name)
        row = int(m.group(1))
        try:
            fits = find_fits(json.loads(p.read_text()))
        except Exception:
            fits = None
        if not fits:
            n_bad += 1
            continue
        for i, f in enumerate(fits):
            if f.get("hypothesis") not in ("H0", "H1"):
                continue
            chi2 = f.get("chi2")
            ok = f.get("status", "success") == "success" and chi2 is not None and np.isfinite(chi2)
            cost = next((f[k] for k in COST_KEYS if k in f and f[k] is not None), np.nan)
            recs.append({"row": row, "gm": csv_gm.get(row, "?"), "i": i, "hyp": f["hypothesis"],
                         "stage": str(f.get("stage", "?")), "family": family(f),
                         "chi2": float(chi2) if ok else np.nan, "ok": ok, "cost": float(cost)})
    F = pd.DataFrame(recs)
    print(f"\n[B] {F.row.nunique() if len(F) else 0} eventos con ajustes; {n_bad} JSON sin lista de ajustes")
    return F


def apply_skip(F, skip, profile_stage):
    """Quita los ajustes del perfil en eventos con T(sin perfil) > skip."""
    if skip is None or profile_stage not in set(F.stage):
        return F
    pre = F[F.stage != profile_stage]
    T1, _ = T_table(pre)
    T1 = T1.rename("T_pre")
    F = F.merge(T1, left_on="row", right_index=True, how="left")
    keep = (F.stage != profile_stage) | ~(F.T_pre > skip)
    return F[keep].drop(columns="T_pre")


def qnt(x, q):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    return np.quantile(x, q) if len(x) else np.full(np.shape(q), np.nan)


def T_table(F):
    t = F.pivot_table(index="row", columns="hyp", values="chi2", aggfunc="min", dropna=False)
    t = t.reindex(columns=["H0", "H1"])
    return t["H0"] - t["H1"], t


def part_b(pdir, csv, skip, profile_stage, c_list, tol, out_dir):
    d = pd.read_csv(csv).drop_duplicates("row", keep="last")
    gm = dict(zip(d.row, d.generating_model))
    F = load_pilot(pdir, gm)
    if F.empty:
        print("[B] sin datos")
        return
    print("[B] etapas presentes:", sorted(F.stage.unique()))
    F = apply_skip(F, skip, profile_stage)
    T_full, t_full = T_table(F)
    gms = pd.Series(gm).reindex(T_full.index)
    h0r, h1r = gms[gms == "H0"].index, gms[gms == "H1"].index
    ev_n = F.row.nunique()

    # quien alcanza el minimo
    best = F.groupby(["row", "hyp"]).chi2.transform("min")
    F["is_best"] = F.chi2 <= best + tol
    fam_best = F[F.is_best].groupby(["row", "hyp"]).family.apply(lambda s: set(s))

    rows = []
    for fam, g in F.groupby("family"):
        hyp = g.hyp.iloc[0]
        rec = {"family": fam, "n_events_present": g.row.nunique(),
               "trf_per_event": len(g) / ev_n, "trf_total": len(g),
               "fail_frac": float((~g.ok).mean()),
               "cost_per_fit_med": float(np.nanmedian(g.cost)) if g.cost.notna().any() else np.nan}
        sets = fam_best.xs(hyp, level="hyp")
        rec["reaches_min"] = int(sum(fam in s for s in sets))
        rec["unique_min"] = int(sum(s == {fam} for s in sets))
        # quitar la familia
        Fm = F[F.family != fam]
        T_m, t_m = T_table(Fm)
        T_m = T_m.reindex(T_full.index)
        dT = T_m - T_full
        rec["dT_med_H1"] = float(np.nanmedian(dT.reindex(h1r)))
        rec["n_dT_gt1"] = int((dT.abs() > 1).sum())
        rec["n_hyp_lost"] = int(T_m.isna().sum())
        for c in c_list:
            a = T_full.reindex(h1r) > c
            b = T_m.reindex(h1r).fillna(-np.inf) > c
            rec[f"H1_flip_c{c:g}"] = int((a != b).sum())
        if len(h0r):
            q0 = qnt(T_full.reindex(h0r), Q)
            q1 = qnt(T_m.reindex(h0r), Q)
            rec["null_dq95"] = round(float(q1[2] - q0[2]), 3)
            rec["null_dq99"] = round(float(q1[3] - q0[3]), 3)
            rec["H0_chi2_worse_gt0.1"] = int(((t_m.reindex(h0r) - t_full.reindex(h0r)) > 0.1).any(axis=1).sum())
        rows.append(rec)
    B = pd.DataFrame(rows).sort_values(["unique_min", "reaches_min"], ascending=False)
    B.to_csv(out_dir / "B_families.csv", index=False)

    # nivel etapa (hipotesis | etapa)
    F["hs"] = F.hyp + "|" + F.stage
    S = []
    for hs, g in F.groupby("hs"):
        Fm = F[F.hs != hs]
        T_m, _ = T_table(Fm)
        T_m = T_m.reindex(T_full.index)
        rec = {"hyp|stage": hs, "trf_per_event": len(g) / ev_n,
               "events_where_run": g.row.nunique()}
        for c in c_list:
            rec[f"H1_flip_c{c:g}"] = int(((T_full.reindex(h1r) > c) != (T_m.reindex(h1r).fillna(-np.inf) > c)).sum())
        if len(h0r):
            rec["null_dq95"] = round(float(qnt(T_m.reindex(h0r), .95) - qnt(T_full.reindex(h0r), .95)), 3)
        S.append(rec)
    S = pd.DataFrame(S)
    S.to_csv(out_dir / "B_stages.csv", index=False)

    # curva de saturacion: numero de ajustes en orden de ejecucion
    sat = []
    for k in (1, 2, 3, 5, 8, 12, 16, 20, 30, 50, 75, 100, 1000):
        Fk = F[F.groupby("row").cumcount() < k]
        T_k, _ = T_table(Fk)
        T_k = T_k.reindex(T_full.index)
        rec = {"first_k_fits": k, "events_with_both_hyp": int(T_k.notna().sum())}
        for c in c_list:
            rec[f"H1_flip_c{c:g}"] = int(((T_full.reindex(h1r) > c) != (T_k.reindex(h1r).fillna(-np.inf) > c)).sum())
        rec["H0_events_T_off_gt0.5"] = int(((T_k.reindex(h0r) - T_full.reindex(h0r)).abs() > 0.5).sum())
        sat.append(rec)
    SAT = pd.DataFrame(sat)
    SAT.to_csv(out_dir / "B_saturation.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(f"\n=== B1. Familias de arranque (tol={tol}; perfil '{profile_stage}' salteado si T>{skip}) ===")
        print(B.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        print("\n=== B2. Quitar una etapa entera ===")
        print(S.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        print("\n=== B3. Saturacion: solo los primeros k ajustes en orden de ejecucion ===")
        print(SAT.to_string(index=False))
    print(f"\nH1: {len(h1r)} eventos, detecciones a c=" +
          ", ".join(f"{c:g}: {int((T_full.reindex(h1r) > c).sum())}" for c in c_list))
    print("H0: cuantiles del nulo", np.round(qnt(T_full.reindex(h0r), Q), 2).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="carpeta con los out_*/summary_all.csv")
    ap.add_argument("--pilot", default="out_pilot500_v5", help="carpeta (dentro de root) con los JSON por evento")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-above", type=float, default=20.0)
    ap.add_argument("--profile-stage", default="S3", help="etiqueta de etapa del perfil en pi_E")
    ap.add_argument("--c", type=float, nargs="+", default=[8, 10, 13.16, 15, 20])
    ap.add_argument("--tol", type=float, default=0.01)
    args = ap.parse_args()
    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    part_a(root, args.skip_above, args.c, out_dir)
    pdir = root / args.pilot
    part_b(pdir, pdir / "summary_all.csv", args.skip_above, args.profile_stage, args.c, args.tol, out_dir)
    print(f"\n[ok] tablas en {out_dir}")


if __name__ == "__main__":
    main()
