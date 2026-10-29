"""Ablacion offline de la red del perfil de piE (S3) usando los JSON ya calculados.

Uso: python s3_ablation.py CARPETA_JSON
Para cada red reducida (subconjunto de radios y angulos) recalcula que puntos
del perfil se habrian elegido (los s3_top=2 mejores distintos por signo, igual
que el script) y que TRF libres de S3 y H0 proyectados de S3 habrian existido.
Si el punto de partida de un TRF libre esta en la seleccion reducida, ese TRF
es identico al de la corrida completa; si no, se lo descarta (cota
conservadora: una red reducida podria elegir otro punto y encontrar algo
igual de bueno). Compara chi2_H0, chi2_H1 y T con S3 completo.
"""
import glob
import json
import re
import sys

import numpy as np

S3_TOP = 2
ANG8 = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
NETS = {
    "completa r{.1,.3,1,3} x 8": ((0.1, 0.3, 1.0, 3.0), ANG8),
    "r{.1,.3,1,3} x 4": ((0.1, 0.3, 1.0, 3.0), ANG8[::2]),
    "r{.3,1,3} x 8": ((0.3, 1.0, 3.0), ANG8),
    "r{.3,1} x 8": ((0.3, 1.0), ANG8),
    "r{.3,1,3} x 4": ((0.3, 1.0, 3.0), ANG8[::2]),
    "r{.3,1} x 4": ((0.3, 1.0), ANG8[::2]),
    "sin S3": ((), ()),
}


def distinct_pie_points(rows, k):
    order = np.argsort(rows[:, 2])
    picked = []
    for j in order:
        if not np.isfinite(rows[j, 2]):
            break
        a = rows[j, :2]
        if all(np.hypot(*(a - rows[q, :2])) > 0.5 * max(np.hypot(*a), np.hypot(*rows[q, :2]), 0.02)
               for q in picked):
            picked.append(j)
        if len(picked) >= k:
            break
    return [rows[j] for j in picked]


def same(a, b, keys):
    return all(abs(float(a[k]) - float(b[k])) <= 1e-9 * max(1.0, abs(float(b[k]))) for k in keys)


rx = re.compile(r"H1fix_u0([+-])_r([0-9.e+-]+)_a([0-9.]+)")
res = {name: [] for name in NETS}
files = sorted(glob.glob(sys.argv[1] + "/Event_*_blind_policy.json"))
for fpath in files:
    J = json.load(open(fpath))
    fits = [f for f in J["blind"]["fits"] if f["status"] == "success"]
    prof = []
    for f in fits:
        m = rx.fullmatch(f["label"]) if f["hypothesis"] == "H1fix" else None
        if m:
            prof.append((1 if m.group(1) == "+" else -1, float(m.group(2)), float(m.group(3)), f))
    if not prof:
        continue
    free = [f for f in fits if f["hypothesis"] == "H1" and f["stage"] == "S3"]
    proj = [f for f in fits if f["hypothesis"] == "H0" and f["stage"] == "S3"]
    base_h0 = [f["chi2"] for f in fits if f["hypothesis"] == "H0" and f["stage"] != "S3"]
    base_h1 = [f["chi2"] for f in fits if f["hypothesis"] == "H1" and f["stage"] != "S3"]
    full = None
    for name, (radii, angs) in NETS.items():
        keep_free = []
        for sign in (1, -1):
            sub = [q for q in prof if q[0] == sign and any(abs(q[1] - r) < 1e-9 for r in radii)
                   and any(abs(q[2] - round(a, 2)) < 1e-9 for a in angs)]
            if not sub:
                continue
            rows = np.array([(q[3]["piEN"], q[3]["piEE"], q[3]["chi2"]) for q in sub])
            for pt in distinct_pie_points(rows, S3_TOP):
                for f in free:
                    if (np.sign(f["initial"]["u0"]) == sign or f["initial"]["u0"] == 0) and \
                            abs(f["initial"]["piEN"] - pt[0]) < 1e-9 and abs(f["initial"]["piEE"] - pt[1]) < 1e-9:
                        keep_free.append(f)
        keep_proj = [p for p in proj if any(same(p["initial"], f1, ("t0", "u0", "tE", "rho")) for f1 in keep_free)]
        h0 = min(base_h0 + [p["chi2"] for p in keep_proj])
        h1 = min(base_h1 + [f["chi2"] for f in keep_free])
        n_fix = 2 * len(radii) * len(angs)
        rec = (J["row"], J["generating_model"], h0, h1, h0 - h1, n_fix)
        if full is None:
            full = rec
        res[name].append((rec, full))

print(f"eventos: {len(files)}")
print(f"{'red':28s} {'nfix':>4s}  {'H0 pierde>0.1':>13s} {'H1 pierde>0.1':>13s} {'max dH0':>8s} {'max dH1':>8s} {'max |dT|':>8s}  eventos que cambian")
for name, lst in res.items():
    if not lst:
        continue
    dH0 = np.array([r[2] - f[2] for r, f in lst])
    dH1 = np.array([r[3] - f[3] for r, f in lst])
    dT = np.array([r[4] - f[4] for r, f in lst])
    ch = [f"{r[0]}({r[1]}):dT={r[4] - f[4]:+.2f}" for r, f in lst if abs(r[4] - f[4]) > 0.1]
    print(f"{name:28s} {lst[0][0][5]:4d}  {int((dH0 > 0.1).sum()):13d} {int((dH1 > 0.1).sum()):13d} "
          f"{dH0.max():8.3f} {dH1.max():8.3f} {np.abs(dT).max():8.3f}  {' '.join(ch)}")
