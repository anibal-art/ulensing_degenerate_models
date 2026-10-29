"""Verificacion del paso 13: perfil viejo vs nuevo (bit a bit) y comparacion de dos corridas de la politica.

Uso:
  python check_step13.py perfil RR_BASE RR_NUEVO
  python check_step13.py json DIR_BASE DIR_NUEVO
"""
import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


if sys.argv[1] == "perfil":
    old = load(Path(sys.argv[2]) / "fitting/flux_profile.py", "fp_old").bounded_profile_ftotal_2d
    new = load(Path(sys.argv[3]) / "fitting/flux_profile.py", "fp_new").bounded_profile_ftotal_2d
    rng = np.random.default_rng(0)
    cases = []
    for k in range(5000):
        n = int(rng.integers(5, 400))
        A = 1 + rng.exponential(rng.choice([1e-4, 0.01, 0.3, 3.0, 50.0]), n)
        if k % 50 == 0:
            A = np.ones(n)
        fs, fb = rng.uniform(0.0, 2), rng.uniform(-0.5, 1)
        y = fs * A + fb + rng.normal(0, rng.choice([0.001, 0.05, 1.0]), n)
        s = np.full(n, 0.05) * rng.uniform(0.5, 2, n)
        cases.append((A, y, s))
    def run(f, c):
        try:
            return f(*c)
        except Exception as exc:
            return ("excepcion", type(exc).__name__, str(exc))

    bad = n_exc = 0
    for c in cases:
        a, b = run(old, c), run(new, c)
        n_exc += isinstance(a, tuple)
        if a != b:
            bad += 1
    ok = [c for c in cases if not isinstance(run(old, c), tuple)]
    t = time.time(); [old(*c) for c in ok]; t1 = time.time() - t
    t = time.time(); [new(*c) for c in ok]; t2 = time.time() - t
    print(f"perfil: {len(cases)} casos ({n_exc} con excepcion en ambos), distintos: {bad} | viejo {1e6 * t1 / len(ok):.0f} us, nuevo {1e6 * t2 / len(ok):.0f} us")
    print("PERFIL_IDENTICO" if bad == 0 else "PERFIL_DISTINTO")
else:
    da, db = sys.argv[2], sys.argv[3]
    n_ev = n_fit = bad = 0
    ta = tb = 0.0
    for fa in sorted(glob.glob(f"{da}/Event_*_blind_policy.json")):
        fb = Path(db) / Path(fa).name
        A, B = json.load(open(fa)), json.load(open(fb))
        n_ev += 1
        for key in ("chi2_h0", "chi2_h1", "delta_chi2_lrt"):
            if A["production"] and A["production"][key] != B["production"][key]:
                bad += 1; print("prod distinto", fa, key)
        for x, y in zip(A["blind"]["fits"], B["blind"]["fits"]):
            n_fit += 1
            same = x["label"] == y["label"] and x["chi2"] == y["chi2"] and all(
                x.get(k) == y.get(k) for k in ("t0", "u0", "tE", "rho", "piEN", "piEE"))
            if not same:
                bad += 1; print("ajuste distinto", fa, x["label"], x["chi2"], y["chi2"])
            ta += x["wall_s"]; tb += y["wall_s"]
        if len(A["blind"]["fits"]) != len(B["blind"]["fits"]):
            bad += 1; print("cantidad de ajustes distinta", fa)
    print(f"eventos {n_ev}, ajustes {n_fit}, diferencias {bad} | tiempo TRF base {ta:.1f} s, nuevo {tb:.1f} s")
    print("CORRIDAS_IDENTICAS" if bad == 0 and n_ev > 0 else "CORRIDAS_DISTINTAS")
