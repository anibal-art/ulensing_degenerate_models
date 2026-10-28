"""Elige eventos (H5 ya materializados) de las corridas Sedighe para probar la politica ciega.

Uso: python pick_events.py N_H1 N_H0 SEED   -> escribe h1_list.txt y h0_list.txt
h1_list.txt empieza con los eventos 101189 (T=13.161) y 11977 (T=-14.1).
"""
import glob
import os
import random
import sys

n1, n0, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
runs = os.environ["OUTPUT_ROOT"] + "/runs"
H1_BASE = runs + "/LSSTMONTS_LRT_TWO_FIT_V2/lrt_two_fit_v2_h1_full_milliways_20260920"
H0_BASE = runs + "/LSSTMONTS_LRT_TWO_FIT_V2_H0_CALIBRATION/lrt_two_fit_v2_h0_calibration_300k_20260921"


def sample(base, n, rng, exclude=()):
    h5_dirs = sorted(glob.glob(base + "/**/h5", recursive=True))
    print(f"{base}: {len(h5_dirs)} carpetas h5")
    cache, out, tries = {}, [], 0
    while len(out) < n and tries < 100 * n and h5_dirs:
        tries += 1
        d = rng.choice(h5_dirs)
        if d not in cache:
            cache[d] = sorted(glob.glob(d + "/Event_*.h5"))
        if cache[d]:
            f = rng.choice(cache[d])
            if f not in out and f not in exclude:
                out.append(f)
    return out


rng = random.Random(seed)
special = [H1_BASE + "/rows_100000_105000/h5/Event_101189.h5", H1_BASE + "/rows_10000_15000/h5/Event_11977.h5"]
special = [f for f in special if os.path.exists(f)]
h1 = special + sample(H1_BASE, n1 - len(special), rng, exclude=special)
h0 = sample(H0_BASE, n0, rng)
for name, lst in (("h1_list.txt", h1), ("h0_list.txt", h0)):
    with open(name, "w") as fh:
        fh.write("\n".join(lst) + "\n")
    print(f"{name}: {len(lst)} eventos; primero: {lst[0] if lst else None}")
