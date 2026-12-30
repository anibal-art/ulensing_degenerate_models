#!/usr/bin/env python
"""Summarise decision_tests/results/detection_check/detection_check.csv.

Reads the output of sedighe_detection_check.py (a sample stratified by the catalogue
Flag) and
  1. lists the events where an orbit raised an exception,
  2. estimates the number of detectable events in the full catalogue for each orbit,
     weighting each Flag stratum by its size in the catalogue, with a bootstrap 68%
     interval,
  3. compares dchiL and N_data of the "sedighe" run with the catalogue columns,
  4. breaks down the sedighe -> astropy flag changes by which criterion changed.

Read-only: it only reads the CSV and prints.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="decision_tests/results/detection_check/detection_check.csv")
ap.add_argument("--n-flag", type=int, default=45118, help="Flag=1 events in the full catalogue")
ap.add_argument("--n-total", type=int, default=100000, help="events in the full catalogue")
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
args, _ = ap.parse_known_args()

d = pd.read_csv(Path(args.csv))
orbits = [o for o in ("sedighe", "astropy", "none") if f"flag_{o}" in d]
N = {1: args.n_flag, 0: args.n_total - args.n_flag}
print(f"sample: {len(d)} events | catalogue Flag=1 in sample: {int(d.flag_cat.sum())}")

# 1. errors
print("\n== exceptions")
for o in orbits:
    col = f"error_{o}"
    if col not in d:
        print(f"{o:8s}: none")
        continue
    e = d[d[col].notna()]
    print(f"{o:8s}: {len(e)} events")
    for msg, n in e[col].str.slice(0, 120).value_counts().items():
        print(f"    {n:4d} x {msg}")
    print("    ids:", e.id.tolist()[:20])
nopts = d[[f"flag_{o}" for o in orbits]].isna().all(axis=1).sum()
print(f"events with no result for any orbit (no sampled points): {nopts}")

# 2. weighted extrapolation to the full catalogue
print("\n== detectable events extrapolated to the full catalogue "
      f"({args.n_flag} of {args.n_total} flagged by the catalogue)")
rng = np.random.default_rng(args.seed)
for o in orbits:
    f = f"flag_{o}"
    strata = {k: d.loc[(d.flag_cat == k) & d[f].notna(), f].to_numpy(float) for k in (0, 1)}
    est = sum(N[k] * strata[k].mean() for k in (0, 1))
    boot = [sum(N[k] * rng.choice(strata[k], strata[k].size).mean() for k in (0, 1))
            for _ in range(args.nboot)]
    lo, hi = np.percentile(boot, [16, 84])
    print(f"{o:8s}: {est:8.0f}  [{lo:.0f}, {hi:.0f}]  "
          f"| P(flag | cat=1) = {strata[1].mean():.3f} (n={strata[1].size}) "
          f"| P(flag | cat=0) = {strata[0].mean():.3f} (n={strata[0].size})")

# 3. sedighe run vs catalogue columns
if "flag_sedighe" in d:
    s = d[d.flag_sedighe.notna()]
    dn = s.ndata_sedighe - s.ndata_cat
    print("\n== sedighe orbit vs catalogue")
    print("N_data (ours - catalogue): "
          + " | ".join(f"{q}: {v:g}" for q, v in zip(("p5", "p25", "median", "p75", "p95"),
                                                    np.percentile(dn, [5, 25, 50, 75, 95]))))
    print(f"  |diff| <= 1: {np.mean(dn.abs() <= 1):.3f} | |diff| <= 2: {np.mean(dn.abs() <= 2):.3f}")
    r = s.dchiL_sedighe / s.dchiL_cat.where(s.dchiL_cat > 0)
    print("dchiL ratio (ours / catalogue): "
          + " | ".join(f"{q}: {v:.3f}" for q, v in zip(("p5", "median", "p95"),
                                                      np.nanpercentile(r, [5, 50, 95]))))
    dis = s[s.flag_sedighe != s.flag_cat]
    print(f"disagreements: {len(dis)}  (dchiL_cat, dchiL_ours, fdet_ours, ndd, fwhm<=timeobs)")
    for _, x in dis.iterrows():
        print(f"   id {int(x.id):6d} cat={int(x.flag_cat)} ours={int(x.flag_sedighe)} "
              f"{x.dchiL_cat:9.1f} {x.dchiL_sedighe:9.1f} {int(x.fdet_sedighe)} {int(x.ndd):4d} "
              f"{bool(x.fwhm <= x.timeobs)}")

# 4. which criterion changes between orbits
if {"flag_sedighe", "flag_astropy"} <= set(d.columns):
    b = d[d.flag_sedighe.notna() & d.flag_astropy.notna()]
    print("\n== sedighe -> astropy, by criterion (same noise)")
    for a_, b_ in ((1, 0), (0, 1)):
        m = b[(b.flag_sedighe == a_) & (b.flag_astropy == b_)]
        dchi = ((m.dchiL_sedighe >= 400) != (m.dchiL_astropy >= 400)).sum()
        fdet = (m.fdet_sedighe != m.fdet_astropy).sum()
        print(f"{a_} -> {b_}: {len(m)} events | dchiL crosses 400: {dchi} | 3-point detection changes: {fdet}")
    ratio = b.Amax_astropy / b.Amax_sedighe
    print("Amax ratio astropy/sedighe: "
          + " | ".join(f"{q}: {v:.3f}" for q, v in zip(("p5", "median", "p95"),
                                                      np.percentile(ratio, [5, 50, 95]))))
