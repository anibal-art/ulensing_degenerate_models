#!/usr/bin/env python
"""Sample manifest for the LRT: catalogue rows detectable with Sedighe's criteria.

Reads the merged output of sedighe_detection_check.py (detection_check.csv),
applies the manuscript criteria (paperRubinML, Sect. 2.3-2.4) from the stored
components, with the dchi2 threshold given here, and writes the detectable rows
as a CSV with a column "catalog_row"
(0-based row of the catalogue file, the row index materialize.py uses). The
detection check stores the catalogue id (first column); the row is looked up in
the catalogue file itself (in MONTsave_2, row = id - 1).

Refuses to write if any event of that orbit has no result (error or NaN flag),
so that no event is silently left out of the sample.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="decision_tests/results/detection_check_full/detection_check.csv")
ap.add_argument("--orbit", default="astropy", choices=["astropy", "sedighe", "none"])
ap.add_argument("--catalog", required=True, help="catalogue file, e.g. data_sedighe/MONTsave_2.dat")
ap.add_argument("--n-total", type=int, default=100000)
ap.add_argument("--dchi2-min", type=float, default=700.0)
ap.add_argument("--out", default="production/data/montsave2_detectable_astropy.csv")
args, _ = ap.parse_known_args()

d = pd.read_csv(args.csv)
o = args.orbit
f = f"flagms_{o}"
need = [f"ndata_{o}", f"n5sigma_{o}", f"dchiL_{o}", f"peak_covered_{o}", "n_detflag_bands", "fwhm", "timeobs"]
absent = [c for c in need if c not in d.columns]
if absent:
    raise SystemExit(f"columns missing (old detection check output?): {absent}")
d[f] = np.where(d[f"ndata_{o}"].isna(), np.nan,
                ((d.n_detflag_bands >= 3) & (d[f"ndata_{o}"] >= 10) & (d[f"n5sigma_{o}"] >= 3)
                 & (d.fwhm < 0.5 * d.timeobs) & (d[f"dchiL_{o}"] >= args.dchi2_min)
                 & (d[f"peak_covered_{o}"] == 1)).astype(float))

ids = pd.read_csv(args.catalog, sep=r"\s+", header=None, usecols=[0])[0].astype(int)
row_of = pd.Series(range(len(ids)), index=ids.to_numpy())
if not row_of.index.is_unique:
    raise SystemExit("catalogue ids are not unique")
if len(d) != args.n_total or d["id"].nunique() != args.n_total:
    raise SystemExit(f"expected {args.n_total} distinct ids, got {len(d)} ({d['id'].nunique()} distinct)")

missing = d[d[f].isna()]
if len(missing):
    raise SystemExit(f"{len(missing)} events have no {f} (e.g. ids {missing['id'].head(10).tolist()}); "
                     "rerun the detection check first")

sel = d.loc[d[f] == 1, ["id"]].rename(columns={"id": "catalog_event_id"})
sel.insert(0, "catalog_row", row_of.loc[sel["catalog_event_id"].to_numpy()].to_numpy())
sel = sel.sort_values("catalog_row")
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
sel.to_csv(out, index=False)
print(f"manuscript criteria, orbit {o}, dchi2 >= {args.dchi2_min:g}: {len(sel)} of {len(d)} rows -> {out}")
for name, cut in [("source in >= 3 filters", d.n_detflag_bands >= 3), ("N_data >= 10", d[f"ndata_{o}"] >= 10),
                  (">= 3 points at 5 sigma", d[f"n5sigma_{o}"] >= 3), ("FWHM < timeobs/2", d.fwhm < 0.5 * d.timeobs),
                  (f"dchi2 >= {args.dchi2_min:g}", d[f"dchiL_{o}"] >= args.dchi2_min),
                  ("peak covered", d[f"peak_covered_{o}"] == 1)]:
    print(f"  {name:24s}: {int(cut.sum()):6d} pass")
