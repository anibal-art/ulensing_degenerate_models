#!/usr/bin/env python
"""Sample manifest for the LRT: catalogue rows detectable with Sedighe's criteria.

--criteria code (default): the criteria of RubinMicroLF.cpp, which produced the
Flag_lensing of MONTsave_2 (flagcode_<orbit> of the detection check).
--criteria manuscript: the paperRubinML criteria, described below.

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
ap.add_argument("--dchi2-min", type=float, default=700.0, help="manuscript criteria only")
ap.add_argument("--criteria", choices=["code", "manuscript", "screen"], default="code",
                help="code: RubinMicroLF.cpp (what produced Flag_lensing); manuscript: paperRubinML "
                     "Sect. 2.3-2.4; screen: Delta chi2 (true model with parallax vs best constant "
                     "baseline per band, noiseless) from a pipeline screening run")
ap.add_argument("--screen-glob", help="detectability_metrics.jsonl files of the screening run (glob)")
ap.add_argument("--screen-dchi2-min", type=float, default=400.0)
ap.add_argument("--out", default="production/data/montsave2_detectable_astropy.csv")
args, _ = ap.parse_known_args()

if args.criteria == "screen":
    import glob, json
    files = sorted(glob.glob(args.screen_glob))
    if not files:
        raise SystemExit(f"no files match {args.screen_glob}")
    recs = [json.loads(line) for f in files for line in open(f) if line.strip()]
    m = pd.DataFrame(recs).drop_duplicates("catalog_row", keep="last")
    key = "detectability_delta_chi2_const_asimov"
    # rows without metrics are accepted only if the pipeline marked them invalid
    st = pd.concat(pd.read_csv(Path(f).parent / "materialization_status.csv") for f in files)
    invalid = set(st.loc[st.status == "invalid_catalog_row", "catalog_row"].astype(int))
    missing = set(range(args.n_total)) - set(m.catalog_row.astype(int))
    if missing - invalid or len(m) + len(missing) != args.n_total:
        raise SystemExit(f"{len(missing - invalid)} rows without metrics that are not invalid catalogue rows "
                         f"(e.g. {sorted(missing - invalid)[:10]}); {len(m)} rows with metrics")
    if missing:
        print(f"invalid catalogue rows (no metrics, left out of the sample): {sorted(missing)}")
    if m[key].isna().any():
        raise SystemExit(f"{int(m[key].isna().sum())} rows without {key}")
    ids = pd.read_csv(args.catalog, sep=r"\s+", header=None, usecols=[0])[0].astype(int)
    sel = m.loc[m[key] >= args.screen_dchi2_min, ["catalog_row"]].sort_values("catalog_row")
    sel["catalog_event_id"] = ids.to_numpy()[sel.catalog_row.to_numpy()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out, index=False)
    print(f"screen: Delta chi2 (true model vs constant baseline, noiseless) >= {args.screen_dchi2_min:g}: "
          f"{len(sel)} of {len(m)} rows -> {out}")
    for thr in (100, 400, 700, 800, 1000):
        print(f"  >= {thr:5d}: {int((m[key] >= thr).sum()):6d}")
    raise SystemExit(0)

d = pd.read_csv(args.csv)
o = args.orbit
if args.criteria == "code":
    f = f"flagcode_{o}"
    if f not in d.columns:
        raise SystemExit(f"column {f} missing (old detection check output?)")
    missing = d[d[f].isna()]
    if len(missing):
        raise SystemExit(f"{len(missing)} events have no {f} (e.g. ids {missing['id'].head(10).tolist()})")
    ids = pd.read_csv(args.catalog, sep=r"\s+", header=None, usecols=[0])[0].astype(int)
    row_of = pd.Series(range(len(ids)), index=ids.to_numpy())
    if len(d) != args.n_total or d["id"].nunique() != args.n_total:
        raise SystemExit(f"expected {args.n_total} distinct ids, got {len(d)} ({d['id'].nunique()} distinct)")
    sel = d.loc[d[f] == 1, ["id"]].rename(columns={"id": "catalog_event_id"})
    sel.insert(0, "catalog_row", row_of.loc[sel["catalog_event_id"].to_numpy()].to_numpy())
    sel = sel.sort_values("catalog_row")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out, index=False)
    print(f"code criteria (dchiL >= 400, 3 consecutive 3-sigma points, FWHM <= timeobs, ndd >= 10), "
          f"orbit {o}: {len(sel)} of {len(d)} rows -> {out}")
    for name, cut in [("dchiL >= 400", d[f"dchiL_{o}"] >= 400), ("3 consecutive 3-sigma", d[f"fdet_{o}"] == 1),
                      ("FWHM <= timeobs", d.fwhm <= d.timeobs)]:
        print(f"  {name:24s}: {int(cut.sum()):6d} pass")
    raise SystemExit(0)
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
