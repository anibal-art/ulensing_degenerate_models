"""N_data of MONTsave.dat (34 example events) vs MAF visits of an OpSim in the visible bands."""
import sys, tempfile, numpy as np, pandas as pd
import rubin_sim.maf as maf
DB = sys.argv[1]
RADII = [float(r) for r in sys.argv[2:]] or [1.75]
# id: (RA, Dec, visible bands, N_data in MONTsave.dat)
EV = {2500: (120.27, -59.11, "zy", 186), 2900: (125.97, -57.31, "g", 49), 3000: (127.11, -56.89, "ui", 68),
      3500: (133.14, -54.34, "g", 51), 3900: (136.94, -52.37, "ry", 64), 5500: (149.38, -43.36, "y", 67),
      6400: (156.96, -35.25, "gr", 248), 8100: (133.74, -54.37, "gr", 100), 9900: (149.22, -43.91, "uri", 196),
      10400: (153.64, -39.51, "ugri", 485), 13100: (139.84, -51.36, "gzy", 92), 16200: (125.14, -58.47, "rizy", 139),
      23500: (151.70, -42.77, "gz", 205), 27800: (151.77, -43.12, "giy", 384), 45100: (152.46, -44.10, "rizy", 619),
      49200: (151.70, -45.26, "ry", 203), 49300: (152.53, -44.45, "grz", 351), 50600: (120.12, -62.16, "gy", 223),
      51100: (128.47, -59.68, "iy", 79), 54900: (121.31, -62.13, "gry", 388), 58400: (159.44, -37.40, "gzy", 346),
      59400: (129.04, -60.08, "gry", 111), 62500: (160.02, -37.09, "ri", 381), 62600: (160.65, -36.23, "ugrzy", 580),
      62700: (114.26, -64.18, "ri", 362), 62900: (118.40, -63.36, "iy", 314), 64800: (144.50, -52.70, "ri", 278),
      68900: (146.15, -51.92, "iz", 256), 70300: (158.74, -39.70, "ry", 311), 75700: (132.62, -59.97, "rz", 86),
      77500: (153.10, -46.88, "ui", 133), 81600: (155.61, -44.74, "gzy", 363), 81900: (158.18, -41.78, "ugr", 324),
      88500: (149.49, -51.35, "ur", 187)}
ids = sorted(EV)
ra = [EV[i][0] for i in ids]; dec = [EV[i][1] for i in ids]
tab = pd.DataFrame({"id": ids, "bands": [EV[i][2] for i in ids], "N_cat": [EV[i][3] for i in ids]})
for r in RADII:
    metric = maf.metrics.PassMetric(cols=["filter", "observationStartMJD"])
    slicer = maf.slicers.UserPointsSlicer(ra=ra, dec=dec, radius=r)
    b = maf.MetricBundle(metric, slicer, "")
    maf.MetricBundleGroup({"x": b}, DB, out_dir=tempfile.mkdtemp(), results_db=maf.db.ResultsDb()).run_all()
    n = []
    for i, ds in zip(ids, b.metric_values):
        if ds is None or np.ma.is_masked(ds):
            n.append(0); continue
        f = np.asarray(ds["filter"]); f = np.char.decode(f) if f.dtype.kind == "S" else f.astype(str)
        n.append(int(np.isin([s.strip()[:1].lower() for s in f], list(EV[i][2])).sum()))
    tab[f"N_{r:g}deg"] = n
pd.set_option("display.width", 200)
print(tab.to_string(index=False))
for r in RADII:
    d = tab[f"N_{r:g}deg"] - tab.N_cat
    print(f"radius {r:g} deg: exact {int((d == 0).sum())}/{len(d)} | |diff|<=2 {int((d.abs() <= 2).sum())} | "
          f"median diff {d.median():+.1f} | median ratio {(tab[f'N_{r:g}deg'] / tab.N_cat).median():.3f}")
