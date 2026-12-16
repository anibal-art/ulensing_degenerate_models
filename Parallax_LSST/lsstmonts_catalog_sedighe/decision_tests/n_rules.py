"""
N_data of MONTsave.dat (34 example events) vs OpSim visits counted with Sajadian's rules
(RubinMicroLF.cpp + readbaseline*.py of SSajadian54/Microlensing_LSST):
  - visits are assigned to an event if the pointing (fieldRA, fieldDec -> l, b) lies within
    1.75 deg of the event in a FLAT (l, b) distance sqrt(dl^2 + db^2), no cos(b);
  - a visit becomes a data point if the source magnitude in that band lies within
    [saturation, threshold] = satu[b] <= m <= thre[b] (fixed values in her code), in ANY band,
    not only the bands with detectF = 1. Here the baseline magnitude is used, so points that
    enter only near the peak (magnified) are missing: this count is a lower bound.
Compared with: spherical 1.75 deg (MAF-like) with the same magnitude rule.
Usage: python n_rules.py <opsim.db>
"""
import sys, sqlite3, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
DB = sys.argv[1]
THRE = dict(zip("ugrizy", (23.8, 24.5, 24.0, 23.4, 22.7, 22.0)))
SATU = dict(zip("ugrizy", (16.0, 15.7, 15.1, 15.2, 14.5, 14.7)))
FOV = 1.75
EV = {  # id: (l, b, baseline mag ugrizy, N_data)
    2500: (272.50, -14.75, (35.2386, 25.8047, 25.3953, 30.2173, 22.2097, 19.3307), 186),
    2900: (272.50, -11.25, (35.9754, 23.1864, 31.0687, 29.1428, 23.2940, 30.0168), 49),
    3000: (272.50, -10.50, (21.9619, 28.9587, 27.3224, 20.5321, 25.6320, 24.5853), 68),
    3500: (272.50, -6.25, (26.2656, 21.5773, 38.5180, 28.6118, 24.1137, 32.6061), 51),
    3900: (272.50, -3.25, (35.6553, 29.8520, 19.0788, 35.3524, 29.1699, 19.1651), 64),
    5500: (272.50, 9.00, (24.8107, 24.9729, 26.9246, 26.9368, 27.8026, 17.7554), 67),
    6400: (272.50, 19.00, (27.3849, 19.5434, 19.2794, 27.6797, 26.8343, 23.3918), 248),
    8100: (272.75, -6.00, (24.5711, 24.1473, 19.4268, 28.3454, 30.2418, 31.5137), 100),
    9900: (272.75, 8.50, (19.5614, 28.4173, 20.0821, 22.6379, 27.2936, 28.8792), 196),
    10400: (272.75, 14.00, (16.1837, 17.2344, 22.1474, 20.9231, 23.1426, 32.1007), 485),
    13100: (273.00, -1.25, (40.4531, 24.0478, 31.8343, 36.7904, 20.0174, 20.1454), 92),
    16200: (273.25, -12.25, (37.9125, 38.4267, 20.7245, 21.1955, 20.3218, 21.2501), 139),
    23500: (273.50, 10.50, (26.1959, 19.1863, 27.5659, 33.5347, 17.9031, 38.7636), 205),
    27800: (273.75, 10.25, (26.8229, 19.0570, 27.1205, 18.4123, 22.9922, 19.3741), 384),
    45100: (274.75, 9.75, (30.6033, 26.8847, 22.6083, 21.0665, 19.2622, 21.7134), 619),
    49200: (275.00, 8.50, (28.9541, 27.9989, 20.1739, 35.2784, 23.1806, 20.8220), 203),
    49300: (275.00, 9.50, (35.4431, 19.8866, 19.5038, 25.9275, 18.3046, 27.5751), 351),
    50600: (275.25, -16.25, (33.6552, 17.9735, 31.1878, 26.4257, 24.9695, 21.3350), 223),
    51100: (275.25, -11.50, (36.1010, 34.0692, 24.4854, 21.2396, 24.5965, 16.7940), 79),
    54900: (275.50, -15.75, (24.5166, 23.9293, 20.6410, 26.9109, 23.0371, 18.7422), 388),
    58400: (275.50, 18.25, (29.3777, 24.3354, 32.8225, 33.4004, 19.0963, 16.9139), 346),
    59400: (275.75, -11.50, (27.3957, 22.0503, 20.1059, 28.8268, 26.1524, 20.8180), 111),
    62500: (275.75, 18.75, (27.7497, 26.8898, 23.3866, 20.4062, 28.2025, 34.4390), 381),
    62600: (275.75, 19.75, (20.7097, 18.6003, 23.9073, 25.3738, 21.9603, 17.1690), 580),
    62700: (276.00, -19.50, (28.5348, 29.4377, 19.2880, 19.5711, 27.7455, 26.2695), 362),
    62900: (276.00, -17.50, (24.7136, 24.9500, 29.1897, 21.6531, 29.6535, 20.0588), 314),
    64800: (276.00, -0.25, (41.1607, 34.8723, 21.2339, 22.0580, 37.0375, 33.4251), 278),
    68900: (276.25, 1.00, (36.5862, 38.7303, 39.3425, 23.0481, 20.7593, 25.5531), 256),
    70300: (276.25, 16.00, (29.0069, 28.3191, 21.9838, 25.6613, 24.6382, 20.3501), 311),
    75700: (276.75, -10.00, (29.2234, 27.2993, 19.9684, 30.3224, 20.4740, 29.9625), 86),
    77500: (276.75, 7.75, (20.2886, 35.5298, 27.5127, 20.4607, 32.0849, 31.0672), 133),
    81600: (277.00, 10.50, (28.2778, 18.6120, 34.6316, 24.4004, 22.1306, 21.3722), 363),
    81900: (277.00, 14.00, (21.9323, 24.2900, 22.4783, 32.2094, 24.1381, 28.2889), 324),
    88500: (277.50, 2.75, (17.0193, 27.0623, 22.0182, 25.7000, 29.0399, 32.7295), 187),
}

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
cols = [r[1] for r in con.execute("PRAGMA table_info(observations)")]
bcol = "band" if "band" in cols else "filter"
o = pd.read_sql(f"SELECT fieldRA, fieldDec, {bcol} AS band, observationStartMJD AS mjd FROM observations", con)
o["band"] = o.band.astype(str).str.strip().str[0].str.lower()
g = SkyCoord(ra=o.fieldRA.values * u.deg, dec=o.fieldDec.values * u.deg).galactic
L = g.l.deg; B = g.b.deg
L180 = np.where(L > 180, L - 360, L)
print(f"{len(o)} visits, band column '{bcol}'")
rows = []
for i, (l, b, mb, ncat) in EV.items():
    lb = l - 360 if l > 180 else l
    flat = np.hypot(L180 - lb, B - b) <= FOV
    sph = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").separation(g).deg <= FOV
    ok = [k for k, m in zip("ugrizy", mb) if SATU[k] <= m <= THRE[k]]
    inb = o.band.isin(ok).values
    rows.append(dict(id=i, bands_in_window="".join(ok), N_cat=ncat,
                     N_flat=int((flat & inb).sum()), N_sph=int((sph & inb).sum()),
                     N_flat_allbands=int(flat.sum()), N_sph_allbands=int(sph.sum())))
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.to_string(index=False))
for c in ("N_flat", "N_sph"):
    dd = t[c] - t.N_cat
    print(f"{c}: exact {int((dd == 0).sum())}/{len(t)} | |diff|<=2 {int((dd.abs() <= 2).sum())} | median diff {dd.median():+.1f} | "
          f"N_cat >= {c} in {int((dd <= 0).sum())}/{len(t)}")
