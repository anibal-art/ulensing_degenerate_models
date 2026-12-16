#!/usr/bin/env python3
"""
Which OpSim, and which time origin, did Sajadian use for her light-curve figures?

The time coverage of the data points of her 34 example figures (examples.zip, LC<id>.jpg) was
digitized once and is hardcoded below in EVENTS, together with the MONTsave.dat values of each
event (Counter = id): RA, Dec, t0 and tE [d], visible bands (detectF = 1), the marker radius [d]
and the intervals [day_start, day_end) of her time axis (0..3653 d) that contain data points.
The event peak is excluded from the comparison (|t - t0| < max(3 tE, 60 d)), where the model
lines are steep and were not separated from the points.

For each OpSim the script queries MAF (UserPointsSlicer at RA/Dec, 1.75 deg, one pass for all
events), keeps the visits in the visible bands, widens each visit by the marker radius and scans
the origin O (MJD) of her time axis, t = MJD - O, scoring the overlap (intersection over union)
with the digitized coverage. The right OpSim should give a high overlap at the same origin for
all events.

Usage:
  python match_opsim_origin.py --opsim ~/rubin_sim_data/sim_baseline/baseline_v*_10yrs.db --out origin_match
"""
import argparse, os, sqlite3, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_SPAN = 3653                      # length of her time axis [d]
SCAN = np.arange(-1100, 1101)      # origin offsets scanned around the first OpSim night [d]

EVENTS = {
    2500: dict(ra=120.27000, dec=-59.11000, t0=2809.03879, tE=16.441593, bands="zy", r_days=11.8,
           intervals=[(114, 276), (280, 321), (483, 681), (912, 952), (1262, 1415), (1593, 1781), (1799, 1831), (2007, 2076), (2093, 2163), (2325, 2513), (2707, 2908), (3046, 3173), (3414, 3642)]),
    2900: dict(ra=125.97000, dec=-57.31000, t0=1789.20946, tE=133.835316, bands="g", r_days=17.1,
           intervals=[(180, 252), (270, 302), (651, 702), (962, 994), (1270, 1315), (1341, 1373), (1707, 1744), (1772, 1831), (2086, 2144), (2372, 2413), (2486, 2537), (2736, 2768), (2772, 2805), (3107, 3152), (3178, 3215), (3478, 3592)]),
    3000: dict(ra=127.11000, dec=-56.89000, t0=2536.28565, tE=50.515816, bands="ui", r_days=14.1,
           intervals=[(147, 313), (555, 589), (660, 695), (1265, 1295), (1329, 1446), (1653, 1689), (1712, 1738), (1773, 1828), (2042, 2125), (2396, 2423), (2478, 2556), (2750, 2779), (2809, 2869), (3453, 3569), (3578, 3605)]),
    3500: dict(ra=133.14000, dec=-54.34000, t0=1301.72031, tE=22.943108, bands="g", r_days=12.8,
           intervals=[(188, 225), (237, 307), (560, 597), (604, 641), (653, 697), (960, 1002), (1283, 1328), (1342, 1374), (1676, 1736), (1783, 1820), (2024, 2064), (2101, 2143), (2486, 2533), (2760, 2836), (3117, 3159), (3499, 3597)]),
    3900: dict(ra=136.94000, dec=-52.37000, t0=1691.98545, tE=21.839617, bands="ry", r_days=14.5,
           intervals=[(146, 300), (562, 671), (967, 992), (1059, 1087), (1346, 1371), (1662, 1776), (2051, 2079), (2109, 2137), (2380, 2423), (2491, 2518), (2764, 2805), (2864, 2889), (3480, 3510), (3530, 3637)]),
    5500: dict(ra=149.38000, dec=-43.36000, t0=3212.14092, tE=77.098118, bands="y", r_days=15.8,
           intervals=[(149, 297), (551, 623), (651, 694), (943, 987), (1299, 1342), (1380, 1423), (1625, 1755), (2393, 2463), (2475, 2515), (2743, 2939), (3214, 3263), (3480, 3587), (3604, 3642)]),
    6400: dict(ra=156.96000, dec=-35.25000, t0=1498.11620, tE=52.067827, bands="gr", r_days=14.3,
           intervals=[(204, 363), (551, 742), (880, 910), (943, 973), (986, 1010), (1014, 1058), (1262, 1423), (1438, 1515), (1654, 1844), (2036, 2118), (2407, 2563), (2749, 2944), (3107, 3205), (3236, 3263), (3496, 3644)]),
    8100: dict(ra=133.74000, dec=-54.37000, t0=397.45505, tE=96.309864, bands="gr", r_days=15.0,
           intervals=[(186, 237), (241, 308), (364, 397), (543, 594), (599, 637), (657, 694), (962, 994), (1059, 1087), (1283, 1315), (1341, 1373), (1386, 1413), (1662, 1739), (1786, 1818), (2107, 2139), (2396, 2426), (2488, 2534), (2762, 2834), (3117, 3158), (3478, 3513), (3528, 3594)]),
    9900: dict(ra=149.22000, dec=-43.91000, t0=753.35636, tE=69.260125, bands="uri", r_days=15.8,
           intervals=[(188, 373), (549, 700), (736, 758), (878, 971), (1028, 1089), (1317, 1379), (1386, 1418), (1436, 1463), (1649, 1813), (1986, 2018), (2046, 2076), (2083, 2115), (2154, 2184), (2354, 2387), (2393, 2521), (2751, 2842), (2849, 2926), (3067, 3108), (3112, 3155), (3162, 3197), (3201, 3260), (3493, 3531), (3538, 3571), (3575, 3642)]),
    10400: dict(ra=153.64000, dec=-39.51000, t0=744.98452, tE=38.282085, bands="ugri", r_days=13.2,
           intervals=[(172, 371), (375, 408), (533, 763), (878, 913), (917, 973), (980, 1013), (1028, 1060), (1309, 1429), (1436, 1463), (1625, 1847), (1986, 2018), (2030, 2129), (2151, 2184), (2375, 2568), (2738, 2952), (3080, 3110), (3114, 3181), (3207, 3265), (3462, 3494), (3501, 3639)]),
    13100: dict(ra=139.84000, dec=-51.36000, t0=2897.21450, tE=101.281566, bands="gzy", r_days=17.1,
           intervals=[(146, 302), (570, 613), (641, 705), (909, 947), (1257, 1450), (1680, 1744), (1772, 1805), (2030, 2126), (2375, 2408), (2457, 2534), (2754, 2892), (3109, 3242), (3478, 3513), (3522, 3634)]),
    16200: dict(ra=125.14000, dec=-58.47000, t0=3551.32471, tE=118.024217, bands="rizy", r_days=14.5,
           intervals=[(146, 315), (499, 531), (546, 594), (617, 650), (657, 694), (941, 968), (1001, 1037), (1249, 1300), (1330, 1450), (1654, 1689), (1712, 1813), (2083, 2134), (2343, 2405), (2480, 2550), (2741, 2873), (3107, 3150), (3201, 3231), (3407, 3510), (3514, 3637)]),
    23500: dict(ra=151.70000, dec=-42.77000, t0=2609.10545, tE=51.454915, bands="gz", r_days=16.7,
           intervals=[(196, 342), (522, 610), (614, 671), (675, 742), (875, 915), (936, 979), (1343, 1458), (1625, 1689), (1693, 1837), (1983, 2018), (2096, 2129), (2154, 2184), (2343, 2429), (2433, 2558), (2596, 2631), (2720, 2868), (2891, 2926), (3049, 3179), (3212, 3250), (3441, 3652)]),
    27800: dict(ra=151.77000, dec=-43.12000, t0=805.84245, tE=94.520739, bands="giy", r_days=15.8,
           intervals=[(149, 358), (520, 744), (780, 810), (878, 913), (917, 981), (1028, 1089), (1301, 1460), (1643, 1850), (1975, 2076), (2096, 2131), (2154, 2184), (2357, 2460), (2475, 2563), (2722, 2939), (3064, 3265), (3454, 3652)]),
    45100: dict(ra=152.46000, dec=-44.10000, t0=313.15586, tE=60.813031, bands="rizy", r_days=14.5,
           intervals=[(149, 350), (517, 744), (878, 981), (1028, 1063), (1301, 1465), (1625, 1847), (1975, 2034), (2038, 2079), (2096, 2184), (2346, 2550), (2720, 2929), (3033, 3200), (3233, 3263), (3441, 3652)]),
    49200: dict(ra=151.70000, dec=-45.26000, t0=3309.46502, tE=51.082951, bands="ry", r_days=14.1,
           intervals=[(170, 302), (312, 355), (546, 710), (872, 987), (1307, 1431), (1441, 1465), (1628, 1823), (2033, 2084), (2093, 2155), (2386, 2531), (2741, 2847), (2859, 2934), (3078, 3173), (3230, 3268), (3296, 3331), (3507, 3652)]),
    49300: dict(ra=152.53000, dec=-44.45000, t0=1646.43152, tE=12.243340, bands="grz", r_days=16.0,
           intervals=[(189, 339), (512, 751), (873, 952), (1028, 1061), (1285, 1468), (1619, 1834), (1977, 2026), (2052, 2083), (2090, 2187), (2341, 2569), (2715, 2930), (3025, 3200), (3207, 3262), (3437, 3647)]),
    50600: dict(ra=120.12000, dec=-62.16000, t0=599.90053, tE=3.492029, bands="gy", r_days=13.2,
           intervals=[(112, 308), (493, 705), (791, 834), (849, 894), (920, 1068), (1270, 1423), (1620, 1829), (2004, 2076), (2083, 2160), (2359, 2537), (2707, 2908), (3046, 3247), (3454, 3618)]),
    51100: dict(ra=128.47000, dec=-59.68000, t0=1810.18352, tE=52.201571, bands="iy", r_days=17.8,
           intervals=[(133, 215), (225, 273), (514, 700), (1328, 1418), (1643, 1694), (1707, 1829), (2080, 2118), (2336, 2429), (2443, 2521), (2749, 2818), (3017, 3060), (3099, 3137), (3438, 3587)]),
    54900: dict(ra=121.31000, dec=-62.13000, t0=1823.98137, tE=70.460137, bands="gry", r_days=14.5,
           intervals=[(130, 329), (486, 718), (788, 837), (849, 894), (907, 989), (996, 1073), (1272, 1410), (1601, 1847), (1972, 1997), (2001, 2055), (2086, 2160), (2346, 2544), (2717, 2908), (3043, 3247), (3459, 3481), (3488, 3634)]),
    58400: dict(ra=159.44000, dec=-37.40000, t0=744.04722, tE=33.884213, bands="gzy", r_days=16.4,
           intervals=[(193, 334), (546, 763), (880, 979), (1270, 1465), (1643, 1868), (1980, 2142), (2146, 2189), (2412, 2537), (2725, 2934), (3101, 3237), (3241, 3284), (3504, 3639)]),
    59400: dict(ra=129.04000, dec=-60.08000, t0=662.23901, tE=129.543180, bands="gry", r_days=17.8,
           intervals=[(133, 255), (262, 308), (493, 537), (564, 700), (925, 968), (1328, 1389), (1636, 1697), (1709, 1787), (2012, 2044), (2101, 2144), (2375, 2426), (2475, 2542), (2775, 2818), (3086, 3121), (3141, 3208), (3212, 3234), (3504, 3602)]),
    62500: dict(ra=160.02000, dec=-37.09000, t0=1471.33787, tE=41.015757, bands="ri", r_days=14.5,
           intervals=[(217, 329), (338, 363), (372, 410), (546, 747), (872, 918), (967, 1005), (1012, 1050), (1270, 1313), (1320, 1426), (1436, 1484), (1625, 1844), (2028, 2121), (2138, 2187), (2396, 2558), (2733, 2944), (3109, 3205), (3230, 3281), (3396, 3437), (3493, 3652)]),
    62600: dict(ra=160.65000, dec=-36.23000, t0=1454.30902, tE=22.830820, bands="ugrzy", r_days=14.5,
           intervals=[(196, 373), (378, 408), (546, 755), (833, 915), (933, 1008), (1022, 1076), (1262, 1479), (1622, 1871), (1938, 1971), (2001, 2142), (2391, 2558), (2659, 2702), (2738, 2950), (3038, 3065), (3093, 3284), (3478, 3652)]),
    62700: dict(ra=114.26000, dec=-64.18000, t0=3275.38397, tE=76.013522, bands="ri", r_days=17.0,
           intervals=[(138, 318), (475, 731), (793, 858), (888, 926), (933, 1042), (1257, 1410), (1601, 1815), (2322, 2555), (2686, 2915), (3059, 3142), (3172, 3237), (3425, 3634)]),
    62900: dict(ra=118.40000, dec=-63.36000, t0=973.85413, tE=34.629078, bands="iy", r_days=17.4,
           intervals=[(114, 326), (440, 484), (488, 735), (787, 837), (852, 973), (983, 1069), (1258, 1452), (1606, 1831), (2007, 2163), (2322, 2553), (2686, 2911), (3033, 3077), (3092, 3227), (3426, 3620)]),
    64800: dict(ra=144.50000, dec=-52.70000, t0=2181.84933, tE=218.372029, bands="ri", r_days=17.1,
           intervals=[(172, 371), (528, 742), (880, 1110), (1257, 1455), (1630, 1813), (1983, 2160), (2333, 2563), (2651, 2673), (2736, 2847), (2859, 2900), (3059, 3192), (3199, 3292), (3407, 3652)]),
    68900: dict(ra=146.15000, dec=-51.92000, t0=1354.46512, tE=95.068397, bands="iz", r_days=19.7,
           intervals=[(175, 373), (525, 668), (699, 742), (880, 992), (999, 1115), (1243, 1463), (1630, 1805), (1967, 2163), (2325, 2415), (2420, 2544), (2730, 2900), (3059, 3294), (3407, 3647)]),
    70300: dict(ra=158.74000, dec=-39.70000, t0=730.10899, tE=23.230917, bands="ry", r_days=14.3,
           intervals=[(167, 276), (288, 331), (338, 408), (546, 755), (875, 915), (970, 1005), (1307, 1426), (1433, 1465), (1625, 1868), (2004, 2065), (2093, 2137), (2393, 2552), (2741, 2947), (3101, 3231), (3236, 3265), (3470, 3610), (3625, 3647)]),
    75700: dict(ra=132.62000, dec=-59.97000, t0=1445.45151, tE=80.218215, bands="rz", r_days=18.8,
           intervals=[(141, 244), (546, 605), (617, 655), (1296, 1342), (1378, 1452), (1696, 1750), (1767, 1810), (1986, 2079), (2107, 2139), (2370, 2426), (2449, 2515), (2738, 2844), (3099, 3173), (3433, 3508), (3517, 3587), (3599, 3642)]),
    77500: dict(ra=153.10000, dec=-46.88000, t0=2453.12130, tE=177.939354, bands="ui", r_days=18.4,
           intervals=[(188, 300), (586, 721), (872, 955), (1054, 1092), (1267, 1468), (1649, 1721), (1728, 1826), (2007, 2044), (2062, 2100), (2149, 2187), (2449, 2502), (2512, 2565), (2743, 2897), (3141, 3200), (3251, 3292), (3449, 3652)]),
    81600: dict(ra=155.61000, dec=-44.74000, t0=670.72228, tE=30.969218, bands="gzy", r_days=21.1,
           intervals=[(143, 355), (483, 750), (862, 926), (943, 987), (1025, 1068), (1301, 1460), (1607, 1847), (1980, 2137), (2146, 2189), (2343, 2573), (2714, 2934), (3028, 3205), (3209, 3252), (3438, 3652)]),
    81900: dict(ra=158.18000, dec=-41.78000, t0=2934.04689, tE=49.498880, bands="ugr", r_days=13.2,
           intervals=[(217, 373), (383, 405), (549, 744), (872, 915), (975, 1005), (1028, 1058), (1267, 1429), (1433, 1471), (1649, 1847), (2001, 2026), (2030, 2089), (2125, 2152), (2388, 2565), (2736, 2965), (3078, 3205), (3236, 3265), (3504, 3650)]),
    88500: dict(ra=149.49000, dec=-51.35000, t0=1767.82003, tE=60.046242, bands="ur", r_days=11.8,
           intervals=[(180, 287), (293, 344), (543, 671), (912, 1052), (1059, 1108), (1336, 1371), (1422, 1471), (1659, 1713), (1751, 1784), (2036, 2076), (2088, 2110), (2133, 2158), (2341, 2439), (2462, 2508), (2522, 2552), (2788, 2826), (2859, 2905), (3078, 3231), (3249, 3271), (3475, 3552), (3586, 3644)]),
}


def coverage(ev):
    cov = np.zeros(T_SPAN, bool)
    for a, b in ev["intervals"]:
        cov[a:b] = True
    valid = np.ones(T_SPAN, bool)
    w = max(3 * ev["tE"], 60.0)
    valid[max(int(ev["t0"] - w), 0):max(min(int(ev["t0"] + w) + 1, T_SPAN), 0)] = False
    return cov, valid


def opsim_first_mjd(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for table in ("observations", "SummaryAllProps"):
            try:
                v = con.execute(f"SELECT MIN(observationStartMJD) FROM {table}").fetchone()[0]
                if v is not None:
                    return float(v)
            except sqlite3.Error:
                pass
    finally:
        con.close()
    raise RuntimeError(f"observationStartMJD not found in {db}")


def opsim_visits(db, ra, dec):
    """MAF visits (MJD, band) at each (ra, dec), one pass over the OpSim."""
    import rubin_sim.maf as maf
    metric = maf.metrics.PassMetric(cols=["filter", "observationStartMJD"])
    slicer = maf.slicers.UserPointsSlicer(ra=list(ra), dec=list(dec))   # default radius 1.75 deg
    bundle = maf.MetricBundle(metric, slicer, "")
    maf.MetricBundleGroup({"pts": bundle}, db, out_dir=tempfile.mkdtemp(),
                          results_db=maf.db.ResultsDb()).run_all()
    out = []
    for ds in bundle.metric_values:
        if ds is None or np.ma.is_masked(ds):
            out.append((np.array([]), np.array([], str)))
            continue
        f = np.asarray(ds["filter"])
        f = np.char.decode(f) if f.dtype.kind == "S" else f.astype(str)
        out.append((np.asarray(ds["observationStartMJD"], float), np.array([s.strip()[:1].lower() for s in f])))
    return out


def scan(mjd, cov, valid, r_days, mjd0):
    """IoU between figure coverage and widened OpSim visits for every origin offset in SCAN."""
    lo = int(np.floor(mjd0 + SCAN[0])); n_abs = T_SPAN + SCAN.size + 2
    vis = np.zeros(n_abs, bool)
    k = np.round(mjd - lo).astype(int)
    vis[k[(k >= 0) & (k < n_abs)]] = True
    r = max(int(round(r_days)), 1)
    vis = ndi.binary_dilation(vis, structure=np.ones(2 * r + 1, bool))
    off0 = int(round(mjd0 + SCAN[0] - lo))
    win = np.lib.stride_tricks.sliding_window_view(vis, T_SPAN)[off0:off0 + SCAN.size]
    a, v = cov & valid, win & valid
    return (v & a).sum(axis=1) / np.maximum((v | a).sum(axis=1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opsim", nargs="+", required=True)
    ap.add_argument("--out", default="origin_match")
    ap.add_argument("--dpi", type=int, default=200)
    args, _ = ap.parse_known_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ids = sorted(EVENTS)
    ev = [dict(EVENTS[i], id=i) for i in ids]
    for e in ev:
        e["cov"], e["valid"] = coverage(e)

    summary, per_event = [], []
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=args.dpi)
    for db in args.opsim:
        name = os.path.basename(db).replace("_10yrs.db", "")
        mjd0 = opsim_first_mjd(db)
        visits = opsim_visits(db, [e["ra"] for e in ev], [e["dec"] for e in ev])
        S = []
        for e, (mjd, band) in zip(ev, visits):
            sel = np.isin(band, list(e["bands"])) if e["bands"] else np.ones(mjd.size, bool)
            s = scan(mjd[sel], e["cov"], e["valid"], e["r_days"], mjd0)
            S.append(s)
            per_event.append({"opsim": name, "id": e["id"], "n_visits_visible": int(sel.sum()),
                              "best_offset_d": int(SCAN[np.argmax(s)]), "best_iou": float(s.max()),
                              "iou_at_first_night": float(s[SCAN == 0][0])})
        S = np.array(S)
        mean = S.mean(axis=0)
        kb = int(np.argmax(mean))
        summary.append({"opsim": name, "first_night_mjd": mjd0, "best_offset_d": int(SCAN[kb]),
                        "best_origin_mjd": mjd0 + SCAN[kb], "mean_iou_best": float(mean[kb]),
                        "mean_iou_at_first_night": float(mean[SCAN == 0][0]),
                        "n_events_best_within_5d": int(np.sum(np.abs(SCAN[np.argmax(S, axis=1)] - SCAN[kb]) <= 5))})
        ax.plot(mjd0 + SCAN, mean, lw=1, label=name)
    ax.set_xlabel("origin of the time axis [MJD]")
    ax.set_ylabel("mean overlap (IoU)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "origin_scan.png"); plt.close(fig)

    s = pd.DataFrame(summary); p = pd.DataFrame(per_event)
    s.to_csv(out / "summary.csv", index=False); p.to_csv(out / "per_event.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(ev)} events")
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nfiles in {out}/: summary.csv, per_event.csv, origin_scan.png")


if __name__ == "__main__":
    main()
