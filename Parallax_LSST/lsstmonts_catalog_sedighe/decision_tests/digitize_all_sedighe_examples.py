#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy import ndimage as ndi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = ROOT / "decision_tests/results/sedighe_examples"
OUT = ROOT / "decision_tests/results/sedighe_validation"

CALIBRATION = OUT / "sedighe_calibration.json"

STYLES = {
    "without": ("black", "darkorange"),
    "with": ("royalblue", "deepskyblue"),
}


def load_curve(path):

    with path.open() as f:
        first = f.readline().strip()

    try:
        float(first.split(",")[0])
        skip = 0
    except ValueError:
        skip = 0 if first.startswith("#") else 1

    a = np.loadtxt(
        path,
        delimiter=",",
        comments="#",
        skiprows=skip,
        ndmin=2,
    )[:, :2]

    a = a[np.isfinite(a).all(axis=1)]

    if len(a) < 2:
        raise ValueError(f"Empty curve: {path}")

    return a[np.argsort(a[:, 0])]


def digitize(img, calibration):

    a,b,x1,x2,y1,y2 = calibration["points"]

    cx = np.polyfit(
        [x1["x"], x2["x"]],
        [x1["value"], x2["value"]],
        1,
    )

    cy = np.polyfit(
        [y1["y"], y2["y"]],
        [y1["value"], y2["value"]],
        1,
    )

    if cx[0] <= 0 or cy[0] >= 0:
        raise ValueError("Invalid calibration")

    R,G,B = img.astype(int).transpose(2,0,1)

    h,w = R.shape

    xmin = max(0,int(a["x"])+4)
    xmax = min(w,int(b["x"])-4)

    ymin = max(0,int(a["y"])+4)
    ymax = min(h,int(b["y"])-4)

    region = np.zeros((h,w), dtype=bool)
    region[ymin:ymax,xmin:xmax] = True

    for x0,y0,x3,y3 in calibration.get("masks",[]):

        region[
            max(0,int(y0)):min(h,int(y3)+1),
            max(0,int(x0)):min(w,int(x3)+1)
        ] = False

    black = (
        (R < 100)
        & (G < 100)
        & (B < 100)
        & (np.abs(R-G) < 25)
        & (np.abs(G-B) < 25)
    )

    blue = (
        (B > 100)
        & (B-R > 45)
        & (B-G > 25)
    )

    # Remove pixels immediately adjacent to blue
    # pixels from the black candidate mask.
    black &= ~ndi.binary_dilation(
        blue,
        iterations=1,
    )

    curves = {}
    pixels = {}

    for name,mask in [
        ("without",black),
        ("with",blue),
    ]:

        mask &= region

        # Remove very small isolated components.
        labels,nlabels = ndi.label(
            mask,
            structure=np.ones((3,3)),
        )

        counts = np.bincount(labels.ravel())

        keep = counts >= 5
        keep[0] = False

        mask = keep[labels]

        selected = []

        for x in range(xmin,xmax):

            yy = np.flatnonzero(mask[:,x])

            if len(yy) == 0:
                continue

            groups = np.split(
                yy,
                np.where(np.diff(yy)>2)[0]+1,
            )

            # Reject ambiguous columns containing
            # disconnected candidate segments.
            if len(groups) != 1:
                continue

            selected.append([
                x,
                np.median(groups[0]),
            ])

        px = np.asarray(
            selected,
            dtype=float,
        ).reshape(-1,2)

        pixels[name] = px

        curves[name] = np.column_stack([
            np.polyval(cx,px[:,0]),
            np.polyval(cy,px[:,1]),
        ])

    return curves,pixels,cx,cy


def residuals(reference,model):

    if len(reference) == 0:
        return np.array([]),np.array([])

    t,A = reference.T
    tm,Am = model.T

    valid = (
        (t >= tm.min())
        & (t <= tm.max())
    )

    t = t[valid]
    A = A[valid]

    return t,A-np.interp(t,tm,Am)


def metrics(reference,model,window):

    t,r = residuals(reference,model)

    valid = (
        (t >= window[0])
        & (t <= window[1])
    )

    r = r[valid]

    return {
        "n":len(r),
        "rms":(
            float(np.sqrt(np.mean(r**2)))
            if len(r) else np.nan
        ),
        "maxabs":(
            float(np.max(np.abs(r)))
            if len(r) else np.nan
        ),
    }


def process(eid,calibration):

    directory = OUT / eid

    img = np.asarray(
        Image.open(
            EXAMPLES / f"{eid}.jpg"
        ).convert("RGB")
    )

    refs,pixels,cx,cy = digitize(
        img,calibration
    )

    models = {
        "without":load_curve(
            directory / f"{eid}_patched_0.csv"
        ),
        "with":load_curve(
            directory / f"{eid}_patched_1.csv"
        ),
    }

    row = np.loadtxt(
        directory / f"{eid}_input.dat"
    ).ravel()

    t0,tE = row[22],row[20]

    # Include both original and parallax peaks.
    peaks = [
        m[np.argmax(m[:,1]),0]
        for m in models.values()
    ]

    full_window = (0,3650)

    peak_window = (
        max(0,min(t0,*peaks)-3*tE),
        min(3650,max(t0,*peaks)+3*tE),
    )

    result = {
        "event":eid,
        "status":"REVIEW",
        "t0":t0,
        "tE":tE,
        "days_per_pixel":abs(cx[0]),
        "magnification_per_pixel":abs(cy[0]),
    }

    # Verify extracted pixels independently.
    fig,ax = plt.subplots(figsize=(14,10))
    ax.imshow(img)

    for name in ["without","with"]:

        px = pixels[name]

        ax.scatter(
            px[:,0],
            px[:,1],
            s=6,
            color=STYLES[name][1],
            label=name,
        )

        np.savetxt(
            directory / f"digitized_{name}.csv",
            refs[name],
            delimiter=",",
            header="time_days,magnification",
        )

    ax.legend()
    ax.set_title(f"{eid}: pixel extraction")
    fig.tight_layout()

    fig.savefig(
        directory / "digitization_audit.png",
        dpi=150,
    )

    plt.close(fig)

    # Numerical comparisons.
    for name in ["without","with"]:

        ref = refs[name]
        model = models[name]

        result[f"{name}_n_total"] = len(ref)

        for label,window in [
            ("full",full_window),
            ("peak",peak_window),
        ]:

            stat = metrics(
                ref,model,window
            )

            for k,v in stat.items():

                result[f"{name}_{k}_{label}"] = v

        imod = np.argmax(model[:,1])

        result[f"{name}_Amax_model"] = model[imod,1]
        result[f"{name}_tmax_model"] = model[imod,0]

        if len(ref):

            iref = np.argmax(ref[:,1])

            result[f"{name}_Amax_digitized"] = ref[iref,1]
            result[f"{name}_tmax_digitized"] = ref[iref,0]

        if result[f"{name}_n_peak"] < 5:
            result["status"] = "LOW_COVERAGE"

    # Full and peak comparisons.
    for label,window in [
        ("full",full_window),
        ("peak",peak_window),
    ]:

        fig,(ax,res) = plt.subplots(
            2,1,
            figsize=(13,8),
            sharex=True,
            gridspec_kw={
                "height_ratios":[3,1]
            },
        )

        for name in ["without","with"]:

            model = models[name]
            ref = refs[name]

            color,digcolor = STYLES[name]

            ax.plot(
                model[:,0],
                model[:,1],
                color=color,
                lw=1.6,
                ls="-" if name=="without" else "--",
                label=f"pyLIMA {name} parallax",
            )

            ax.scatter(
                ref[:,0],
                ref[:,1],
                color=digcolor,
                s=12,
                alpha=0.8,
                label=f"Sedighe {name} parallax",
            )

            t,r = residuals(ref,model)

            np.savetxt(
                directory / f"residuals_{name}.csv",
                np.column_stack([t,r]),
                delimiter=",",
                header="time_days,A_sedighe_minus_A_pylima",
            )

            res.scatter(
                t,r,
                color=digcolor,
                s=9,
                label=name,
            )

        ax.set_title(
            f"{eid}: Sedighe vs patched pyLIMA"
            f" — {result['status']}"
        )

        ax.set_ylabel("Magnification")
        ax.legend(fontsize=9)

        res.axhline(
            0,
            color="gray",
            ls=":",
        )

        res.set_ylabel("Sedighe − pyLIMA")
        res.set_xlabel("Time [days]")
        res.legend(fontsize=9)

        for axis in [ax,res]:

            axis.grid(alpha=0.2)
            axis.set_xlim(*window)

        # Scale Y axes using visible points only.
        values = []
        residual_values = []

        for name in ["without","with"]:

            for curve in [models[name],refs[name]]:

                visible = (
                    (curve[:,0]>=window[0])
                    & (curve[:,0]<=window[1])
                )

                values.extend(
                    curve[visible,1]
                )

            t,r = residuals(
                refs[name],models[name]
            )

            visible = (
                (t>=window[0])
                & (t<=window[1])
            )

            residual_values.extend(r[visible])

        if values:

            lo,hi = min(values),max(values)
            pad = max((hi-lo)*0.05,1e-6)
            ax.set_ylim(lo-pad,hi+pad)

        if residual_values:

            limit = max(
                np.max(np.abs(residual_values))*1.1,
                abs(cy[0]),
            )

            res.set_ylim(-limit,limit)

        fig.tight_layout()

        fig.savefig(
            directory / f"comparison_{label}.png",
            dpi=180,
        )

        plt.close(fig)

    print(
        eid,
        result["status"],
        f"N0={result['without_n_peak']}",
        f"N1={result['with_n_peak']}",
        f"RMS0={result['without_rms_peak']:.6g}",
        f"RMS1={result['with_rms_peak']:.6g}",
        flush=True,
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--events",
        nargs="+",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    calibration = json.loads(
        CALIBRATION.read_text()
    )

    images = sorted(
        EXAMPLES.glob("LC*.jpg"),
        key=lambda p:int(p.stem[2:]),
    )

    if args.events is not None:

        images = [
            p for p in images
            if int(p.stem[2:]) in args.events
        ]

    summary = []

    for i,image in enumerate(images,1):

        eid = image.stem

        print(
            f"[{i}/{len(images)}] {eid}",
            flush=True,
        )

        try:

            if eid not in calibration:

                raise ValueError(
                    "Missing calibration"
                )

            summary.append(
                process(eid,calibration[eid])
            )

        except Exception as exc:

            print("FAIL:",exc,flush=True)

            summary.append({
                "event":eid,
                "status":"FAIL",
                "error":str(exc),
            })

    df = pd.DataFrame(summary)

    filename = (
        "validation_summary.csv"
        if args.events is None
        else "validation_summary_test.csv"
    )

    df.to_csv(
        OUT / filename,
        index=False,
    )

    print("\nSTATUS:")
    print(df["status"].value_counts())

    print("\nSummary:",OUT / filename)


if __name__ == "__main__":
    main()
