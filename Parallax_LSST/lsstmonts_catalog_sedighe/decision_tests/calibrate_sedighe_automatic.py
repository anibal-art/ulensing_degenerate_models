#!/usr/bin/env python3

import os
import re
import csv
import json
import io
import subprocess
import tempfile
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

EXAMPLES = ROOT / "decision_tests/results/sedighe_examples"
OUTPUT = ROOT / "decision_tests/results/sedighe_validation"

OUTPUT.mkdir(parents=True, exist_ok=True)

TESSERACT = os.environ.get("TESSERACT_BIN", "tesseract")


def consecutive_groups(indices):

    indices = np.asarray(indices)

    if len(indices) == 0:
        return []

    return np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1,
    )


def find_plot_box(img):

    h, w = img.shape[:2]

    dark = np.max(img, axis=2) < 125

    # Identify long horizontal and vertical lines.
    horizontal = ndi.binary_opening(
        ndi.binary_closing(
            dark,
            structure=np.ones((1, 7)),
        ),
        structure=np.ones((1, max(20, w//3))),
    )

    vertical = ndi.binary_opening(
        ndi.binary_closing(
            dark,
            structure=np.ones((7, 1)),
        ),
        structure=np.ones((max(20, h//3), 1)),
    )

    ys = np.flatnonzero(
        horizontal.sum(axis=1) > 0.30*w
    )

    xs = np.flatnonzero(
        vertical.sum(axis=0) > 0.30*h
    )

    yg = consecutive_groups(ys)
    xg = consecutive_groups(xs)

    yc = [int(np.median(g)) for g in yg]
    xc = [int(np.median(g)) for g in xg]

    if len(yc) < 2 or len(xc) < 2:
        raise ValueError("Could not identify plot borders")

    left, right = min(xc), max(xc)
    top, bottom = min(yc), max(yc)

    if right-left < 0.4*w:
        raise ValueError("Invalid plot width")

    if bottom-top < 0.4*h:
        raise ValueError("Invalid plot height")

    return left, right, top, bottom


def recognize(img, box, psm=11):

    x0, y0, x1, y1 = map(int, box)

    crop = Image.fromarray(
        img[y0:y1, x0:x1]
    ).convert("L")

    scale = 3

    crop = crop.resize(
        (crop.width*scale, crop.height*scale),
        Image.Resampling.LANCZOS,
    )

    with tempfile.TemporaryDirectory() as tmp:

        path = Path(tmp) / "crop.png"
        crop.save(path)

        result = subprocess.run(
            [
                TESSERACT,
                str(path),
                "stdout",
                "--psm", str(psm),
                "tsv",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

    words = []

    for row in csv.DictReader(
        io.StringIO(result.stdout),
        delimiter="\t",
    ):

        text = row.get("text", "").strip()

        if not text:
            continue

        if float(row["conf"]) < 30:
            continue

        left = x0 + int(row["left"])/scale
        top = y0 + int(row["top"])/scale

        width = int(row["width"])/scale
        height = int(row["height"])/scale

        words.append({
            "text": text,
            "x": left + width/2,
            "y": top + height/2,
            "box": [
                left,
                top,
                left+width,
                top+height,
            ],
        })

    return words


def numeric_labels(words, axis):

    result = []

    for word in words:

        text = (
            word["text"]
            .replace(",", ".")
            .replace("−", "-")
        )

        if not re.fullmatch(
            r"[-+]?\d+(?:\.\d+)?",
            text,
        ):
            continue

        value = float(text)

        result.append([
            word[axis],
            value,
        ])

    return np.asarray(result, dtype=float).reshape(-1, 2)


def fit_axis(points, sign, pixel_limits):

    if len(points) < 3:
        raise ValueError("Fewer than 3 recognized ticks")

    pixels, values = points.T

    best = None

    # Robust linear calibration based only on tick labels.
    for i, j in combinations(range(len(points)), 2):

        dp = pixels[j]-pixels[i]

        if abs(dp) < 20:
            continue

        slope = (values[j]-values[i])/dp

        if slope*sign <= 0:
            continue

        intercept = values[i]-slope*pixels[i]

        errors = np.abs(
            values-(slope*pixels+intercept)
        )/abs(slope)

        good = errors < 8

        if good.sum() < 3:
            continue

        coverage = np.ptp(pixels[good])

        score = (
            int(good.sum()),
            coverage,
            -np.mean(errors[good]),
        )

        if best is None or score > best[0]:

            best = (score, good)

    if best is None:
        raise ValueError("No consistent linear axis calibration")

    good = best[1]

    if np.ptp(pixels[good]) < 0.3*np.ptp(pixel_limits):
        raise ValueError("Insufficient tick coverage")

    coeff = np.polyfit(
        pixels[good],
        values[good],
        1,
    )

    residual_pixels = np.abs(
        np.polyval(coeff, pixels[good])-values[good]
    )/abs(coeff[0])

    if np.max(residual_pixels) > 8:
        raise ValueError("Excessive calibration residual")

    return coeff, points[good]


def legend_masks(img, box):

    words = recognize(img, box)

    masks = []

    for word in words:

        text = word["text"].lower()

        if any(
            key in text
            for key in ["lensing", "parallax", "legend"]
        ):

            x0, y0, x1, y1 = word["box"]

            # Exclude legend text and adjacent line samples.
            masks.append([
                max(box[0], x0-100),
                max(box[1], y0-8),
                min(box[2], x1+200),
                min(box[3], y1+8),
            ])

    return masks


def process(path):

    img = np.asarray(
        Image.open(path).convert("RGB")
    )

    h, w = img.shape[:2]

    left, right, top, bottom = find_plot_box(img)

    xwords = recognize(
        img,
        (
            max(0, left-70),
            bottom+2,
            min(w, right+70),
            min(h, bottom+95),
        ),
        psm=11,
    )

    ywords = recognize(
        img,
        (
            max(0, left-150),
            max(0, top-35),
            left-2,
            min(h, bottom+35),
        ),
        psm=11,
    )

    xp = numeric_labels(xwords, "x")
    yp = numeric_labels(ywords, "y")

    cx, xgood = fit_axis(
        xp,
        sign=1,
        pixel_limits=[left, right],
    )

    cy, ygood = fit_axis(
        yp,
        sign=-1,
        pixel_limits=[top, bottom],
    )

    xlimits = np.polyval(cx, [left, right])
    ylimits = np.polyval(cy, [bottom, top])

    print("  X axis:", xlimits)
    print("  Y axis:", ylimits)
    print("  X ticks:", xgood.tolist())
    print("  Y ticks:", ygood.tolist())

    # Build the same calibration format expected
    # by digitize_all_sedighe_examples.py.

    points = [
        {"x": left, "y": top, "value": None},
        {"x": right, "y": bottom, "value": None},
        {
            "x": left,
            "y": bottom,
            "value": float(xlimits[0]),
        },
        {
            "x": right,
            "y": bottom,
            "value": float(xlimits[1]),
        },
        {
            "x": left,
            "y": bottom,
            "value": float(ylimits[0]),
        },
        {
            "x": left,
            "y": top,
            "value": float(ylimits[1]),
        },
    ]

    masks = legend_masks(
        img,
        (left, top, right, bottom),
    )

    # Save an independent calibration audit.
    event_out = OUTPUT / path.stem
    event_out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 10))

    ax.imshow(img)

    ax.plot(
        [left, right, right, left, left],
        [top, top, bottom, bottom, top],
        color="red",
        lw=1.5,
    )

    for pixel, value in xgood:

        ax.scatter(pixel, bottom, color="lime", s=30)

        ax.text(
            pixel, bottom-20,
            f"{value:g}",
            color="red",
            ha="center",
        )

    for pixel, value in ygood:

        ax.scatter(left, pixel, color="lime", s=30)

        ax.text(
            left+20, pixel,
            f"{value:g}",
            color="red",
        )

    for x0, y0, x1, y1 in masks:

        ax.add_patch(
            plt.Rectangle(
                (x0, y0),
                x1-x0,
                y1-y0,
                color="orange",
                alpha=0.25,
            )
        )

    ax.set_title(f"{path.stem}: automatic calibration")

    fig.tight_layout()

    fig.savefig(
        event_out / "calibration_audit.png",
        dpi=150,
    )

    plt.close(fig)

    return {
        "points": points,
        "masks": masks,
        "x_tick_count": len(xgood),
        "y_tick_count": len(ygood),
        "method": "automatic_ocr",
    }


def main():

    calibration = {}
    summary = []

    images = sorted(
        EXAMPLES.glob("LC*.jpg"),
        key=lambda p: int(p.stem[2:]),
    )

    for index, path in enumerate(images, 1):

        print(
            f"\n[{index}/{len(images)}] {path.stem}",
            flush=True,
        )

        try:

            result = process(path)

            calibration[path.stem] = result

            summary.append({
                "event": path.stem,
                "status": "REVIEW",
                "error": "",
            })

            print("CALIBRATION OK", flush=True)

        except Exception as exc:

            summary.append({
                "event": path.stem,
                "status": "FAIL",
                "error": str(exc),
            })

            print("FAIL:", exc, flush=True)

    path = OUTPUT / "sedighe_calibration.json"

    path.write_text(
        json.dumps(calibration, indent=2)
    )

    with (
        OUTPUT / "calibration_summary.csv"
    ).open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["event", "status", "error"],
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nTOTAL:", len(images))
    print("CALIBRATED:", len(calibration))
    print("FAILED:", len(images)-len(calibration))
    print("Saved:", path)


if __name__ == "__main__":
    main()
