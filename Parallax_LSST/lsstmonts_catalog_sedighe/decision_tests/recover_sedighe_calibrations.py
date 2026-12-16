#!/usr/bin/env python3

import json
import csv
from pathlib import Path

import numpy as np

import calibrate_sedighe_automatic as cal

OUT = cal.OUTPUT
EXAMPLES = cal.EXAMPLES

path = OUT / "sedighe_calibration.json"

calibrations = json.loads(path.read_text())

backup = OUT / "sedighe_calibration_initial.json"

if not backup.exists():
    backup.write_text(path.read_text())

original_recognize = cal.recognize

missing = [
    p.stem
    for p in EXAMPLES.glob("LC*.jpg")
    if p.stem not in calibrations
]

print("Existing calibrations:", len(calibrations))
print("Missing:", missing)

for eid in missing:

    print(f"\nRecovering {eid}", flush=True)

    for mode in [6, 3, 12, 4,  sparse := 11]:

        def recognize(img, box, psm=11):
            return original_recognize(
                img, box, psm=mode
            )

        cal.recognize = recognize

        try:

            result = cal.process(
                EXAMPLES / f"{eid}.jpg"
            )

            result["ocr_psm"] = mode
            calibrations[eid] = result

            print(f"PASS: PSM={mode}")
            break

        except Exception as exc:

            print(f"PSM={mode}: {exc}")

    cal.recognize = original_recognize

path.write_text(
    json.dumps(calibrations, indent=2)
)

images = sorted(
    EXAMPLES.glob("LC*.jpg"),
    key=lambda p: int(p.stem[2:]),
)

with (OUT / "calibration_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["event", "status", "error"],
    )

    writer.writeheader()

    for image in images:

        ok = image.stem in calibrations

        writer.writerow({
            "event": image.stem,
            "status": "REVIEW" if ok else "FAIL",
            "error": "" if ok else "OCR calibration failed",
        })

print("\nCALIBRATED:", len(calibrations))
print("FAILED:", len(images)-len(calibrations))
