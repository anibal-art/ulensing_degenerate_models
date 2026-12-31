#!/usr/bin/env python3
"""
Materialize the H5 light curves of one chunk of a configured sample, without fitting.

The rows are the config's selection.catalog_rows_file (read through
lrt_engine/materialize.sample_rows()); each row is simulated with
lrt_engine/materialize.materialize_event(row, out_dir, generating_model=...),
the same function the production runners use, so an H5 is identical whichever
script writes it (the photometric-noise seed is the catalogue row).

Used by the blind fit policy (blind_policy/blind_fit_policy_one_event.py), which
reads the H5 files and runs its own fits, including the truth-started comparison.

Outputs, under --out-dir:
  h5/Event_<row>.h5
  status/chunk_<chunk>.csv     one line per row: catalog_row, status, h5_path, wall_s
  h5_lists/chunk_<chunk>.txt   materialized H5 paths of the chunk, one per line

Resumable: a row already recorded as materialized, with its H5 on disk, is skipped.

Example (pilot of 500 random rows of the H0 null sample, 10 chunks):
  python production/materialize_rows_chunk.py \
      --config configs/production/LRT_TWO_FIT_V2_MONTSAVE2_H0NULL.json \
      --generating-model H0 --sample-n 500 --seed 20261231 \
      --chunk 0 --nchunks 10 --out-dir $OUT
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True, help="production config; its catalog_rows_file defines the rows")
ap.add_argument("--generating-model", required=True, choices=["H0", "H1"])
ap.add_argument("--out-dir", required=True)
ap.add_argument("--chunk", type=int, required=True, help="0-based chunk index")
ap.add_argument("--nchunks", type=int, required=True)
ap.add_argument("--sample-n", type=int, default=0, help="random subset of this many rows (0 = all rows)")
ap.add_argument("--seed", type=int, default=20261231, help="seed of the random subset")
args = ap.parse_args()

if not 0 <= args.chunk < args.nchunks:
    raise SystemExit(f"--chunk must be in [0, {args.nchunks})")

config_path = Path(os.path.expandvars(os.path.expanduser(args.config))).resolve()
if not config_path.is_file():
    raise SystemExit(f"config not found: {config_path}")
missing = sorted(n for n in set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", config_path.read_text()))
                 if not os.environ.get(n))
if missing:
    raise SystemExit(f"unset environment variables used by the config: {missing}")

# Same bootstrap as production/run_lrt_two_fit_chunk.py: roman_rubin and lrt_engine
# on sys.path, LRT_CONFIG set before lrt_engine is imported.
sys.path.insert(0, os.environ["ROMAN_RUBIN_DIR"])
sys.path.insert(0, str(PROJECT_DIR / "lrt_engine"))
os.environ["LRT_CONFIG"] = str(config_path)

from materialize import materialize_event, preload_catalog_window, sample_rows  # noqa: E402
import simulation.simulate_event as _sim  # noqa: E402

_rr_expected = Path(os.environ["ROMAN_RUBIN_DIR"]).resolve()
_rr_loaded = Path(_sim.__file__).resolve().parents[1]
if _rr_loaded != _rr_expected:
    raise SystemExit(f"roman_rubin imported from {_rr_loaded}, expected ROMAN_RUBIN_DIR={_rr_expected}")

rows = sample_rows()
if rows is None:
    raise SystemExit("the config has no selection.catalog_rows_file: no sample to materialize")
rows = np.array(sorted(rows), dtype=int)
if args.sample_n:
    if args.sample_n > len(rows):
        raise SystemExit(f"--sample-n {args.sample_n} exceeds the {len(rows)} rows of the sample")
    rows = np.sort(np.random.default_rng(args.seed).choice(rows, size=args.sample_n, replace=False))
mine = np.array_split(rows, args.nchunks)[args.chunk]

out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_dir))).resolve()
h5_dir, status_dir, list_dir = out_dir / "h5", out_dir / "status", out_dir / "h5_lists"
for d in (h5_dir, status_dir, list_dir):
    d.mkdir(parents=True, exist_ok=True)
status_path = status_dir / f"chunk_{args.chunk:04d}.csv"
list_path = list_dir / f"chunk_{args.chunk:04d}.txt"

done = {}
if status_path.is_file():
    with status_path.open() as fh:
        for rec in csv.DictReader(fh):
            if rec["status"] == "materialized" and Path(rec["h5_path"]).is_file():
                done[int(rec["catalog_row"])] = rec["h5_path"]

print(f"[chunk {args.chunk}/{args.nchunks}] {len(mine)} rows, {len(done)} already materialized, "
      f"generating_model={args.generating_model}, config={config_path.name}", flush=True)

todo = [int(r) for r in mine if int(r) not in done]
if todo:
    preload_catalog_window(min(todo), max(todo) + 1)

new_file = not status_path.is_file()
with status_path.open("a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["catalog_row", "status", "h5_path", "wall_s"])
    if new_file:
        w.writeheader()
    for row in todo:
        w0 = time.time()
        try:
            res = materialize_event(row, str(h5_dir), generating_model=args.generating_model)
            status, h5 = res["status"], res.get("h5_path", "")
        except Exception as exc:
            status, h5 = f"error: {type(exc).__name__}: {exc}", ""
        w.writerow({"catalog_row": row, "status": status, "h5_path": h5, "wall_s": round(time.time() - w0, 3)})
        fh.flush()
        if status == "materialized":
            done[row] = h5
        else:
            print(f"[row {row}] {status}", flush=True)

list_path.write_text("".join(f"{done[r]}\n" for r in sorted(done)))
n_bad = len(mine) - len(done)
print(f"[chunk {args.chunk}] materialized {len(done)} of {len(mine)} rows; not materialized {n_bad}; "
      f"list -> {list_path}", flush=True)
