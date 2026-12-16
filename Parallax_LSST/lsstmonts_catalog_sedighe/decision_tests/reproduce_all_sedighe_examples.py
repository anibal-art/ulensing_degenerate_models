#!/usr/bin/env python3

from concurrent.futures import ThreadPoolExecutor
import argparse
import ast
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TESTS = ROOT / "decision_tests"

EXAMPLES = TESTS / "results/sedighe_examples"

OUTPUT = TESTS / "results/sedighe_validation"

CATALOG = ROOT.parent / "data_sedighe/MONTsave.dat"

TEMPLATE = TESTS / "reproduce_sedighe_patched_2500.py"


def read_catalog():

    rows = {}

    with CATALOG.open() as f:

        for lineno, line in enumerate(f, 1):

            fields = line.split()

            if not fields:
                continue

            if len(fields) != 104:
                raise ValueError(
                    f"Line {lineno}: "
                    f"{len(fields)} columns instead of 104"
                )

            eid = int(float(fields[0]))

            if eid in rows:
                raise ValueError(f"Duplicate Counter: {eid}")

            rows[eid] = line.strip()

    return rows


def create_script(eid, catalog_row, event_out):

    text = TEMPLATE.read_text()

    # Reuse the validated simulation.
    text = text.replace("2500", str(eid))

    # Isolate all outputs.
    text = text.replace(
        "sedighe_examples",
        f"sedighe_validation/LC{eid}",
    )

    # Locate the existing catalogue loader.
    tree = ast.parse(text)

    parents = {}

    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load_one_catalog_row"
    ]

    if len(calls) != 1:
        raise RuntimeError(
            f"Expected one catalogue loader, found {len(calls)}"
        )

    statement = calls[0]

    while not isinstance(statement, ast.stmt):
        statement = parents[statement]

    lines = text.splitlines(keepends=True)

    idx = statement.lineno - 1

    indent = " " * statement.col_offset

    # Replace the example row before the loader reads it.
    injection = [
        "from pathlib import Path",
        f"assert Path(out).resolve() == Path({str(event_out)!r}).resolve()",
        f"_catalog_row = {catalog_row!r}",
        f"_input = Path(out) / 'LC{eid}_input.dat'",
        "_input.write_text(_catalog_row + '\\n')",
        f"print('CATALOG COUNTER:', {eid})",
    ]

    lines[idx:idx] = [
        indent + line + "\n"
        for line in injection
    ]

    text = "".join(lines)

    # Verify that the loader actually recovered
    # the requested catalogue row.
    marker = "row_transformed = transform_catalog_parameters("

    if marker not in text:
        raise RuntimeError("Transformation call not found")

    checks = '''
_catalog_values = np.array(
    _catalog_row.split(), dtype=float
)

np.testing.assert_allclose(
    [
        float(base["l_deg"]),
        float(base["b_deg"]),
        row["t0"]-origin_jd,
        row["tE"],
        row["u0"],
        row["rho"],
        np.hypot(row["piEN"],row["piEE"]),
    ],
    [
        _catalog_values[5],
        _catalog_values[4],
        _catalog_values[22],
        _catalog_values[20],
        _catalog_values[25],
        _catalog_values[29],
        _catalog_values[28],
    ],
    rtol=1e-7,
    atol=1e-7,
)

print("PASS: catalogue row verified")

'''

    text = text.replace(
        marker,
        checks + marker,
        1,
    )

    # Use a complete survey grid plus dense sampling
    # around the original and transformed events.

    start = text.index("t = np.arange(")
    stop = text.index("jd = t+origin_jd", start)

    text = text[:start] + '''
grids = [np.linspace(0,3650,7301)]

for parameters in [row,row_transformed]:

    center = parameters["t0"]-origin_jd
    width = 5*parameters["tE"]

    left = max(0,center-width)
    right = min(3650,center+width)

    if right > left:
        grids.append(np.linspace(left,right,4001))

t = np.unique(np.concatenate(grids))

''' + text[stop:]

    compile(text, f"LC{eid}", "exec")

    return text


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--events",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--workers", type=int, default=1
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be >= 1")


    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = read_catalog()

    images = {}

    for image in EXAMPLES.glob("LC*.jpg"):

        match = re.fullmatch(
            r"LC(\d+)", image.stem
        )

        if match:
            images[int(match.group(1))] = image

    ids = sorted(images)

    if args.events is not None:
        ids = args.events

    print("Catalogue rows:", len(rows))
    print("Original images:", len(images))
    print("Requested events:", len(ids))

    summary = []

    def run_one(item):

        number, eid = item
        summary = []

        print(
            f"\n[{number}/{len(ids)}] LC{eid}",
            flush=True,
        )

        event_out = OUTPUT / f"LC{eid}"

        event_out.mkdir(
            parents=True,
            exist_ok=True,
        )

        log = event_out / "simulation.log"

        try:

            if eid not in rows:
                raise KeyError("Counter not found")

            if eid not in images:
                raise FileNotFoundError("Original image missing")

            products = [
                event_out / f"LC{eid}_patched_0.csv",
                event_out / f"LC{eid}_patched_1.csv",
                event_out / f"LC{eid}_patched.png",
            ]

            if (
                args.resume
                and all(p.is_file() for p in products)
                and log.is_file()
                and "PASS: original pyLIMA method restored"
                in log.read_text()
            ):

                print("SKIP: already completed")

                summary.append({
                    "event": eid,
                    "status": "SKIP",
                    "error": "",
                })

                return summary[0]

            text = create_script(
                eid,
                rows[eid],
                event_out,
            )

            env = os.environ.copy()

            env["LRT_CONFIG"] = str(
                event_out / "diagnostic_config.json"
            )

            env["PYTHONPATH"] = os.pathsep.join([
                str(ROOT / "lrt_engine"),
                str(TESTS),
                env.get("PYTHONPATH",""),
            ])

            # Store the exact generated script for reproducibility.
            generated = event_out / "simulation_source.py"
            generated.write_text(text)

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                prefix=f"_batch_LC{eid}_",
                dir=TESTS,
                delete=False,
            ) as f:

                f.write(text)
                script = Path(f.name)

            try:

                with log.open("w") as f:

                    result = subprocess.run(
                        [sys.executable, "-u", str(script)],
                        cwd=ROOT,
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )

            finally:
                script.unlink(missing_ok=True)

            if result.returncode != 0:

                print(log.read_text()[-2500:])

                raise RuntimeError(
                    f"Simulation failed: {result.returncode}"
                )

            if not all(p.is_file() for p in products):
                raise RuntimeError("Missing output files")

            summary.append({
                "event": eid,
                "status": "PASS",
                "error": "",
            })

            print("PASS", flush=True)

        except Exception as exc:

            summary.append({
                "event": eid,
                "status": "FAIL",
                "error": str(exc),
            })

            print("FAIL:", exc, flush=True)

        return summary[0]

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        summary = list(
            executor.map(
                run_one,
                enumerate(ids, 1),
            )
        )

    path = OUTPUT / "simulation_summary.csv"

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["event","status","error"],
        )

        writer.writeheader()
        writer.writerows(summary)

    for status in ["PASS","SKIP","FAIL"]:

        print(
            status,
            sum(r["status"] == status for r in summary),
        )

    print("Summary:", path)

    if any(r["status"] == "FAIL" for r in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
