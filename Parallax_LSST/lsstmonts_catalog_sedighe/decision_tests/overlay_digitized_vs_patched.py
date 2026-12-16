from pathlib import Path
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path("decision_tests/results/sedighe_examples")


def load_curve(path):
    with open(path) as f:
        commented_header = f.readline().startswith("#")
    df = pd.read_csv(
        path,
        comment="#",
        header=None if commented_header else 0,
    )
    if df.shape[1] < 2:
        raise ValueError(f"{path} no tiene al menos 2 columnas")
    x = np.asarray(df.iloc[:, 0], float)
    y = np.asarray(df.iloc[:, 1], float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def find_first(patterns):
    for pat in patterns:
        matches = sorted(OUT.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "No encontré ningún archivo con patrones:\n  - "
        + "\n  - ".join(patterns)
    )


def rms_on_overlap(x_ref, y_ref, x_model, y_model):
    xmin = max(np.min(x_ref), np.min(x_model))
    xmax = min(np.max(x_ref), np.max(x_model))
    m = (x_ref >= xmin) & (x_ref <= xmax)
    if np.sum(m) < 3:
        return np.nan
    y_model_i = np.interp(x_ref[m], x_model, y_model)
    return np.sqrt(np.mean((y_ref[m] - y_model_i) ** 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", type=int, required=True)
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    args = parser.parse_args()

    eid = args.event

    # Digitized Sedighe curves
    f_dig_no = find_first([
        f"LC{eid}_Sedighe_without_digitized.csv",
        f"LC{eid}_ref_black_digitized.csv",
    ])

    f_dig_par = find_first([
        f"LC{eid}_Sedighe_with_digitized.csv",
        f"LC{eid}_ref_blue_digitized.csv",
    ])

    f_no = OUT / f"LC{eid}_patched_0.csv"
    f_patch = OUT / f"LC{eid}_patched_1.csv"

    for path in [f_no, f_patch]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Usando archivos:")
    print("  Digitized no parallax :", f_dig_no)
    print("  Digitized with parallax:", f_dig_par)
    print("  Model no parallax     :", f_no)
    print("  Model Sedighe provider:", f_patch)

    t_dig_no, A_dig_no = load_curve(f_dig_no)
    t_dig_par, A_dig_par = load_curve(f_dig_par)
    t_no, A_no = load_curve(f_no)
    t_patch, A_patch = load_curve(f_patch)

    rms_no = rms_on_overlap(t_dig_no, A_dig_no, t_no, A_no)
    rms_par = rms_on_overlap(t_dig_par, A_dig_par, t_patch, A_patch)

    print("\nRMS differences")
    print(f"  digitized no-parallax vs model no-parallax     = {rms_no:.8f}")
    print(f"  digitized parallax    vs model Sedighe-provider = {rms_par:.8f}")

    # Peak window if not provided
    if args.xmin is None or args.xmax is None:
        ipeak = np.argmax(A_patch)
        tpeak = t_patch[ipeak]
        width = 4.0 * max(1.0, (np.max(t_patch) - np.min(t_patch)) / 20.0)
        xmin = tpeak - width
        xmax = tpeak + width
    else:
        xmin = args.xmin
        xmax = args.xmax

    # ---------- FULL FIGURE ----------
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(t_no, A_no, color="black", lw=2.2, label="pyLIMA without parallax")
    ax.plot(t_patch, A_patch, color="royalblue", lw=2.2, ls="--",
            label="pyLIMA + Sedighe orbital provider")

    ax.scatter(t_dig_no, A_dig_no, s=12, color="gray", alpha=0.65,
               label="Sedighe without parallax (digitized)")
    ax.scatter(t_dig_par, A_dig_par, s=12, color="deepskyblue", alpha=0.65,
               label="Sedighe with parallax (digitized)")

    ax.set_title(f"LC{eid} — digitized Sedighe vs patched pyLIMA")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Magnification")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    txt = (
        f"RMS(no parallax) = {rms_no:.4e}\n"
        f"RMS(parallax) = {rms_par:.4e}"
    )
    ax.text(
        0.02, 0.98, txt,
        transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9)
    )

    out_full = OUT / f"LC{eid}_digitized_vs_patched_full.png"
    fig.tight_layout()
    fig.savefig(out_full, dpi=200)
    plt.close(fig)

    # ---------- PEAK FIGURE ----------
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(t_no, A_no, color="black", lw=2.2, label="pyLIMA without parallax")
    ax.plot(t_patch, A_patch, color="royalblue", lw=2.2, ls="--",
            label="pyLIMA + Sedighe orbital provider")

    ax.scatter(t_dig_no, A_dig_no, s=18, color="gray", alpha=0.75,
               label="Sedighe without parallax (digitized)")
    ax.scatter(t_dig_par, A_dig_par, s=18, color="deepskyblue", alpha=0.75,
               label="Sedighe with parallax (digitized)")

    ax.set_xlim(xmin, xmax)

    all_y = []
    for x, y in [(t_no, A_no), (t_patch, A_patch), (t_dig_no, A_dig_no), (t_dig_par, A_dig_par)]:
        m = (x >= xmin) & (x <= xmax)
        if np.any(m):
            all_y.append(y[m])

    if all_y:
        yy = np.concatenate(all_y)
        pad = 0.05 * (np.max(yy) - np.min(yy) + 1e-12)
        ax.set_ylim(np.min(yy) - pad, np.max(yy) + pad)

    ax.set_title(f"LC{eid} — peak comparison")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel("Magnification")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    out_peak = OUT / f"LC{eid}_digitized_vs_patched_peak.png"
    fig.tight_layout()
    fig.savefig(out_peak, dpi=200)
    plt.close(fig)

    print("\nSaved:")
    print(out_full)
    print(out_peak)


if __name__ == "__main__":
    main()
