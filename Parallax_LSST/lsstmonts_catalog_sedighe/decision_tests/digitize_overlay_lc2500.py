from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("decision_tests/results/sedighe_examples")

img_path = out / "LC2500.jpg"
csv_no  = out / "LC2500_Without_parallax.csv"
csv_old = out / "LC2500_With_parallax.csv"
csv_new = out / "LC2500_Transformed_parallax.csv"

def load_curve(path):
    df = pd.read_csv(path, comment="#")
    return np.asarray(df.iloc[:, 0], float), np.asarray(df.iloc[:, 1], float)

t_no,  A_no  = load_curve(csv_no)
t_old, A_old = load_curve(csv_old)
t_new, A_new = load_curve(csv_new)

img = np.array(Image.open(img_path).convert("RGB"))

# Calibración aproximada para ESTA figura
x0, x1 = 151, 1378
y0, y1 = 114, 910
plot = img[y0:y1, x0:x1]

R = plot[:, :, 0].astype(int)
G = plot[:, :, 1].astype(int)
B = plot[:, :, 2].astype(int)

legend_mask = np.ones(plot.shape[:2], dtype=bool)
legend_mask[:230, :420] = False

blue_mask = (
    (B > 140) &
    (B - R > 60) &
    (B - G > 40) &
    legend_mask
)

black_mask = (
    (R < 80) & (G < 80) & (B < 80) &
    legend_mask
)

def px_to_time(px):
    return 3650.0 * px / (x1 - x0 - 1)

# y=812 -> A=1.0
# y=149 -> A=3.77
y_ref1, A_ref1 = 812 - y0, 1.0
y_ref2, A_ref2 = 149 - y0, 3.77
m = (A_ref2 - A_ref1) / (y_ref2 - y_ref1)

def py_to_A(py):
    return A_ref1 + m * (py - y_ref1)

def extract_curve(mask):
    xs, ys = [], []
    for j in range(mask.shape[1]):
        rows = np.where(mask[:, j])[0]
        if len(rows) == 0:
            continue
        xs.append(j)
        ys.append(np.median(rows))
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    return px_to_time(xs), py_to_A(ys)

t_ref_black, A_ref_black = extract_curve(black_mask)
t_ref_blue,  A_ref_blue  = extract_curve(blue_mask)

sel_b = (
    (t_ref_black >= 2700) & (t_ref_black <= 2860) &
    (A_ref_black >= 0.9) & (A_ref_black <= 4.2)
)
sel_u = (
    (t_ref_blue >= 2700) & (t_ref_blue <= 2860) &
    (A_ref_blue >= 0.9) & (A_ref_blue <= 4.2)
)

t_ref_black, A_ref_black = t_ref_black[sel_b], A_ref_black[sel_b]
t_ref_blue,  A_ref_blue  = t_ref_blue[sel_u],  A_ref_blue[sel_u]

pd.DataFrame({
    "time_days": t_ref_black,
    "magnification": A_ref_black
}).to_csv(out / "LC2500_ref_black_digitized.csv", index=False)

pd.DataFrame({
    "time_days": t_ref_blue,
    "magnification": A_ref_blue
}).to_csv(out / "LC2500_ref_blue_digitized.csv", index=False)

def make_plot(xlim, fname):
    plt.figure(figsize=(12, 6))
    plt.plot(t_ref_black, A_ref_black, color="gray", lw=3, alpha=0.8,
             label="Sedighe lensing (digitized)")
    plt.plot(t_ref_blue, A_ref_blue, color="deepskyblue", lw=3, alpha=0.8,
             label="Sedighe lensing+parallax (digitized)")

    plt.plot(t_no,  A_no,  color="black", lw=2, label="pyLIMA without parallax")
    plt.plot(t_old, A_old, color="blue", lw=2, ls="--", label="pyLIMA with parallax")
    plt.plot(t_new, A_new, color="red", lw=2, label="pyLIMA transformed parallax")

    plt.xlim(*xlim)
    plt.ylim(0.95, 4.0)
    plt.xlabel("Time [days]")
    plt.ylabel("Magnification")
    plt.grid(alpha=0.2)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=200)
    plt.close()

make_plot((0, 3650),  "LC2500_overlay_full.png")
make_plot((2770, 2860), "LC2500_overlay_peak.png")

print("Saved:")
for name in [
    "LC2500_ref_black_digitized.csv",
    "LC2500_ref_blue_digitized.csv",
    "LC2500_overlay_full.png",
    "LC2500_overlay_peak.png",
]:
    print(out / name)
