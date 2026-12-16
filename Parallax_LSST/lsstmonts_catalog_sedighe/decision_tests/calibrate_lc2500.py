from pathlib import Path
from PIL import Image
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("decision_tests/results/sedighe_examples")

img = np.asarray(
    Image.open(out / "LC2500.jpg").convert("RGB")
)

h, w = img.shape[:2]

print("Image dimensions:", w, h)

fig, ax = plt.subplots(figsize=(20, 15))

ax.imshow(img)

ax.set_xticks(np.arange(0, w, 100))
ax.set_yticks(np.arange(0, h, 100))

ax.set_xticks(np.arange(0, w, 25), minor=True)
ax.set_yticks(np.arange(0, h, 25), minor=True)

ax.grid(
    which="major",
    color="red",
    alpha=0.55,
    linewidth=0.8,
)

ax.grid(
    which="minor",
    color="red",
    alpha=0.18,
    linewidth=0.4,
)

ax.tick_params(
    top=True,
    labeltop=True,
    right=True,
    labelright=True,
)

ax.set_xlabel("Pixel X")
ax.set_ylabel("Pixel Y")

ax.set_xlim(0, w-1)
ax.set_ylim(h-1, 0)

fig.tight_layout()

fig.savefig(
    out / "LC2500_calibration_grid.png",
    dpi=180,
)

plt.close(fig)

print("Saved:", out / "LC2500_calibration_grid.png")
