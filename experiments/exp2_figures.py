"""Experiment 2 figures in the style of experiment 1 (from the saved CSV, no model needed).
    python experiments/exp2_figures.py
"""
import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import load
from utils import DL_OUTPUT_ROOT, gps_to_metres

OUT = DL_OUTPUT_ROOT / "exp2_dinov2"
METHODS = {"resnet18": "ResNet18", "dinov2": "DINOv2 ViT-S/14"}

split, meta, _ = load()
w = pd.read_csv(OUT / "per_image_change.csv", encoding="utf-8-sig")
centre = meta.loc[split["train"], ["latitude", "longitude"]].mean()


def xy(names):
    d = meta.loc[list(names)]
    return gps_to_metres(d["latitude"], d["longitude"], centre["latitude"], centre["longitude"])


train_x, train_y = xy(split["train"])
true_x, true_y = xy(w["query"])

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
for ax, (key, label) in zip(axes, METHODS.items()):
    px, py = xy(w[f"neighbour_{key}"])
    ax.scatter(train_x, train_y, s=8, c="lightgray", label="train photos")
    for i in range(len(w)):
        ax.plot([true_x[i], px[i]], [true_y[i], py[i]], c="tab:red", lw=0.6)
    ax.scatter(true_x, true_y, s=18, c="tab:green", label="val true")
    ax.scatter(px, py, s=18, c="tab:red", label="val predicted")
    ax.set_title(f"{label}: median {np.median(w[f'error_{key}']):.1f} m")
    ax.set_xlabel("x east (m)")
    ax.set_aspect("equal")
axes[0].set_ylabel("y north (m)")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "val_map_pred_vs_true.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.arange(0, w[[f"error_{k}" for k in METHODS]].to_numpy().max() + 5, 5)
ax.hist([w[f"error_{k}"] for k in METHODS], bins=bins, label=list(METHODS.values()))
ax.set_xlabel("validation error (m)")
ax.set_ylabel("photos")
ax.set_title("Validation error histogram (KNN k=1, 5 m bins)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "val_error_hist.png", dpi=150)
plt.close(fig)
