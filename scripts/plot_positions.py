"""Map of photo positions for the four areas, coloured by time of day (before / from 16:00).
    python scripts/plot_positions.py
"""
import _path  # noqa: F401
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils import DL_OUTPUT_ROOT, gps_to_metres

# English names (matplotlib does not draw Hebrew right-to-left). Only these four folders are plotted.
AREAS = {"מדשאה": "Lawn", "מרחב 26": "Area 26", "מרחב 32-34": "Area 32-34", "מרחב המקסיקני": "Mexican area"}

p = argparse.ArgumentParser()
p.add_argument("--meta", default=DL_OUTPUT_ROOT / "all_areas_scan_v2" / "metadata_full.csv")
p.add_argument("--out", default=DL_OUTPUT_ROOT / "maps" / "photo_positions_by_time.png")
p.add_argument("--evening-from", default="16:00")
args = p.parse_args()

df = pd.read_csv(args.meta, encoding="utf-8-sig")
df = df[df["area"].isin(AREAS)].dropna(subset=["latitude", "longitude"])
df["x"], df["y"] = gps_to_metres(df["latitude"], df["longitude"], df["latitude"].mean(), df["longitude"].mean())
evening = df["datetime"].str[11:16] >= args.evening_from  # datetime is "YYYY:MM:DD HH:MM:SS"

fig, ax = plt.subplots(figsize=(13, 8))
for mask, color, label in [(~evening, "tab:orange", f"before {args.evening_from}"),
                           (evening, "tab:blue", f"from {args.evening_from}")]:
    ax.scatter(df.loc[mask, "x"], df.loc[mask, "y"], s=14, c=color, label=f"{label} ({mask.sum()})")
for area, g in df.groupby("area"):
    ax.annotate(f"{AREAS[area]} ({len(g)})", (g["x"].median(), g["y"].max()), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=11, weight="bold")
ax.set_aspect("equal")
ax.margins(0.05, 0.15)
ax.set_xlabel("east (m)")
ax.set_ylabel("north (m)")
ax.set_title(f"Photo positions, four areas ({len(df)} photos)")
ax.legend()
ax.grid(alpha=0.3)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=150, bbox_inches="tight")
print(len(df), "photos |", (~evening).sum(), "day |", evening.sum(), "evening ->", args.out)
