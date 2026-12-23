"""Photo positions on a satellite image, with the area covered within --radius metres of any photo.
    python scripts/plot_satellite.py
Imagery: Esri World Imagery tiles (only tile numbers are sent; no photos).
"""
import _path  # noqa: F401
import argparse
from pathlib import Path
import io
import math
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


from utils import DL_OUTPUT_ROOT, R

URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
EARTH_PX = 2 * math.pi * 6378137  # Web Mercator circumference
AREAS = ["מדשאה", "מרחב 26", "מרחב 32-34", "מרחב המקסיקני"]


def to_pixel(lat, lon, z):
    """Web Mercator pixel coordinates at zoom z."""
    size = 256 * 2 ** z
    s = np.sin(np.radians(lat))
    return (lon + 180) / 360 * size, (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * size


def fetch_tile(z, x, y, cache):
    path = cache / f"{z}_{x}_{y}.jpg"
    if not path.exists():
        req = urllib.request.Request(URL.format(z=z, x=x, y=y), headers={"User-Agent": "course-map-script"})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_bytes(r.read())
    return Image.open(io.BytesIO(path.read_bytes())).convert("RGB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default=DL_OUTPUT_ROOT / "all_areas_scan_v2" / "metadata_full.csv")
    p.add_argument("--out", default=DL_OUTPUT_ROOT / "maps" / "photo_coverage_satellite.png")
    p.add_argument("--zoom", type=int, default=18)
    p.add_argument("--radius", type=float, default=5.0, help="metres counted as covered around a photo")
    p.add_argument("--margin", type=float, default=30.0, help="metres of imagery around the photos")
    args = p.parse_args()

    df = pd.read_csv(args.meta, encoding="utf-8-sig")
    df = df[df["area"].isin(AREAS)].dropna(subset=["latitude", "longitude"])
    z = args.zoom
    lat0 = df["latitude"].mean()
    m_per_px = EARTH_PX * math.cos(math.radians(lat0)) / (256 * 2 ** z)
    px, py = to_pixel(df["latitude"].to_numpy(), df["longitude"].to_numpy(), z)
    pad = args.margin / m_per_px
    left, top = int(px.min() - pad), int(py.min() - pad)
    w, h = int(px.max() + pad) - left, int(py.max() + pad) - top

    cache = DL_OUTPUT_ROOT / "satellite_tiles"
    cache.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (w, h))
    for tx in range(left // 256, (left + w) // 256 + 1):
        for ty in range(top // 256, (top + h) // 256 + 1):
            canvas.paste(fetch_tile(z, tx, ty, cache), (tx * 256 - left, ty * 256 - top))
    x, y = px - left, py - top

    # covered mask: every pixel within `radius` of at least one photo
    yy, xx = np.mgrid[0:h, 0:w]
    covered = np.zeros((h, w), bool)
    r = args.radius / m_per_px
    for cx, cy in zip(x, y):
        covered |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    shade = np.zeros((h, w, 4))
    shade[covered] = (0.1, 0.9, 0.2, 0.35)

    fig, ax = plt.subplots(figsize=(16, 16 * h / w + 0.8))
    ax.imshow(canvas)
    ax.imshow(shade)
    evening = (df["datetime"].str[11:16] >= "16:00").to_numpy()
    for mask, color, label in [(~evening, "tab:orange", "before 16:00"), (evening, "deepskyblue", "from 16:00")]:
        ax.scatter(x[mask], y[mask], s=12, c=color, edgecolors="black", linewidths=0.3,
                   label=f"{label} ({mask.sum()})")
    ax.plot([], [], lw=8, color=(0.1, 0.9, 0.2, 0.5), label=f"within {args.radius:g} m of a photo")
    bar = 20 / m_per_px
    ax.plot([20, 20 + bar], [h - 20, h - 20], color="white", lw=4)
    ax.text(20 + bar / 2, h - 28, "20 m", color="white", ha="center", fontsize=11, weight="bold")
    ax.text(w - 5, h - 5, "Imagery: Esri, Maxar, Earthstar Geographics", color="white", fontsize=8,
            ha="right", va="bottom")
    ax.set_title(f"Photo coverage on satellite imagery ({len(df)} photos)")
    ax.legend(loc="upper left")
    ax.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"{len(df)} photos, {m_per_px:.2f} m/pixel, image {w}x{h} -> {args.out}")


if __name__ == "__main__":
    main()
