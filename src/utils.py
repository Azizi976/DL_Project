"""Shared helpers: data roots, GPS <-> local metres, error metrics."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.cluster.hierarchy import fcluster, linkage

# ========= ROOTS (change here or set the environment variable, e.g. on Colab) ==========
PROJECT_DIR = Path(__file__).resolve().parent.parent
DL_DATA_ROOT = Path(os.environ.get("DL_DATA_ROOT", PROJECT_DIR / "dataset_root"))   # metadata_full.csv + images/
DL_OUTPUT_ROOT = Path(os.environ.get("DL_OUTPUT_ROOT", PROJECT_DIR / "outputs"))    # checkpoints, logs, plots
DL_CACHE_ROOT = Path(os.environ.get("DL_CACHE_ROOT", DL_OUTPUT_ROOT / "cache"))     # resized images

R = 6_371_000  # Earth radius in metres (same for the metre conversion and for haversine)


# ===== GPS <-> local metres =====
# Why: the network learns better from small numbers in equal units than from raw degrees.
def gps_to_metres(lat, lon, lat0, lon0):
    """Degrees -> (x east, y north) in metres around the centre (lat0, lon0)."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    x = R * np.cos(np.radians(lat0)) * np.radians(lon - lon0)
    y = R * np.radians(lat - lat0)
    return x, y


def metres_to_gps(x, y, lat0, lon0):
    """Inverse of gps_to_metres: (x, y) metres -> (lat, lon) degrees."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    lat = lat0 + np.degrees(y / R)
    lon = lon0 + np.degrees(x / (R * np.cos(np.radians(lat0))))
    return lat, lon


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two (arrays of) GPS points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# ===== Metrics (identical for every method) =====
def metrics(pred_lat, pred_lon, true_lat, true_lon):
    """Error in metres: median, mean, 90th percentile, share within 5/10/20 m."""
    err = haversine(pred_lat, pred_lon, true_lat, true_lon)
    return {
        "median_m": float(np.median(err)),
        "mean_m": float(np.mean(err)),
        "p90_m": float(np.percentile(err, 90)),
        "within_5m": float(np.mean(err <= 5)),
        "within_10m": float(np.mean(err <= 10)),
        "within_20m": float(np.mean(err <= 20)),
    }


# ===== Standing points =====
# Why: photos from one standing point are near-duplicates (KNN train error and the learning curve work per point).
def cluster_points(x, y, max_dist_m=7.0):
    """Group photos into standing points: hierarchical clustering (average linkage), cut at max_dist_m.
    Two groups are merged while the average distance between their photos is below max_dist_m."""
    xy = np.column_stack([x, y])
    return fcluster(linkage(xy, method="average"), t=max_dist_m, criterion="distance") - 1  # ids from 0


# ===== Resized images =====
def resize_short_side(img, short_side=224):
    """Resize a PIL image so its short side is short_side, aspect ratio kept (used for training and in predict_gps)."""
    w, h = img.size
    s = short_side / min(w, h)
    return img.resize((round(w * s), round(h * s)), Image.BILINEAR)


def make_resized_cache(src_dir, dst_dir, image_names, short_side=224):
    """Save a resized copy of each image once (full-size photos are too slow to load every epoch)."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for name in image_names:
        dst = dst_dir / name
        if dst.exists():
            continue
        with Image.open(Path(src_dir) / name) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            resize_short_side(img, short_side).save(dst, quality=95)
        made += 1
    return made
