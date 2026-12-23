"""Shared loading and metrics for the two follow-up experiments (same split, same 33 validation photos as exp. 1)."""
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import GPSDataset, make_transform
from models import extract_features, resnet18_features
from utils import DL_CACHE_ROOT, DL_DATA_ROOT, DL_OUTPUT_ROOT, PROJECT_DIR, gps_to_metres, haversine

SPLIT = PROJECT_DIR / "splits" / "מדשאה_v1.json"
RUN1 = DL_OUTPUT_ROOT / "exp1_compare"
IMAGE_DIR = DL_CACHE_ROOT / "images_224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    meta = pd.read_csv(DL_DATA_ROOT / "metadata_full.csv", encoding="utf-8-sig").set_index("image_name")
    heading = pd.read_csv(DL_OUTPUT_ROOT / "headings.csv").set_index("image_name")["heading"]
    assert len(split["val"]) == 33 and not set(split["train"]) & set(split["val"])
    return split, meta, heading


def resnet_features(split):
    """ResNet18 features of exp. 1: train vectors as saved in knn.pt, validation recomputed."""
    knn = torch.load(RUN1 / "knn.pt", weights_only=False)
    meta = load()[1].loc[split["train"]]
    x, y = gps_to_metres(meta["latitude"], meta["longitude"], knn["lat0"], knn["lon0"])
    assert np.abs(np.column_stack([x, y]) / knn["scale"] - knn["xy"].numpy()).max() < 1e-5, "vector order differs"
    ds = GPSDataset(IMAGE_DIR, split["val"], np.zeros((len(split["val"]), 2)), make_transform(train=False))
    return knn["features"], extract_features(resnet18_features(), DataLoader(ds, batch_size=32), DEVICE)


def errors_m(meta, queries, neighbours):
    q, n = meta.loc[list(queries)], meta.loc[list(neighbours)]
    return haversine(q["latitude"].values, q["longitude"].values, n["latitude"].values, n["longitude"].values)


def summarise(err):
    err = np.asarray(err)
    row = {"median_m": np.median(err), "mean_m": err.mean(), "p90_m": np.percentile(err, 90)}
    for t in (5, 10, 20):
        row[f"n_within_{t}m"] = int((err <= t).sum())
        row[f"pct_within_{t}m"] = 100 * (err <= t).mean()
    row["n_over_30m"] = int((err > 30).sum())
    return row


def check_reference(err):
    assert round(float(np.median(err)), 1) == 12.8, f"reference median is {np.median(err):.2f}, expected 12.8"


def md_table(df):
    """Markdown table without extra dependencies."""
    fmt = lambda v: f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
