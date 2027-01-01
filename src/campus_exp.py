"""Shared code of experiments 5-7: the same data, checks, metrics and result files locally and on Colab.

`data` is the folder of the transfer package (train_clean.csv, val_unchanged.csv, split, subsets, images/,
manifest.json). Nothing here depends on where the project sits.
"""
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from utils import gps_to_metres, haversine, metres_to_gps

VERSION = "campus_clean_v1"
SEED = 42
PERCENTS = (25, 50, 75, 100)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def verify(data, images=True):
    """Every file of the package matches its SHA-256 in the manifest. Returns the manifest."""
    data = Path(data)
    manifest = read_json(data / "manifest.json")
    for rel, digest in manifest["files"].items():
        assert sha256(data / rel) == digest, f"{rel} differs from the manifest"
    if images:
        for image_id, digest in manifest["images"].items():
            assert sha256(data / "images" / f"{image_id}.jpg") == digest, f"image {image_id} differs"
    return manifest


def load_data(data, percent=100):
    """(train, val, centre) for one data amount. x_m, y_m are recomputed from the labels of the CSV files."""
    data = Path(data)
    split, subsets = read_json(data / "split.json"), read_json(data / "subsets.json")
    out = []
    for name, ids in (("train_clean", subsets["levels"][str(percent)]), ("val_unchanged", split["val_ids"])):
        d = pd.read_csv(data / f"{name}.csv", dtype={"subsec": str})
        d["image_id"] = d["image_name"].str.removesuffix(".jpg")
        d = d.set_index("image_id", drop=False).loc[ids].reset_index(drop=True)
        d["x_m"], d["y_m"] = gps_to_metres(d["latitude"], d["longitude"],
                                           split["centre"]["lat0"], split["centre"]["lon0"])
        out.append(d)
    return out[0], out[1], split["centre"]


def metrics(err):
    err = np.asarray(err, dtype=float)
    row = {"n": len(err), "median_m": float(np.median(err)), "mean_m": float(err.mean()),
           "p90_m": float(np.percentile(err, 90))}
    for t in (5, 10, 20):
        row[f"n_within_{t}m"] = int((err <= t).sum())
        row[f"pct_within_{t}m"] = float(100 * (err <= t).mean())
    row["n_over_30m"] = int((err > 30).sum())
    return row


def group_metrics(pred):
    """Metrics of a predictions table: all, by area, by round (evening = night) and by device."""
    rows = [{"group": "all", "value": "all", **metrics(pred["error_m"])}]
    for col in ("area", "round", "device"):
        rows += [{"group": col, "value": v, **metrics(g["error_m"])} for v, g in pred.groupby(col)]
    return pd.DataFrame(rows)


def predictions(val, pred_xy, centre, run_id):
    """Per-validation-photo table from predicted (x, y) metres."""
    lat, lon = metres_to_gps(pred_xy[:, 0], pred_xy[:, 1], centre["lat0"], centre["lon0"])
    return pd.DataFrame({
        "image_id": val["image_id"], "area": val["area"], "round": val["round"],
        "device": val["model"].fillna("unknown"), "true_x_m": val["x_m"], "true_y_m": val["y_m"],
        "true_lat": val["latitude"], "true_lon": val["longitude"], "pred_x_m": pred_xy[:, 0],
        "pred_y_m": pred_xy[:, 1], "pred_lat": lat, "pred_lon": lon,
        "error_m": haversine(val["latitude"].values, val["longitude"].values, lat, lon), "run_id": run_id})


def save_run(run_dir, config, pred, seconds, environment):
    """config.json, predictions_val.csv, metrics.csv and status.json of one finished run."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    pred.to_csv(run_dir / "predictions_val.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    group_metrics(pred).to_csv(run_dir / "metrics.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    write_json(run_dir / "status.json", {"status": "done", "environment": environment, "seconds": round(seconds, 1),
                                         "finished": datetime.now().isoformat(timespec="seconds")})


def is_done(run_dir):
    s = Path(run_dir) / "status.json"
    return s.exists() and read_json(s)["status"] == "done"


def versions():
    import torch
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
