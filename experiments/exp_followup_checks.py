"""Follow-up checks: GPS label flags (nothing is removed or fixed), stability of ResNet18 vs DINOv2,
and the validation photos that are still wrong with both.   python experiments/exp_followup_checks.py
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from evaluation import RUN1, load
from utils import DL_OUTPUT_ROOT, gps_to_metres

OUT = DL_OUTPUT_ROOT / "exp2_dinov2"
AREA_RADIUS_M = 60.0  # "outside the area": farther than this from the training centre (area is about 82x77 m)

split, meta, _ = load()
names = split["train"] + split["val"]
d = meta.loc[names, ["latitude", "longitude", "gps_h_error_m"]].copy()
d["set"] = ["train"] * len(split["train"]) + ["val"] * len(split["val"])
centre = d.loc[split["train"], ["latitude", "longitude"]].mean()
d["x_m"], d["y_m"] = gps_to_metres(d["latitude"], d["longitude"], centre["latitude"], centre["longitude"])
d["missing_coords"] = d[["latitude", "longitude"]].isna().any(axis=1)
d["outside_area"] = np.hypot(d["x_m"], d["y_m"]) > AREA_RADIUS_M
d["accuracy_over_10m"] = d["gps_h_error_m"] > 10
flags = d[d[["missing_coords", "outside_area", "accuracy_over_10m"]].any(axis=1)]
flags.to_csv(OUT / "gps_flags.csv", encoding="utf-8-sig")
print("GPS flags:")
print(d.groupby("set")[["missing_coords", "outside_area", "accuracy_over_10m"]].sum().to_string())

w = pd.read_csv(OUT / "per_image_change.csv", encoding="utf-8-sig")
a, b = w["error_resnet18"].to_numpy(), w["error_dinov2"].to_numpy()
idx = np.random.default_rng(0).integers(0, len(w), (10000, len(w)))  # paired bootstrap over validation photos
print("\nDINOv2 minus ResNet18, 95% bootstrap interval (negative = DINOv2 better):")
for label, f in [("median_m", lambda e: np.median(e, axis=1)), ("mean_m", lambda e: e.mean(axis=1)),
                 ("p90_m", lambda e: np.percentile(e, 90, axis=1)),
                 ("pct_within_10m", lambda e: 100 * (e <= 10).mean(axis=1))]:
    lo, hi = np.percentile(f(b[idx]) - f(a[idx]), [2.5, 97.5])
    print(f"  {label}: {lo:.1f} .. {hi:.1f}")
print("within 10 m gained:", int(((a > 10) & (b <= 10)).sum()), "lost:", int(((a <= 10) & (b > 10)).sum()))

audit = pd.read_csv(RUN1 / "knn_audit" / "knn_audit.csv", encoding="utf-8-sig")
both = w[(a > 10) & (b > 10)].merge(audit[["query", "val_x_m", "val_y_m", "nearest_m", "covered_10m_30deg"]])
print(f"\nwrong (>10 m) with both models: {len(both)}")
print(both[["query", "val_x_m", "val_y_m", "nearest_m", "covered_10m_30deg", "error_resnet18", "error_dinov2"]]
      .sort_values("val_y_m").round(1).to_string(index=False))
