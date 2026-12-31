"""Campus audit, step 2: split all_files.csv into the pilot-style tables (extraction only, no filtering).

    .venv/Scripts/python scripts/campus_audit_tables.py

Writes train_metadata.csv, val_metadata.csv (all fields, one row per still image, pilot column names),
train_gt.csv, val_gt.csv (image_name, latitude, longitude; no header) and centre.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from extract_gps_metadata import FIRST_COLS, write_gt
from utils import PROJECT_DIR, R, gps_to_metres

MAX_ERROR_M = 10.0  # pilot flag threshold: flagged, never removed
QUALITY_COLS = ["lap_var", "lap_p90_tile", "brightness", "contrast", "dark_share", "burnt_share", "pixel_hash"]


def round_of(hour):
    """Three shooting rounds, separated by clear breaks in the capture times of 29.12."""
    return "day_1" if hour < 13 else "day_2" if hour < 17 else "evening"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PROJECT_DIR / "outputs" / "campus_audit_2026-12-29")
    out = ap.parse_args().out

    df = pd.read_csv(out / "all_files.csv", dtype={"subsec": str, "tz_offset": str})
    df = df[df["kind"] == "still"].copy()
    df = df.rename(columns={"rel_path": "source_path", "extract_status": "status"})
    df["image_name"] = df["image_id"] + ".jpg"

    # pilot statuses: not a camera photo, wrong aspect, or second copy of the same content
    screenshot = (df["ext"] == ".png") & df["model"].fillna("").eq("")
    df.loc[screenshot, "status"] = "not a camera photo (screenshot)"
    aspect = df[["width", "height"]].max(axis=1) / df[["width", "height"]].min(axis=1)
    bad_aspect = (df["status"] == "ok") & ~aspect.between(1.30, 1.36)
    df.loc[bad_aspect, "status"] = "aspect is not 4:3"
    first = df.sort_values("source_path", key=lambda c: c.str.len(), kind="stable").drop_duplicates("file_hash").set_index("file_hash")["source_path"]
    copy = df["source_path"] != df["file_hash"].map(first)
    df.loc[copy, "status"] = "duplicate image (same content as " + df.loc[copy, "file_hash"].map(first) + ")"

    df["has_gps"] = df["latitude"].notna()
    df["in_gt"] = (df["status"] == "ok") & df["has_gps"]
    err = df["gps_h_error_m"]
    df["error_level"] = "unknown"
    df.loc[err <= MAX_ERROR_M, "error_level"] = "ok"
    df.loc[err > MAX_ERROR_M, "error_level"] = "high"
    df["high_error_flag"] = df["error_level"] != "ok"

    taken = pd.to_datetime(df["datetime_original"], format="%Y:%m:%d %H:%M:%S", errors="coerce")
    df["round"] = [round_of(h) if pd.notna(h) else "unknown" for h in taken.dt.hour]

    # one centre for all four areas, from the valid coordinates of the new TRAINING photos only
    train_ok = df[(df["split"] == "train") & df["in_gt"]]
    lat0, lon0 = float(train_ok["latitude"].mean()), float(train_ok["longitude"].mean())
    df["x_m"], df["y_m"] = gps_to_metres(df["latitude"], df["longitude"], lat0, lon0)
    (out / "centre.json").write_text(json.dumps({
        "lat0": lat0, "lon0": lon0, "units": "metres, x = east, y = north", "earth_radius_m": R,
        "method": "src/utils.gps_to_metres (local equirectangular)",
        "centre": "mean of the new training photos with in_gt", "n_photos": len(train_ok),
    }, indent=2), encoding="utf-8")

    first_cols = FIRST_COLS + ["split", "round", "photographer", "x_m", "y_m"]
    cols = first_cols + [c for c in df.columns if c not in first_cols + QUALITY_COLS + ["image_id", "kind", "in_inventory"]]
    for split in ("train", "val"):
        part = df[df["split"] == split].sort_values("source_path")
        part[cols].to_csv(out / f"{split}_metadata.csv", index=False, encoding="utf-8-sig")
        gt = part[part["in_gt"]]
        write_gt(out / f"{split}_gt.csv", gt.to_dict("records"))
        print(f"\n{split}: {len(part)} rows, {len(gt)} in gt, {int(gt['high_error_flag'].sum())} flagged (> {MAX_ERROR_M} m)")
        print(gt.groupby(["area", "round"]).size().unstack(fill_value=0).to_string())
        print(part.loc[~part["in_gt"], "status"].str.split(" \\(").str[0].value_counts().to_string())
    a, b = df[df["split"] == "train"], df[df["split"] == "val"]
    print("\nsame content in train and val:", len(set(a["file_hash"]) & set(b["file_hash"])))
    print("unique image_name in gt:", df.loc[df["in_gt"], "image_name"].is_unique)
    print(df.loc[df["in_gt"], ["gps_h_error_m", "heading_deg", "x_m", "y_m"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
