"""Campus audit, step 1: scan the new collection (read-only) and write one row per file.

    .venv/Scripts/python scripts/campus_audit_extract.py
    .venv/Scripts/python scripts/campus_audit_extract.py --root "תמונות V2" --out outputs/campus_audit_2026-12-29

Outputs: all_files.csv (every file), folder_map.csv, exceptions.csv, cache/images_224 (model input, as in the
pilot) and cache/thumbs (galleries). train_metadata.csv / val_metadata.csv are written by step 2, which adds
rounds, stops and local X,Y. The source photos are only opened for reading.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage

import _path  # noqa: F401
from extract_gps_metadata import EXIF_IFD, GPS_IFD, file_hash, process, to_float  # pilot logic (registers HEIC)
from utils import PROJECT_DIR, resize_short_side

PHOTO_EXTS = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mov", ".mp4"}
SIDECAR_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}
AREAS = {"מדשאה": "Lawn", "מקסיקני": "Mexican", "מרחב 32": "Area 32-34", "מרחב 26": "Area 26"}
VAL_PREFIX = "ואלידציה"
WORK_SHORT_SIDE = 1024     # common working resolution for sharpness / exposure
THUMB_SHORT_SIDE = 448


def assign(rel):
    """(area, split) from the folder structure only; None when the path does not say."""
    parts = rel.parts[:-1]
    if not parts or parts[0] not in AREAS:
        return None, None
    if len(parts) == 1:
        return AREAS[parts[0]], "train"
    if len(parts) == 2 and parts[1].startswith(VAL_PREFIX):
        return AREAS[parts[0]], "val"
    return AREAS[parts[0]], None


def image_stats(img):
    """Sharpness, brightness, contrast, dark and burnt shares on one common resolution."""
    g = np.asarray(resize_short_side(img, WORK_SHORT_SIDE).convert("L"), dtype=np.float32)
    lap = ndimage.laplace(g)
    # sharpness of the best tiles: a dark or empty part of the frame must not hide that the rest is sharp
    h, w = g.shape[0] // 8, g.shape[1] // 8
    tiles = lap[:h * 8, :w * 8].reshape(8, h, 8, w).var(axis=(1, 3))
    return {"lap_var": float(lap.var()), "lap_p90_tile": float(np.percentile(tiles, 90)),
            "brightness": float(g.mean()), "contrast": float(g.std()),
            "dark_share": float((g < 16).mean()), "burnt_share": float((g > 250).mean())}


def extra_exif(path):
    with Image.open(path) as im:
        exif = im.getexif()
        s, g = exif.get_ifd(EXIF_IFD), exif.get_ifd(GPS_IFD)
        return {
            "format": im.format, "heic_original_orientation": im.info.get("original_orientation"),
            "datetime_original": str(s.get(0x9003) or ""), "tz_offset": str(s.get(0x9011) or ""),
            "subsec": str(s.get(0x9291) or ""),
            "gps_date": str(g.get(29) or ""),
            "gps_time_utc": ":".join(f"{to_float(v):05.2f}" for v in g[7]) if 7 in g else "",
            "heading_deg": to_float(g.get(17)), "heading_ref": str(g.get(16) or ""),
            "gps_speed_kmh": to_float(g.get(13)),
            "lens_model": str(s.get(0xA434) or ""), "f_number": to_float(s.get(0x829D)),
            "focal_mm": to_float(s.get(0x920A)), "brightness_ev": to_float(s.get(0x9203)),
            "exposure_bias": to_float(s.get(0x9204)),
        }


def one_file(job):
    path, rel, cache = job
    path, rel = Path(path), Path(rel)
    area, split = assign(rel)
    row = {"rel_path": rel.as_posix(), "original_name": path.name, "ext": path.suffix.lower(),
           "bytes": path.stat().st_size, "area": area, "split": split, "photographer": "unknown"}
    if row["ext"] not in PHOTO_EXTS:
        row["kind"] = ("video" if row["ext"] in VIDEO_EXTS else
                       "sidecar" if path.name.lower() in SIDECAR_NAMES or row["ext"] in {".aae", ".xmp"}
                       else "unsupported")
        return row
    row["kind"] = "still"
    row["file_hash"] = file_hash(path)
    row["image_id"] = f"{path.stem}_{row['file_hash'][:8]}"
    rec, why = process(path)
    rec.pop("image_name", None)
    row.update(rec)
    row["extract_status"] = why or "ok"
    try:
        row.update(extra_exif(path))
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        row["extract_status"] = f"unreadable: {type(e).__name__}"
        return row
    row["pixel_hash"] = hashlib.sha1(img.tobytes()).hexdigest()
    row.update(image_stats(img))
    for name, side in (("images_224", 224), ("thumbs", THUMB_SHORT_SIDE)):
        dst = Path(cache) / name / f"{row['image_id']}.jpg"
        if not dst.exists():
            resize_short_side(img, side).save(dst, quality=95 if side == 224 else 88)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=PROJECT_DIR / "תמונות V2")
    ap.add_argument("--out", type=Path, default=PROJECT_DIR / "outputs" / "campus_audit_2026-12-29")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    cache = a.out / "cache"
    for d in ("images_224", "thumbs"):
        (cache / d).mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in a.root.rglob("*") if p.is_file())
    jobs = [(str(p), str(p.relative_to(a.root)), str(cache)) for p in paths]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = []
        for i, r in enumerate(ex.map(one_file, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    stills = df["kind"] == "still"
    assert df.loc[stills, "image_id"].is_unique or df.loc[stills, "file_hash"].duplicated().any(), "id collision"

    # exceptions: one row per (file, reason)
    exc = []
    def flag(mask, reason, excluded):
        exc.extend({"rel_path": r.rel_path, "image_id": getattr(r, "image_id", None), "area": r.area,
                    "split": r.split, "reason": reason, "excluded_from_inventory": excluded}
                   for r in df[mask].itertuples())
    flag(df["kind"] != "still", "not a still photo (video / helper / unsupported file)", True)
    flag(stills & (df["area"].isna() | df["split"].isna()), "folder does not define area and split", True)
    flag(stills & (df["ext"] == ".png") & df["model"].fillna("").eq(""), "PNG without camera model (screenshot)", True)
    flag(stills & df["extract_status"].fillna("").str.startswith("unreadable"), "unreadable file", True)
    flag(stills & (df["extract_status"] == "no GPS in EXIF") & (df["ext"] != ".png"), "no GPS in EXIF (kept)", False)
    flag(stills & (df["extract_status"] == "invalid GPS values"), "invalid GPS values (kept)", False)
    flag(stills & df.duplicated("file_hash", keep="first"), "exact copy of another file (same SHA1)", True)
    flag(stills & df.duplicated("pixel_hash", keep="first") & ~df.duplicated("file_hash", keep="first"),
         "same decoded pixels as another file", True)
    same_shot = stills & df["datetime_original"].fillna("").ne("") & \
        df.duplicated(["model", "datetime_original", "subsec"], keep=False)
    flag(same_shot, "same phone model and capture time to the millisecond (review)", False)
    exc = pd.DataFrame(exc)

    excluded = set(exc.loc[exc["excluded_from_inventory"], "rel_path"])
    df["in_inventory"] = stills & ~df["rel_path"].isin(excluded)

    df.to_csv(a.out / "all_files.csv", index=False, encoding="utf-8-sig")
    exc.to_csv(a.out / "exceptions.csv", index=False, encoding="utf-8-sig")
    fmap = (df.assign(folder=df["rel_path"].str.rsplit("/", n=1).str[0])
              .groupby(["folder", "area", "split", "photographer", "kind", "ext"], dropna=False)
              .agg(files=("rel_path", "size"), in_inventory=("in_inventory", "sum")).reset_index())
    fmap.to_csv(a.out / "folder_map.csv", index=False, encoding="utf-8-sig")
    print(fmap.to_string(index=False))
    print(exc["reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
