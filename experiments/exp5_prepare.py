"""Experiments 5-7, step 0 (local only): check the cleaned data, make the four nested training lists once and
build the transfer package for Colab.

    .venv/Scripts/python experiments/exp5_prepare.py

Writes outputs/campus_exp_5_7/package/data/ (also used by the local runs) and campus_exp_package.zip.
"""
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

import _path  # noqa: F401
from campus_clean import load_split
from campus_exp import PERCENTS, SEED, VERSION, sha256, sha256_text, verify, write_json
from utils import PROJECT_DIR, gps_to_metres, haversine, metres_to_gps

OUT = PROJECT_DIR / "outputs" / "campus_exp_5_7" / "package"
DATA = OUT / "data"
CACHE = PROJECT_DIR / "outputs" / "campus_audit_2026-12-29" / "cache" / "images_224"
CLEAN = PROJECT_DIR / "outputs" / VERSION
CODE = ["src/campus_exp.py", "src/campus_train.py", "src/utils.py", "experiments/_path.py",
        "experiments/exp5_convnext.py"]


def check_data(train, val):
    changes = pd.read_csv(CLEAN / "changes.csv")
    removed = set(changes.image_id[changes.action == "remove"])
    assert len(train) == 4649 - len(removed) and len(val) == 821, "counts do not match the cleaning log"
    assert not removed & set(train.image_id), "a removed photo is still in the training list"
    pins = train[train.label_source == "manual_map_pin"]
    assert len(pins) == 4 and np.allclose(pins[["latitude", "longitude"]], [31.2617779, 34.8038087])
    assert train.image_id.is_unique and val.image_id.is_unique and not set(train.image_id) & set(val.image_id)
    assert not set(train.file_hash) & set(val.file_hash), "identical file in both sets"
    for d in (train, val):
        assert d[["latitude", "longitude"]].notna().all().all()
        assert d.latitude.between(31.25, 31.28).all() and d.longitude.between(34.79, 34.82).all()
    # metric conversion: there and back, and a 3 m east / 4 m north offset is an error of 5 m
    lat0, lon0 = train.latitude.mean(), train.longitude.mean()
    x, y = gps_to_metres(train.latitude, train.longitude, lat0, lon0)
    lat, lon = metres_to_gps(x, y, lat0, lon0)
    assert np.allclose(lat, train.latitude) and np.allclose(lon, train.longitude)
    lat5, lon5 = metres_to_gps(x[0] + 3, y[0] + 4, lat0, lon0)
    assert abs(haversine(train.latitude[0], train.longitude[0], lat5, lon5) - 5) < 0.01


def spread_order(group, rng):
    """Order the photos of one area and round: one per standing point before a second one, and inside a
    standing point the directions that are farthest apart first."""
    stops = {}
    for stop, g in group.sort_values("image_id").groupby("stop_id"):
        rows = list(g[["image_id", "heading_deg"]].itertuples(index=False))
        picked = [rows.pop(rng.integers(len(rows)))]
        while rows:
            def gap(r):
                if pd.isna(r.heading_deg):
                    return -1.0
                return min((min(abs(r.heading_deg - p.heading_deg) % 360, 360 - abs(r.heading_deg - p.heading_deg) % 360)
                            for p in picked if pd.notna(p.heading_deg)), default=180.0)
            picked.append(rows.pop(max(range(len(rows)), key=lambda k: gap(rows[k]))))
        stops[stop] = [p.image_id for p in picked]
    names = sorted(stops)
    names = [names[i] for i in rng.permutation(len(names))]
    order, depth = [], 0
    while len(order) < len(group):
        order += [stops[s][depth] for s in names if depth < len(stops[s])]
        depth += 1
    return order


def nested_subsets(train):
    """One global order whose prefixes keep the area x round shares; every level is a prefix of the next one."""
    rng = np.random.default_rng(SEED)
    keys = []
    for group_name, g in train.groupby(["area", "round"]):
        order = spread_order(g, rng)
        keys += [((i + 0.5) / len(order), "|".join(group_name), image_id) for i, image_id in enumerate(order)]
    order = [k[2] for k in sorted(keys)]
    return {str(p): order[:int(len(order) * p / 100 + 0.5)] for p in PERCENTS}


def main():
    train, val, split = load_split(VERSION)
    check_data(train, val)

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "images").mkdir(exist_ok=True)
    images = {}
    for image_id in list(train.image_id) + list(val.image_id):
        src, dst = CACHE / f"{image_id}.jpg", DATA / "images" / f"{image_id}.jpg"
        if not dst.exists():
            shutil.copyfile(src, dst)
        with Image.open(dst) as im:
            im.load()
            assert min(im.size) == 224 and im.height > im.width, f"unexpected size {image_id} {im.size}"
        images[image_id] = sha256(dst)
    shutil.copyfile(CLEAN / "train_clean.csv", DATA / "train_clean.csv")
    shutil.copyfile(CLEAN / "val_unchanged.csv", DATA / "val_unchanged.csv")
    write_json(DATA / "split.json", split)

    levels = nested_subsets(train)
    for a, b in zip(PERCENTS, PERCENTS[1:]):
        assert set(levels[str(a)]) < set(levels[str(b)])
    assert sorted(levels["100"]) == sorted(train.image_id)
    info = train.set_index("image_id")
    summary = []
    for p in PERCENTS:
        g = info.loc[levels[str(p)]]
        summary.append({"percent": p, "photos": len(g), "standing_points": g.stop_id.nunique(),
                        "directions": len(g[["stop_id", "sector"]].drop_duplicates()),
                        **{f"{a} {r}": int(n) for (a, r), n in g.groupby(["area", "round"]).size().items()}})
    old = DATA / "subsets.json"
    new = {"seed": SEED, "levels": levels, "summary": summary,
           "method": "per area x round: round-robin over standing points (seeded), farthest directions first inside "
                     "a point; groups interleaved by relative rank; level = first round(p% of N) ids"}
    if old.exists():
        assert sha256_text(__import__("json").loads(old.read_text(encoding="utf-8"))["levels"]) == sha256_text(levels), \
            "the subsets already exist and would change; keep them or start a new dataset version"
    write_json(old, new)
    pd.DataFrame(summary).to_csv(DATA / "subsets_summary.csv", index=False, encoding="utf-8-sig")

    files = {n: sha256(DATA / n) for n in ("train_clean.csv", "val_unchanged.csv", "split.json", "subsets.json")}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, capture_output=True, text=True).stdout.strip()
    signature = sha256_text({"files": files, "images": images})
    write_json(DATA / "manifest.json", {
        "dataset_version": VERSION, "seed": SEED, "data_signature": signature, "files": files, "images": images,
        "git_commit": commit, "code": {c: sha256(PROJECT_DIR / c) for c in CODE},
        "train_photos": len(train), "val_photos": len(val)})
    verify(DATA)

    zip_path = OUT / "campus_exp_package.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for c in CODE:
            z.write(PROJECT_DIR / c, c)
        for f in ("train_clean.csv", "val_unchanged.csv", "split.json", "subsets.json", "subsets_summary.csv",
                  "manifest.json"):
            z.write(DATA / f, f"data/{f}")
        for image_id in images:
            z.write(DATA / "images" / f"{image_id}.jpg", f"data/images/{image_id}.jpg")
    print(pd.DataFrame(summary)[["percent", "photos", "standing_points", "directions"]].to_string(index=False))
    print(f"signature {signature[:12]} | {zip_path} | {zip_path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
