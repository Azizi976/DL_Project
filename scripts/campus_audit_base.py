"""Campus audit, step 3: shared loading, standing points, DINOv2 features and the threshold calibration sheets.

    .venv/Scripts/python scripts/campus_audit_base.py            # features + calibration galleries (training only)

Source photos are never opened: everything reads the resized copies in outputs/.../cache.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD
from utils import PROJECT_DIR

OUT = PROJECT_DIR / "outputs" / "campus_audit_2026-12-29"
THUMBS = OUT / "cache" / "thumbs"
SMALL = OUT / "cache" / "images_224"
GALLERIES = OUT / "galleries"
REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"  # pinned, as in experiment 2
SIZE_HW = (294, 224)
STOP_GAP_S = 4.0     # a longer pause in one phone's sequence starts a new standing point
STOP_RADIUS_M = 15.0  # ... and so does a jump this far from the first photo of the point
STOP_TURN_DEG = 355  # ... and so does a turn of the camera past a full circle


def angle_diff(a, b):
    """Shortest angle in degrees between headings (355 and 5 give 10)."""
    d = np.abs(np.asarray(a) - np.asarray(b)) % 360
    return np.minimum(d, 360 - d)


def add_stops(d, gap_s=STOP_GAP_S, radius_m=STOP_RADIUS_M):
    """Estimated standing points: consecutive photos of one phone within one split/area/round."""
    stop = pd.Series("", index=d.index, dtype=object)
    # two phones of the same model shot the lawn in parallel on day_1: their files differ by a " (1)" suffix
    stream = d["original_name"].str.contains(r" \(\d\)").rename("stream")
    for key, g in d.sort_values(["time", "original_name"]).groupby(["split", "area", "round", "model", stream]):
        n, last, x0, y0, turn = 0, None, 0.0, 0.0, 0.0
        for r in g.itertuples():
            if last is not None and pd.notna(r.heading_deg) and pd.notna(heading):
                turn += float(angle_diff(r.heading_deg, heading))
            if last is None or (r.time - last).total_seconds() > gap_s or np.hypot(r.x_m - x0, r.y_m - y0) > radius_m \
                    or turn >= STOP_TURN_DEG:
                n, x0, y0, turn = n + 1, r.x_m, r.y_m, 0.0
            last, heading = r.time, r.heading_deg
            stop[r.Index] = f"{key[0]}|{key[1]}|{key[2]}|{n:03d}" + ("b" if key[4] else "")
    return stop


def load():
    """Training and validation photos that are in gt, with time, lighting, direction sector and standing point."""
    parts = [pd.read_csv(OUT / f"{s}_metadata.csv", dtype={"subsec": str}) for s in ("train", "val")]
    quality = pd.read_csv(OUT / "all_files.csv", usecols=["rel_path", "lap_var", "lap_p90_tile", "brightness",
                                                          "contrast", "dark_share", "burnt_share", "pixel_hash"])
    d = pd.concat(parts, ignore_index=True)
    d = d[d["in_gt"]].merge(quality.rename(columns={"rel_path": "source_path"}), on="source_path", how="left")
    d["image_id"] = d["image_name"].str.removesuffix(".jpg")
    d["time"] = pd.to_datetime(d["datetime_original"], format="%Y:%m:%d %H:%M:%S")
    d["light"] = np.where(d["round"] == "evening", "night", "day")
    d["sector"] = np.where(d["heading_deg"].notna(), ((d["heading_deg"].fillna(0) + 22.5) // 45) % 8, -1).astype(int)
    d = d.sort_values(["split", "source_path"]).reset_index(drop=True)
    d["stop_id"] = add_stops(d)
    return d


@torch.no_grad()
def features(d):
    """L2-normalised DINOv2 ViT-S/14 CLS vectors in the row order of d, cached by image id and settings."""
    path, ids = OUT / "cache" / "dinov2_vits14.pt", d["image_id"].tolist()
    config = {"model": "dinov2_vits14", "repo": REPO, "size_hw": SIZE_HW, "input": "cache/images_224"}
    if path.exists():
        c = torch.load(path, weights_only=False)
        if c["ids"] == ids and c["config"] == config:
            return c["features"].numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load(REPO, "dinov2_vits14", trust_repo=True).to(device).eval()
    tf = transforms.Compose([transforms.Resize(SIZE_HW, antialias=True), transforms.ToTensor(),
                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    out = []
    for i in range(0, len(ids), 64):
        x = torch.stack([tf(Image.open(SMALL / f"{n}.jpg").convert("RGB")) for n in ids[i:i + 64]])
        out.append(model(x.to(device)).cpu())
        if i % 1280 == 0:
            print(f"features {i}/{len(ids)}", flush=True)
    f = torch.cat(out)
    f = f / f.norm(dim=1, keepdim=True)
    torch.save({"features": f, "ids": ids, "config": config}, path)
    return f.numpy()


def sheet(rows, path, title, width=300):
    """Gallery: rows = list of rows, each a list of (image_id, caption lines)."""
    if not rows:
        return
    cell_h, ncol = int(width * 4 / 3) + 40, max(len(r) for r in rows)
    img = Image.new("RGB", (ncol * (width + 8), 28 + len(rows) * (cell_h + 8)), "white")
    draw = ImageDraw.Draw(img)
    draw.text((6, 8), title, fill="black")
    for i, row in enumerate(rows):
        for j, (image_id, caption) in enumerate(row):
            x, y = j * (width + 8), 28 + i * (cell_h + 8)
            t = Image.open(THUMBS / f"{image_id}.jpg").convert("RGB")
            t.thumbnail((width, cell_h - 40))
            img.paste(t, (x, y))
            draw.multiline_text((x + 2, y + cell_h - 38), "\n".join(caption), fill="black", spacing=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=85)


def local_pairs(d, idx, radius_m):
    """All pairs (i, j), i < j, of rows idx that are within radius_m of each other."""
    from scipy.spatial import cKDTree
    idx = np.asarray(idx)
    p = cKDTree(d.loc[idx, ["x_m", "y_m"]].to_numpy()).query_pairs(radius_m, output_type="ndarray")
    return idx[p[:, 0]], idx[p[:, 1]]


def calibrate(d, f):
    """Sheets of training pairs at several similarity levels and of the weakest quality values."""
    train = d.index[d["split"] == "train"]
    i, j = local_pairs(d, train, 10.0)
    same = d["light"].to_numpy()[i] == d["light"].to_numpy()[j]
    i, j = i[same], j[same]
    sim = (f[i] * f[j]).sum(1)
    rng = np.random.default_rng(0)
    for lo, hi in ((0.97, 1.01), (0.94, 0.95), (0.90, 0.91), (0.85, 0.86), (0.80, 0.81), (0.70, 0.71)):
        hit = np.flatnonzero((sim >= lo) & (sim < hi))
        pick = rng.choice(hit, min(6, len(hit)), replace=False)
        rows = []
        for k in range(0, len(pick), 2):
            row = []
            for p in pick[k:k + 2]:
                a, b = d.loc[i[p]], d.loc[j[p]]
                dist = np.hypot(a.x_m - b.x_m, a.y_m - b.y_m)
                for r in (a, b):
                    row.append((r.image_id, [f"{r.image_id}", f"sim {sim[p]:.3f} d={dist:.1f}m "
                                             f"dh={angle_diff(a.heading_deg, b.heading_deg):.0f}"]))
            rows.append(row)
        sheet(rows, GALLERIES / "calibration" / f"sim_{lo:.2f}.jpg",
              f"training pairs, similarity [{lo}, {hi}), {len(hit)} pairs; each two columns are one pair", 260)
    t = d.loc[train]
    for light, g in t.groupby("light"):
        for col, asc in (("lap_p90_tile", True), ("burnt_share", False), ("dark_share", False), ("contrast", True)):
            s = g.sort_values(col, ascending=asc)
            ranks = [0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 450]
            cells = [(r.image_id, [r.image_id, f"rank {k}: {col}={getattr(r, col):.3f}"])
                     for k, r in zip(ranks, s.iloc[ranks].itertuples())]
            sheet([cells[:6], cells[6:]], GALLERIES / "calibration" / f"quality_{light}_{col}.jpg",
                  f"{light}: weakest {col} (training only)", 260)
    print("similarity of local same-light training pairs:", np.round(np.quantile(sim, [.5, .9, .99, .999]), 3))
    print(t.groupby("light")[["lap_p90_tile", "burnt_share", "dark_share", "contrast", "brightness"]]
          .quantile([.001, .01, .05, .5, .95, .99]).round(3).to_string())


if __name__ == "__main__":
    data = load()
    for gap in (3, 4, 5, 6):
        s = data.assign(s=add_stops(data, gap)).query("split == 'train'").groupby("s").size()
        print(f"gap {gap}s: {len(s)} training stops, median {s.median():.0f} photos, "
              f"share with 7-9 photos {s.between(7, 9).mean():.2f}, max {s.max()}")
    calibrate(data, features(data))
