"""Small review pack requested on 31.12: five folders with PDF documents and id lists. Reads the audit outputs.

    .venv/Scripts/python scripts/campus_audit_review_pack.py
"""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

import _path  # noqa: F401
import pillow_heif
from campus_audit_base import OUT, THUMBS, angle_diff, load
from utils import PROJECT_DIR

pillow_heif.register_heif_opener()
PACK = PROJECT_DIR / "outputs" / "review_2026-12-31"
SOURCE = PROJECT_DIR / "תמונות V2"
FONT = ImageFont.load_default(size=17)
TITLE = ImageFont.load_default(size=26)


def pdf(cells, path, title, ncols, nrows, width=420):
    """Pages of photo cells; a cell is (image_id, caption lines)."""
    cell_w, cell_h = width + 16, int(width * 4 / 3) + 135
    pages = []
    per = ncols * nrows
    for start in range(0, len(cells), per):
        page = Image.new("RGB", (ncols * cell_w + 16, nrows * cell_h + 60), "white")
        draw = ImageDraw.Draw(page)
        draw.text((16, 14), f"{title}   (page {start // per + 1}/{(len(cells) - 1) // per + 1})", fill="black", font=TITLE)
        for k, (image_id, caption) in enumerate(cells[start:start + per]):
            x, y = 16 + (k % ncols) * cell_w, 56 + (k // ncols) * cell_h
            im = Image.open(THUMBS / f"{image_id}.jpg").convert("RGB")
            im = ImageOps.contain(im, (width, int(width * 4 / 3)))
            page.paste(im, (x, y))
            draw.multiline_text((x, y + im.height + 6), "\n".join(caption), fill="black", font=FONT, spacing=4)
        pages.append(page)
    path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=110, quality=90)


def main():
    d = load()
    info = d.set_index("image_id", drop=False)

    def cell(i, *extra):
        r = info.loc[i]
        return i, [f"{i}  [{r.split}]", f"{r.area}, {r['round']}, {r.time:%H:%M:%S}",
                   f"GPS accuracy {r.gps_h_error_m:.1f} m", *extra]

    # 1. reported accuracy above 50 m
    bad = d[d.gps_h_error_m > 50].sort_values(["split", "gps_h_error_m"], ascending=[True, False])
    folder = PACK / "1_gps_over_50m"
    pdf([cell(r.image_id, f"lat {r.latitude:.6f}, lon {r.longitude:.6f}") for r in bad.itertuples()],
        folder / "gps_over_50m.pdf",
        f"Reported GPS accuracy above 50 m: {(bad.split == 'train').sum()} training + {(bad.split == 'val').sum()} validation",
        3, 3)
    bad[["image_id", "split", "area", "round", "gps_h_error_m", "latitude", "longitude", "source_path"]] \
        .to_csv(folder / "gps_over_50m.csv", index=False, encoding="utf-8-sig")

    # 2. lawn day_1: two iPhone 17 phones shooting in parallel (interleaved sequence)
    g = d[(d.area == "Lawn") & (d["round"] == "day_1") & (d.split == "train")].sort_values(["time", "original_name"])
    stream = np.where(g.original_name.str.contains(r" \(\d\)"), "B (files with (1))", "A")
    g = g.assign(phone=stream)
    both = g.groupby("phone").time.agg(["min", "max"])
    start, end = both["min"].max(), both["max"].min()
    overlap = g[(g.time >= start) & (g.time <= end)]
    prev = overlap.shift()
    seconds = (overlap.time - prev.time).dt.total_seconds().clip(lower=1)
    overlap = overlap.assign(metres_from_previous=np.hypot(overlap.x_m - prev.x_m, overlap.y_m - prev.y_m).round(1))
    overlap = overlap.assign(implied_speed_m_s=(overlap.metres_from_previous / seconds).round(1),
                             phone_changed=overlap.phone != prev.phone)
    folder = PACK / "2_lawn_sequence"
    folder.mkdir(parents=True, exist_ok=True)
    overlap[["time", "original_name", "phone", "x_m", "y_m", "metres_from_previous", "implied_speed_m_s",
             "phone_changed", "heading_deg", "gps_h_error_m", "image_id", "source_path"]] \
        .round(2).to_csv(folder / "lawn_day1_sequence.csv", index=False, encoding="utf-8-sig")
    worst = overlap[overlap.phone_changed].implied_speed_m_s.idxmax()
    k = overlap.index.get_loc(worst)
    pdf([cell(r.image_id, f"phone {r.phone}", f"{r.metres_from_previous} m from previous row")
         for r in overlap.iloc[max(0, k - 6):k + 6].itertuples()], folder / "lawn_day1_sample.pdf",
        "Lawn day_1: consecutive rows by capture time, two phones interleaved", 4, 3, 320)

    # 3. the 40 visual repeats (similarity >= 0.95), each next to the kept photo that replaces it
    decisions = pd.read_csv(OUT / "scenario_decisions.csv")
    features = __import__("torch").load(OUT / "cache" / "dinov2_vits14.pt", weights_only=False)
    f = features["features"].numpy()
    row_of = {i: n for n, i in enumerate(features["ids"])}
    removed = decisions.image_id[decisions.visual == "remove"].tolist()
    kept = d[(d.split == "train") & d.image_id.isin(decisions.image_id[decisions.visual == "keep"])]
    pairs = []
    for i in removed:
        r = info.loc[i]
        near = kept[(np.hypot(kept.x_m - r.x_m, kept.y_m - r.y_m) <= 5) & (kept.light == r.light)
                    & (angle_diff(kept.heading_deg, r.heading_deg) <= 30)]
        sim = f[[row_of[j] for j in near.image_id]] @ f[row_of[i]]
        best = near.iloc[int(sim.argmax())]
        pairs.append({"duplicate_id": i, "kept_id": best.image_id, "area": r.area, "round": r["round"],
                      "similarity": round(float(sim.max()), 3),
                      "distance_m": round(float(np.hypot(best.x_m - r.x_m, best.y_m - r.y_m)), 2),
                      "heading_diff": round(float(angle_diff(best.heading_deg, r.heading_deg)), 1),
                      "duplicate_source": r.source_path, "kept_source": best.source_path})
    pairs = pd.DataFrame(pairs).sort_values("similarity", ascending=False)
    assert len(pairs) == len(removed) and (pairs.similarity >= 0.95).all()
    folder = PACK / "3_duplicates_40"
    cells = []
    for n, p in enumerate(pairs.itertuples(), 1):
        cells.append(cell(p.duplicate_id, f"pair {n}: DUPLICATE (simulated removal)"))
        cells.append(cell(p.kept_id, f"pair {n}: KEPT  sim={p.similarity} d={p.distance_m}m dh={p.heading_diff}"))
    pdf(cells, folder / "duplicates_40_pairs.pdf", f"{len(pairs)} visual repeats (left) and the kept photo (right)", 2, 4, 330)
    pairs.to_csv(folder / "duplicates_40.csv", index=False, encoding="utf-8-sig")

    # 4. the severely blurred photo, full resolution copy (the source is only read)
    flags = pd.read_csv(OUT / "quality_flags.csv")
    folder = PACK / "4_blurry"
    folder.mkdir(parents=True, exist_ok=True)
    for i in flags.image_id[flags.flag == "severe"]:
        with Image.open(SOURCE / info.loc[i].source_path) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(folder / f"{i}.jpg", quality=95)

    # 5. the 7 suspicious training / validation pairs
    leak = pd.read_csv(OUT / "leakage_review.csv")
    folder = PACK / "5_train_val_suspects"
    cells = []
    for n, p in enumerate(leak.itertuples(), 1):
        cells.append(cell(p.val_id, f"pair {n}: VALIDATION"))
        cells.append(cell(p.train_id, f"pair {n}: TRAIN  sim={p.similarity} d={p.distance_m}m",
                          f"dh={p.heading_diff}  {p.seconds_apart} s apart"))
    pdf(cells, folder / "train_val_suspects_7.pdf", "Suspicious pairs: validation (left), training (right)", 2, 4, 330)
    pdf(cells, folder / "train_val_suspects_overview.pdf", "All 7 suspicious pairs", 4, 4, 300)
    leak.to_csv(folder / "train_val_suspects_7.csv", index=False, encoding="utf-8-sig")
    print(f"gps>50m {len(bad)} | lawn overlap rows {len(overlap)} {start:%H:%M:%S}-{end:%H:%M:%S}, "
          f"phone changes {int(overlap.phone_changed.sum())} | duplicates {len(pairs)} | "
          f"severe blur {(flags.flag == 'severe').sum()} | leakage pairs {len(leak)}")


if __name__ == "__main__":
    main()
