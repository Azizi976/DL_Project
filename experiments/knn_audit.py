"""Experiment 1 audit: visual error analysis of C_knn_k1 on the validation photos. No training.

Reads the saved split, knn.pt and headings; writes ONLY into --out. Run from the project folder:
    python experiments/knn_audit.py
"""
import _path  # noqa: F401
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from dataset import GPSDataset, make_transform
from models import extract_features, resnet18_features
from utils import DL_CACHE_ROOT, DL_DATA_ROOT, DL_OUTPUT_ROOT, PROJECT_DIR, gps_to_metres, haversine

COVER_M, COVER_DEG = 10.0, 30.0
HIGH_ERROR_M = 10.0   # "high error" when deciding what to inspect by eye
ROWS_PER_PAGE = 3
MANUAL = ["manual_cause", "next_action"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=PROJECT_DIR / "splits" / "מדשאה_v1.json", type=Path)
    p.add_argument("--data", default=DL_DATA_ROOT, type=Path)
    p.add_argument("--run", default=DL_OUTPUT_ROOT / "exp1_compare", type=Path)
    p.add_argument("--headings", default=DL_OUTPUT_ROOT / "headings.csv", type=Path)
    p.add_argument("--cache", default=DL_CACHE_ROOT / "images_224", type=Path)
    p.add_argument("--out", default=None, type=Path)
    return p.parse_args()


def heading_diff(a, b):
    """Circular difference in degrees, 0..180. NaN if a heading is missing."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def short_id(name):
    return name.rsplit("_", 1)[0]


def fmt_deg(v):
    return "N/A" if np.isnan(v) else f"{v:.0f}°"


def build_table(args):
    split = json.loads(args.split.read_text(encoding="utf-8"))
    train_names, val_names = split["train"], split["val"]
    meta = pd.read_csv(args.data / "metadata_full.csv", encoding="utf-8-sig").set_index("image_name")
    head = pd.read_csv(args.headings).set_index("image_name")["heading"]
    knn = torch.load(args.run / "knn.pt", weights_only=False)
    assert knn["k"] == 1 and len(knn["features"]) == len(train_names)

    def metres(names):
        d = meta.loc[names]
        return np.column_stack(gps_to_metres(d["latitude"], d["longitude"], knn["lat0"], knn["lon0"]))

    xy_train, xy_val = metres(train_names), metres(val_names)
    # The saved vectors follow the split order; check it against the saved positions
    assert np.abs(xy_train / knn["scale"] - knn["xy"].numpy()).max() < 1e-5, "feature order differs from split"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = GPSDataset(args.cache, val_names, np.zeros((len(val_names), 2)), make_transform(train=False))
    f_val = extract_features(resnet18_features(), DataLoader(ds, batch_size=32), device)
    sim = f_val @ knn["features"].T
    top1 = sim.topk(1, dim=1).indices[:, 0].numpy()   # same tie rule as knn_predict
    top5 = sim.topk(5, dim=1).indices.numpy()
    sim = sim.numpy()

    h_train = head.reindex(train_names).to_numpy(float)
    h_val = head.reindex(val_names).to_numpy(float)

    rows = []
    for i, q in enumerate(val_names):
        dist = np.hypot(*(xy_train - xy_val[i]).T)
        tied = np.flatnonzero(dist <= dist.min() + 1e-6)
        g = min(tied, key=lambda j: train_names[j])   # ties: first by image id
        v = int(top1[i])
        diffs = heading_diff(h_train, h_val[i])
        close = dist <= COVER_M
        if np.any(close & (diffs <= COVER_DEG)):
            covered = "yes"
        elif np.any(close & np.isnan(diffs)):
            covered = "unknown"
        else:
            covered = "no"
        error, nearest = dist[v], dist[g]
        # best visually ranked training photo among those that satisfy the coverage rule (diagnosis only)
        similar = np.flatnonzero(close & (diffs <= COVER_DEG))
        s = max(similar, key=lambda j: sim[i, j]) if len(similar) else None
        rows.append({
            "query": q, "knn_top1": train_names[v], "gps_nearest": train_names[g],
            "same_neighbour": v == g, "n_gps_tied": len(tied),
            "val_x_m": xy_val[i, 0], "val_y_m": xy_val[i, 1],
            "val_lat": meta.loc[q, "latitude"], "val_lon": meta.loc[q, "longitude"],
            "query_heading": h_val[i], "knn_heading": h_train[v], "gps_nearest_heading": h_train[g],
            "knn_heading_diff": heading_diff(h_train[v], h_val[i]),
            "gps_nearest_heading_diff": heading_diff(h_train[g], h_val[i]),
            "knn_similarity": float(sim[i, v]),
            "gps_nearest_visual_rank": int((sim[i] > sim[i, g]).sum()) + 1,
            "covered_10m_30deg": covered,
            "similar_view": train_names[s] if s is not None else "",
            "similar_view_visual_rank": int((sim[i] > sim[i, s]).sum()) + 1 if s is not None else np.nan,
            "similar_view_m": dist[s] if s is not None else np.nan,
            "similar_view_heading_diff": diffs[s] if s is not None else np.nan,
            "similar_view_similarity": float(sim[i, s]) if s is not None else np.nan,
            "error_m": error, "nearest_m": nearest, "gap_m": error - nearest,
            "top5_within_10m": bool(np.any(dist[top5[i]] <= COVER_M)),
            "knn_error_haversine_m": float(haversine(
                meta.loc[q, "latitude"], meta.loc[q, "longitude"],
                meta.loc[train_names[v], "latitude"], meta.loc[train_names[v], "longitude"])),
        })
    df = pd.DataFrame(rows).sort_values(["error_m", "query"], ascending=[False, True]).reset_index(drop=True)

    # ===== checks =====
    assert len(df) == 33 and df["query"].nunique() == 33
    assert set(df["knn_top1"]) | set(df["gps_nearest"]) <= set(train_names)
    assert not set(train_names) & set(val_names)
    assert df["gap_m"].min() > -1e-6
    ref = pd.read_csv(args.run / "results.csv").query("method == 'C_knn_k1' and split == 'val'").iloc[0]
    checks = {
        "median error (m)": (ref["median_m"], float(np.median(df["knn_error_haversine_m"])), df["error_m"].median()),
        "mean error (m)": (ref["mean_m"], float(np.mean(df["knn_error_haversine_m"])), df["error_m"].mean()),
    }
    for name, (orig, hav, _) in checks.items():
        assert abs(orig - hav) < 1e-3, f"{name}: does not reproduce the original run ({hav} vs {orig})"
    return df, checks


def load_photo(data, name):
    with Image.open(data / "images" / name) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((700, 700))
        return im.copy()


def draw_gallery(df, data, out):
    pages = []
    for p, start in enumerate(range(0, len(df), ROWS_PER_PAGE), 1):
        chunk = df.iloc[start:start + ROWS_PER_PAGE]
        fig, axes = plt.subplots(ROWS_PER_PAGE, 3, figsize=(11, 15.5), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for row, (i, r) in enumerate(chunk.iterrows()):
            same = "  [SAME PHOTO]" if r["same_neighbour"] else ""
            tied = f" (tie of {r['n_gps_tied']})" if r["n_gps_tied"] > 1 else ""
            cells = [
                (r["query"], f"Validation query  #{i + 1}\n{short_id(r['query'])} | heading {fmt_deg(r['query_heading'])}\n"
                             f"train view ≤10 m & ≤30°: {r['covered_10m_30deg'].upper()}"),
                (r["knn_top1"], f"KNN top-1{same}\n{short_id(r['knn_top1'])} | error {r['error_m']:.1f} m\n"
                                f"cos {r['knn_similarity']:.3f} | Δheading {fmt_deg(r['knn_heading_diff'])}"),
                (r["gps_nearest"], f"Nearest training photo by GPS{same}\n"
                                   f"{short_id(r['gps_nearest'])} | {r['nearest_m']:.1f} m{tied}\n"
                                   f"visual rank {r['gps_nearest_visual_rank']}/340 | "
                                   f"Δheading {fmt_deg(r['gps_nearest_heading_diff'])}"),
            ]
            for col, (name, title) in enumerate(cells):
                axes[row][col].imshow(load_photo(data, name))
                axes[row][col].set_title(title, fontsize=10)
        fig.tight_layout(h_pad=3)
        path = out / f"gallery_page_{p:02d}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        pages.append(path.name)
    body = "\n".join(f'<img src="{html.escape(n)}" loading="lazy" style="width:100%;margin-bottom:24px">' for n in pages)
    (out / "gallery.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>KNN audit, experiment 1</title>"
        f"<body style='max-width:1200px;margin:auto;font-family:sans-serif'><h1>KNN top-1 audit "
        f"(sorted by error, largest first)</h1>{body}</body>", encoding="utf-8")
    return pages


def draw_similar_views(df, data, out):
    """Supplement: for high-error queries that do have a similar training view, show that view."""
    d = df[(df["covered_10m_30deg"] == "yes") & (df["error_m"] > HIGH_ERROR_M)]
    for p, start in enumerate(range(0, len(d), ROWS_PER_PAGE), 1):
        fig, axes = plt.subplots(ROWS_PER_PAGE, 3, figsize=(11, 15.5), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for row, (_, r) in enumerate(d.iloc[start:start + ROWS_PER_PAGE].iterrows()):
            cells = [
                (r["query"], f"Validation query\n{short_id(r['query'])} | heading {fmt_deg(r['query_heading'])}"),
                (r["knn_top1"], f"KNN top-1\n{short_id(r['knn_top1'])} | error {r['error_m']:.1f} m\n"
                                f"cos {r['knn_similarity']:.3f}"),
                (r["similar_view"], f"Best-ranked similar view (≤10 m, ≤30°)\n"
                                    f"{short_id(r['similar_view'])} | {r['similar_view_m']:.1f} m | "
                                    f"Δheading {fmt_deg(r['similar_view_heading_diff'])}\n"
                                    f"cos {r['similar_view_similarity']:.3f} | "
                                    f"visual rank {r['similar_view_visual_rank']:.0f}/340"),
            ]
            for col, (name, title) in enumerate(cells):
                axes[row][col].imshow(load_photo(data, name))
                axes[row][col].set_title(title, fontsize=10)
        fig.tight_layout(h_pad=3)
        fig.savefig(out / f"similar_views_page_{p:02d}.png", dpi=130)
        plt.close(fig)


def draw_scatter(df, out):
    fig, ax = plt.subplots(figsize=(8, 7))
    for flag, color, label in [("yes", "tab:green", "similar view exists (≤10 m, ≤30°)"),
                               ("no", "tab:red", "no similar view"), ("unknown", "gray", "unknown")]:
        d = df[df["covered_10m_30deg"] == flag]
        if len(d):
            ax.scatter(d["nearest_m"], d["error_m"], c=color, label=f"{label} (n={len(d)})")
    top = max(df["error_m"].max(), df["nearest_m"].max()) * 1.08
    ax.plot([0, top], [0, top], "k--", lw=1, label="y = x (best single-photo choice)")
    for _, r in df.head(4).iterrows():
        ax.annotate(short_id(r["query"]), (r["nearest_m"], r["error_m"]), fontsize=8,
                    xytext=(5, 3), textcoords="offset points")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("nearest_m: distance to the closest training photo (m)")
    ax.set_ylabel("error_m: distance to the KNN top-1 photo (m)")
    ax.set_title("Validation: coverage vs error (KNN k=1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "coverage_vs_error.png", dpi=150)
    plt.close(fig)


def write_summary(df, checks, out):
    n = len(df)
    count = lambda mask: f"{int(mask.sum())}/{n} ({100 * mask.mean():.0f}%)"
    lines = ["# KNN audit, experiment 1 (lawn, C_knn_k1)", "",
             "## 1. Within 10 m of the query", "", "| Which training photo | Within 10 m |", "|---|---|",
             f"| Nearest by GPS (upper limit) | {count(df['nearest_m'] <= COVER_M)} |",
             f"| KNN top-1 | {count(df['error_m'] <= COVER_M)} |",
             f"| At least one of the visual top-5 | {count(df['top5_within_10m'])} |", "",
             "## 2. With and without a similar training view (≤10 m and ≤30°)", "",
             "| Group | Photos | Median error (m) | Median nearest (m) | Median gap (m) |", "|---|---|---|---|---|"]
    for flag, label in [("yes", "similar view exists"), ("no", "no similar view"), ("unknown", "heading missing")]:
        d = df[df["covered_10m_30deg"] == flag]
        med = [f"{d[c].median():.1f}" if len(d) else "N/A" for c in ("error_m", "nearest_m", "gap_m")]
        lines.append(f"| {label} | {len(d)} | {med[0]} | {med[1]} | {med[2]} |")
    missing = int(df["query_heading"].isna().sum())
    lines += ["", f"Validation photos with a missing heading: {missing}/{n}. Small sample: no causal claim.", "",
              "## 3. Photos to check before the next shoot", ""]

    far = df[df["nearest_m"] > COVER_M]
    angles = df[(df["nearest_m"] <= COVER_M) & (df["covered_10m_30deg"] == "no")]
    inspect = df[(df["covered_10m_30deg"] == "yes") & (df["error_m"] > HIGH_ERROR_M)]
    for title, d in [(f"No training photo within 10 m: consider a new standing point", far),
                     ("Training photo within 10 m but no similar angle: add headings", angles),
                     (f"Similar view exists but error > {HIGH_ERROR_M:.0f} m: inspect lighting, occlusion, "
                      "look-alike buildings and GPS before reshooting", inspect)]:
        lines += [f"### {title} ({len(d)})", "",
                  "| Query | lat | lon | x, y (m) | heading | nearest (m) | error (m) |", "|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            lines.append(f"| {short_id(r['query'])} | {r['val_lat']:.6f} | {r['val_lon']:.6f} | "
                         f"{r['val_x_m']:.0f}, {r['val_y_m']:.0f} | {fmt_deg(r['query_heading'])} | "
                         f"{r['nearest_m']:.1f} | {r['error_m']:.1f} |")
        lines.append("")

    lines += ["## 4. Reproduction check", "", "| Value | Original run | Recomputed (haversine) | Local XY |",
              "|---|---|---|---|"]
    for name, (orig, hav, xy) in checks.items():
        lines.append(f"| {name} | {orig:.4f} | {hav:.4f} | {xy:.4f} |")
    lines += [f"| median nearest_m | - | - | {df['nearest_m'].median():.4f} |",
              f"| with a similar view | - | - | {(df['covered_10m_30deg'] == 'yes').sum()}/{n} |", "",
              "## 5. Findings (measured)", "",
              f"For {count(df['nearest_m'] <= COVER_M)} of the validation photos a training photo lies within 10 m, "
              f"but KNN top-1 lands within 10 m for only {count(df['error_m'] <= COVER_M)} "
              f"(visual top-5: {count(df['top5_within_10m'])}). The median gap between the chosen and the closest "
              f"training photo is {df['gap_m'].median():.1f} m. Among the {len(inspect) + int(((df['covered_10m_30deg'] == 'yes') & (df['error_m'] <= HIGH_ERROR_M)).sum())} "
              f"queries with a similar training view, {len(inspect)} still have an error above {HIGH_ERROR_M:.0f} m.",
              "", "**Limitations:** 33 validation photos, one area, one phone, one day; GPS labels are noisy "
              "(phone-reported accuracy of a few metres); heading similarity does not guarantee the same visible scene.",
              "", "**Proposed decision (to be confirmed):** add standing points where nothing is within 10 m, and "
              "improve the image similarity for queries where a similar view already exists but is not retrieved. "
              "Visual causes are hypotheses until the gallery has been reviewed by eye.", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    out = args.out or args.run / "knn_audit"
    out.mkdir(parents=True, exist_ok=True)
    df, checks = build_table(args)

    # keep the human notes from an earlier run
    csv = out / "knn_audit.csv"
    for col in MANUAL:
        df[col] = ""
    if csv.exists():
        old = pd.read_csv(csv, encoding="utf-8-sig", keep_default_na=False).set_index("query")
        for col in MANUAL:
            if col in old:
                df[col] = df["query"].map(old[col]).fillna("")
    df.to_csv(csv, index=False, encoding="utf-8-sig")

    draw_scatter(df, out)
    pages = draw_gallery(df, args.data, out)
    draw_similar_views(df, args.data, out)
    write_summary(df, checks, out)
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"{len(df)} queries, {len(pages)} gallery pages -> {out}")


if __name__ == "__main__":
    main()
