"""Build the cleaned training list campus_clean_v1 from the original audit tables (docs/CAMPUS_CLEAN_V1.txt).

    .venv/Scripts/python scripts/campus_clean_v1.py

Lawn suspect sequence (Tal, 31.12): of every pair (suspect photo, similar day_2 photo) keep the one with the lower
reported GPS error. No GPS median is applied.

"Removing" means leaving a photo out of the new training list. No source photo, original table or validation
label is changed. No training is run.
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from campus_audit_analyze import nearest_train, simulate
from campus_audit_base import OUT as AUDIT, features, load, sheet
from campus_clean import load_split
from utils import PROJECT_DIR, R, gps_to_metres, haversine

NAME = "campus_clean_v1"
OUT = PROJECT_DIR / "outputs" / NAME
BASE_TRAIN, BASE_VAL = 4649, 821

PIN = (31.2617779, 34.8038087)          # WGS84, supplied by Rotem (manual map pin)
PIN_IDS = ["IMG_0922_95f107e6", "IMG_0923_915c0d5a", "IMG_0924_8c14c014", "IMG_0926_c0fda6d0"]
REVIEW_GPS_IDS = ["IMG_9012_a05ca796", "IMG_9282_95f6d3f3", "IMG_1144_742583f8", "IMG_1145_795a9713"]
BLURRY = "IMG_1518_d54830e6"
# train photo -> the validation photo it overlaps (manual decision, not proven leakage)
OVERLAP_REMOVE = {"IMG_2023 (1)_23b48b21": "IMG_2873_732248eb", "IMG_2171_88aca851": "IMG_1670_ae9b71f3",
                  "IMG_1161_4ae25226": "IMG_8346_531ac709", "IMG_9224_da32bfc5": "IMG_2845_8d5c0be5"}
OVERLAP_KEEP = {"IMG_1168_f093f3ea": "IMG_8345_8b579438", "IMG_1170_a3943764": "IMG_8347_c672ae23"}
ANCHORS = [1868, 1874, 1888, 1891, 1892, 1895, 1896]
LAWN_RANGES = ((1853, 1856), (1866, 1896))   # lawn day_1, second iPhone 17: the pairs Tal reviewed


def one(d, image_id, split):
    """The single row of an id in the expected split; never an approximate match."""
    hit = d.index[d["image_id"] == image_id]
    assert len(hit) == 1 and d["split"][hit[0]] == split, f"{image_id}: {len(hit)} rows / wrong split"
    return hit[0]


def lawn_candidates(d, f):
    """The suspect lawn photos, each paired with its most similar day_2 photo."""
    number = d["original_name"].str.extract(r"IMG_(\d+)")[0].astype(float)
    group = d.index[(d.split == "train") & (d.area == "Lawn") & (d["round"] == "day_1")
                    & d.original_name.str.contains(r"\(1\)")
                    & np.logical_or.reduce([number.between(*r) for r in LAWN_RANGES])]
    group = d.loc[group].sort_values("time").index
    ref = d.index[(d.split == "train") & (d.area == "Lawn") & (d["round"] == "day_2")]
    sim = f[group] @ f[ref].T
    best = ref[sim.argmax(1)]
    t = d.loc[group, ["image_id", "time", "x_m", "y_m", "latitude", "longitude", "gps_h_error_m", "heading_deg"]].copy()
    t["anchor"] = number[group].isin(ANCHORS)
    t["day2_match"] = d.image_id[best].to_numpy()
    t["day2_gps_h_error_m"] = d.gps_h_error_m[best].to_numpy()
    t["day2_similarity"] = sim.max(1).round(3)
    t["metres_to_day2_match"] = np.hypot(t.x_m.to_numpy() - d.x_m[best].to_numpy(),
                                         t.y_m.to_numpy() - d.y_m[best].to_numpy()).round(1)
    return t


def choose_duplicates(d, pairs, removed_manual, kept_manual):
    """Among the original 'visual' pairs keep the lower reported GPS error (then sharper, then id). Every photo
    removed here has a direct partner that stays."""
    links = {}
    for a, b in pairs:
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    order = sorted((n for n in links if d.image_id[n] not in removed_manual),
                   key=lambda n: (d.image_id[n] not in kept_manual,
                                  d.gps_h_error_m[n] if pd.notna(d.gps_h_error_m[n]) else np.inf,
                                  -d.lap_p90_tile[n], d.image_id[n]))
    kept, removed = set(), {}
    for n in order:
        partners = [m for m in links[n] if m in kept]
        if partners and d.image_id[n] not in kept_manual:
            removed[n] = min(partners, key=lambda m: (d.gps_h_error_m[m], -d.lap_p90_tile[m], d.image_id[m]))
        else:
            kept.add(n)
    return removed


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    d = load()                                   # original metadata of the audit, photos in gt
    f = features(d)
    assert (d.split == "train").sum() == BASE_TRAIN and (d.split == "val").sum() == BASE_VAL
    train = d.index[d.split == "train"].to_numpy()
    for i in PIN_IDS:
        r = d.loc[one(d, i, "train")]
        assert r.area == "Mexican" and r["round"] == "day_1", i
    for i in REVIEW_GPS_IDS + [BLURRY] + list(OVERLAP_REMOVE) + list(OVERLAP_KEEP):
        one(d, i, "train")
    for i in list(OVERLAP_REMOVE.values()) + list(OVERLAP_KEEP.values()):
        one(d, i, "val")

    # ---- labels ----
    new = d.copy()
    new["latitude_original"], new["longitude_original"] = d.latitude, d.longitude
    new["gps_h_error_m_original"] = d.gps_h_error_m
    new["label_source"], new["review_flag"] = "exif", ""
    for i in PIN_IDS:
        n = one(new, i, "train")
        new.loc[n, ["latitude", "longitude"]] = PIN
        new.loc[n, "label_source"] = "manual_map_pin"
        new.loc[n, "gps_h_error_m"] = np.nan      # the phone's radius does not describe the new label
    for i in REVIEW_GPS_IDS:
        new.loc[one(new, i, "train"), "review_flag"] = "gps>50m_review"

    # ---- removals ----
    manual = {BLURRY: "severe blur", **{i: "manual: reduce overlap with validation" for i in OVERLAP_REMOVE}}
    lawn_pairs = lawn_candidates(d, f)
    lawn_keep = set()
    for r in lawn_pairs.itertuples():
        worse, better = (r.image_id, r.day2_match) if r.day2_gps_h_error_m < r.gps_h_error_m \
            else (r.day2_match, r.image_id)
        manual[worse] = "lawn suspect pair: less accurate GPS"
        lawn_keep.add(better)
    assert not lawn_keep & set(manual)
    _, alternative, *_ = simulate(d, f, train)
    visual = alternative["visual"]               # {removed: representative}: the original 40 pairs
    decisions = pd.read_csv(AUDIT / "scenario_decisions.csv")
    assert set(d.image_id[list(visual)]) == set(decisions.image_id[decisions.visual == "remove"]) and len(visual) == 40
    dup = choose_duplicates(d, list(visual.items()), set(manual), set(OVERLAP_KEEP) | lawn_keep)
    removed = {one(d, i, "train"): reason for i, reason in manual.items()}
    removed.update({n: "visual duplicate (sim>=0.95)" for n in dup})
    kept = np.array([n for n in train if n not in removed])
    assert all(m in set(kept) for m in dup.values()) and len(kept) == BASE_TRAIN - len(removed)

    pair_rows = []
    for sim_removed, sim_rep in visual.items():
        x, y = sim_removed, sim_rep
        gone = [n for n in (x, y) if n in removed]
        stay = [n for n in (x, y) if n not in removed]
        if any(d.image_id[n] in manual for n in gone):
            why = "one side removed by a manual decision"
        elif len(stay) == 2:
            why = "both stay: the other side of an overlapping pair was removed"
        elif len(stay) == 1:
            why = "lower reported GPS error" if d.gps_h_error_m[stay[0]] < d.gps_h_error_m[gone[0]] \
                else "tie in error: sharper, then id" if d.gps_h_error_m[stay[0]] == d.gps_h_error_m[gone[0]] \
                else "higher error kept: manual keep or overlapping pairs"
        else:
            why = "both removed: each has another kept representative"
        pair_rows.append({"id_a": d.image_id[x], "id_b": d.image_id[y], "gps_error_a": d.gps_h_error_m[x],
                          "gps_error_b": d.gps_h_error_m[y], "sharpness_a": d.lap_p90_tile[x],
                          "sharpness_b": d.lap_p90_tile[y], "similarity": float(f[x] @ f[y]),
                          "kept": ";".join(d.image_id[stay]), "removed": ";".join(d.image_id[gone]),
                          "simulation_removed": d.image_id[x], "choice_reversed": x in set(kept) and y in removed,
                          "reason": why})
    pd.DataFrame(pair_rows).round(3).to_csv(OUT / "duplicate_pairs.csv", index=False, encoding="utf-8-sig")

    # ---- centre, x/y, files ----
    lat0, lon0 = float(new.latitude[kept].mean()), float(new.longitude[kept].mean())
    new["x_m"], new["y_m"] = gps_to_metres(new.latitude, new.longitude, lat0, lon0)
    original = pd.read_csv(AUDIT / "train_metadata.csv", dtype={"subsec": str})
    clean = original.set_index("image_name").loc[new.image_name[kept]].reset_index()
    for col in ("latitude", "longitude", "gps_h_error_m", "x_m", "y_m", "latitude_original", "longitude_original",
                "gps_h_error_m_original", "label_source", "review_flag", "stop_id", "sector", "light", "image_id"):
        clean[col] = new[col][kept].to_numpy()
    clean["error_level"] = np.where(clean.gps_h_error_m.isna(), "unknown",
                                    np.where(clean.gps_h_error_m <= 10, "ok", "high"))
    clean["high_error_flag"] = clean.error_level != "ok"
    clean.to_csv(OUT / "train_clean.csv", index=False, encoding="utf-8-sig", float_format="%.10f")
    shutil.copyfile(AUDIT / "val_metadata.csv", OUT / "val_unchanged.csv")
    centre = {"lat0": lat0, "lon0": lon0, "units": "metres, x = east, y = north", "earth_radius_m": R,
              "centre": "mean of the clean training labels", "scale": "not fitted (no training run)"}
    (OUT / "centre.json").write_text(json.dumps(centre, indent=2), encoding="utf-8")
    val = d.index[d.split == "val"].to_numpy()
    splits = PROJECT_DIR / "splits"
    (splits / f"{NAME}.json").write_text(json.dumps({
        "name": NAME, "train_csv": f"outputs/{NAME}/train_clean.csv", "val_csv": f"outputs/{NAME}/val_unchanged.csv",
        "images": "outputs/campus_audit_2026-12-29/cache/images_224/<image_id>.jpg", "centre": centre,
        "train_ids": d.image_id[kept].tolist(), "val_ids": d.image_id[val].tolist()},
        indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- KNN index of the clean list (DINOv2 features from the audit cache) ----
    tr, va, _ = load_split(NAME)
    row = {i: n for n, i in enumerate(d.image_id)}
    torch.save({"model": "dinov2_vits14",
                "train_ids": tr.image_id.tolist(), "train": torch.from_numpy(f[[row[i] for i in tr.image_id]]),
                "train_latlon": torch.tensor(tr[["latitude", "longitude"]].to_numpy(), dtype=torch.float64),
                "train_xy": torch.tensor(tr[["x_m", "y_m"]].to_numpy(), dtype=torch.float64),
                "val_ids": va.image_id.tolist(), "val": torch.from_numpy(f[[row[i] for i in va.image_id]])},
               OUT / "knn_index.pt")

    # ---- change log ----
    changes = []
    def log(n, action, reason, alt=""):
        changes.append({"image_id": d.image_id[n], "split": d.split[n], "area": d.area[n], "round": d["round"][n],
                        "action": action, "reason": reason, "alternative_id": alt,
                        "lat_before": d.latitude[n], "lon_before": d.longitude[n],
                        "lat_after": new.latitude[n], "lon_after": new.longitude[n],
                        "moved_m": round(float(haversine(d.latitude[n], d.longitude[n],
                                                         new.latitude[n], new.longitude[n])), 2),
                        "gps_error_original_m": d.gps_h_error_m[n]})
    for n in new.index[new.label_source != "exif"]:
        log(n, "gps_fix", new.label_source[n])
    lawn_alt = dict(zip(lawn_pairs.image_id, lawn_pairs.day2_match))
    for n, reason in removed.items():
        log(n, "remove", reason, d.image_id[dup[n]] if n in dup else lawn_alt.get(d.image_id[n], ""))
    for i, v in OVERLAP_KEEP.items():
        log(one(d, i, "train"), "keep", f"manual keep (shown next to validation {v})")
    log(one(d, "IMG_1160_9abfc43f", "train"), "keep", "extra CSV match of IMG_8345, not a gallery pair")
    for i in REVIEW_GPS_IDS:
        log(one(d, i, "train"), "keep_review", "reported GPS error > 50 m, no instruction to remove")
    for n in d.index[(d.split == "val") & (d.gps_h_error_m > 50)]:
        log(n, "keep", "validation is unchanged (reported GPS error > 50 m)")
    pd.DataFrame(changes).to_csv(OUT / "changes.csv", index=False, encoding="utf-8-sig", float_format="%.10f")

    lawn_pairs.round(7).to_csv(OUT / "lawn_pairs.csv", index=False, encoding="utf-8-sig")

    # ---- coverage of validation (report only) and maps ----
    before = nearest_train(d, val, set(train))
    after = nearest_train(new, val, set(kept))
    cov = d.loc[val, ["image_id", "area", "round"]].assign(before_5m_30deg=before.covered_5m_30deg,
                                                            after_5m_30deg=after.covered_5m_30deg)
    cov.to_csv(OUT / "validation_coverage.csv", index=False, encoding="utf-8-sig")
    old_xy = gps_to_metres(d.latitude, d.longitude, lat0, lon0)    # same frame for both maps
    lim = [(min(old_xy[0].min(), new.x_m.min()) - 8, max(old_xy[0].max(), new.x_m.max()) + 8),
           (min(old_xy[1].min(), new.y_m.min()) - 8, max(old_xy[1].max(), new.y_m.max()) + 8)]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for ax, title, x, y, ids, c in (
            (axes[0], "Before", old_xy[0], old_xy[1], train, before),
            (axes[1], NAME, new.x_m.to_numpy(), new.y_m.to_numpy(), kept, after)):
        miss = val[~(c.covered_5m_30deg == True).to_numpy()]  # noqa: E712
        ax.scatter(x[ids], y[ids], s=4, c="#9ecae1", label=f"training ({len(ids)})")
        ax.scatter(x[val], y[val], s=5, c="#444444", label=f"validation ({len(val)})")
        ax.scatter(x[miss], y[miss], s=40, c="red", marker="x", label=f"no training within 5 m & 30 deg ({len(miss)})")
        ax.set(xlim=lim[0], ylim=lim[1], aspect="equal", title=title, xlabel="x east (m)", ylabel="y north (m)")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "coverage_before_after.png", dpi=130)
    plt.close(fig)

    # ---- checks ----
    assert set(PIN_IDS) <= set(tr.image_id) and np.allclose(tr.set_index("image_id").loc[PIN_IDS, ["latitude", "longitude"]], PIN)
    assert not ({BLURRY, *OVERLAP_REMOVE} & set(tr.image_id)) and set(OVERLAP_KEEP) <= set(tr.image_id)
    assert len(va) == BASE_VAL and (OUT / "val_unchanged.csv").read_bytes() == (AUDIT / "val_metadata.csv").read_bytes()
    assert tr.image_id.is_unique and len(tr) == BASE_TRAIN - len(removed)

    reasons = pd.Series(removed).value_counts()
    counts = pd.DataFrame({"before": d.loc[train].groupby(["area", "round"]).size(),
                           "after": d.loc[kept].groupby(["area", "round"]).size()}).reset_index()
    fixes = [c for c in changes if c["action"] == "gps_fix"]
    lines = [f"# {NAME}: סיכום הניקוי", "", "לא אומן מודל. תמונות המקור, הטבלאות המקוריות והוולידציה לא שונו.", "",
             "## ספירות", "", "| אזור | סבב | לפני | אחרי | הוסרו |", "|---|---|---:|---:|---:|"]
    lines += [f"| {r.area} | {r.round} | {r.before} | {r.after} | {r.before - r.after} |" for r in counts.itertuples()]
    lines += [f"| סך הכול | | {BASE_TRAIN} | {len(kept)} | {len(removed)} |", "",
              f"- ולידציה: {BASE_VAL} לפני ואחרי, עותק זהה בית לבית.", "", "## הסרות ייחודיות לפי סיבה", "",
              "| סיבה | כמות |", "|---|---:|"]
    lines += [f"| `{k}` | {v} |" for k, v in reasons.items()]
    reversed_n = sum(r["choice_reversed"] for r in pair_rows)
    lines += ["", f"- כפילויות: 40 זוגות, ב־ {reversed_n} מהם נבחר נציג הפוך מהסימולציה. פירוט: `duplicate_pairs.csv`.",
              "- התנגשויות בין החלטה ידנית לכלל הכפילויות: "
              + (str(sum(r["reason"] != "lower reported GPS error" and not r["reason"].startswith("tie") for r in pair_rows)) or "0") + ".",
              "- ארבע ההסרות מול הוולידציה הן החלטה ידנית לצמצום חפיפה, בלי קביעה שהוכחה זליגה.", "",
              "## תיקוני GPS", "", "| image_id | סוג | הזזה במטרים | לפני | אחרי |", "|---|---|---:|---|---|"]
    lines += [f"| `{c['image_id']}` | `{c['reason']}` | {c['moved_m']} | {c['lat_before']:.7f}, {c['lon_before']:.7f} "
              f"| {c['lat_after']:.7f}, {c['lon_after']:.7f} |" for c in fixes]
    lines += ["", "## רצף המדשאה הבעייתי", "",
              f"- החלטה (31.12): מכל צמד נשארת התמונה עם אי־הדיוק הנמוך. הוצאו {len(lawn_pairs)} תמונות מהסבב הראשון "
              "ונשמרו התמונות הדומות מהסבב השני.",
              "- לא הוחל חציון GPS. הפירוט: `lawn_pairs.csv`."]
    lines += ["", "## חריגים שנותרו", "",
              "- מסומנות לבדיקה, בלי סינון: " + ", ".join(f"`{i}`" for i in REVIEW_GPS_IDS) + ".",
              "- תמונת הוולידציה מעל 50 מ׳ נשארה ללא שינוי.", "",
              "## כיסוי הוולידציה (5 מ׳ ו־30°)", "",
              f"- לפני: {int(before.covered_5m_30deg.sum())} מתוך {BASE_VAL}. אחרי: {int(after.covered_5m_30deg.sum())}.",
              "- המספר לדיווח בלבד ולא שימש לבחירת הסרות. מפה: `coverage_before_after.png`.", "",
              "## מרכז ומטמון", "",
              f"- מרכז חדש: {lat0:.8f}, {lon0:.8f}. הטעינה: `load_split` ב־ `src/campus_clean.py`, שמחשבת X,Y גם לוולידציה.",
              "- אינדקס KNN: `knn_index.pt` (DINOv2). מטמון ResNet18 לא נבנה.", "",
              "## הרצה חוזרת", "", "```", ".venv\\Scripts\\python.exe scripts\\campus_clean_v1.py", "```", ""]
    (OUT / "CLEANING_SUMMARY_HE.md").write_text("\n".join(lines), encoding="utf-8")
    print(counts.to_string(index=False))
    print(reasons.to_string())
    print(f"train {BASE_TRAIN} -> {len(kept)} | reversed {reversed_n} | coverage 5m "
          f"{int(before.covered_5m_30deg.sum())} -> {int(after.covered_5m_30deg.sum())}")
    print(pd.DataFrame(changes).groupby("action").size().to_string())
    print(pd.DataFrame(pair_rows).reason.value_counts().to_string())
    print(pd.DataFrame(fixes)[["image_id", "moved_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
