"""Collects the existing lawn figures and tables into one Hebrew PDF (no training, reads outputs only).

    python scripts/make_summary_pdf.py

Writes outputs/DL_Project_summary.pdf; intermediate HTML and images go to outputs/summary_pdf/.
The PDF is printed with Microsoft Edge (headless), so Hebrew right-to-left works without extra packages.
"""
import _path  # noqa: F401
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from plot_satellite import EARTH_PX, fetch_tile, to_pixel
from utils import DL_DATA_ROOT, DL_OUTPUT_ROOT, gps_to_metres, haversine

OUT = DL_OUTPUT_ROOT / "summary_pdf"
PDF = DL_OUTPUT_ROOT / "DL_Project_summary.pdf"
SPLIT = Path(__file__).resolve().parent.parent / "splits" / "מדשאה_v1.json"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EXP1 = DL_OUTPUT_ROOT / "exp1_compare"
EXP2 = DL_OUTPUT_ROOT / "exp2_dinov2"


def shrink(src, width=1800):
    """JPEG copy of a figure, so the PDF stays small."""
    img = Image.open(src).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    name = f"{src.parent.name}_{src.stem}.jpg"
    img.save(OUT / name, quality=88)
    return name


def halves(src, cut):
    """Splits a tall figure into two images at pixel row `cut` (between two rows of photos)."""
    img = Image.open(src).convert("RGB")
    names = [f"{src.stem}_part{i}.jpg" for i in (1, 2)]
    img.crop((0, 0, img.width, cut)).save(OUT / names[0], quality=88)
    img.crop((0, cut, img.width, img.height)).save(OUT / names[1], quality=88)
    return names


def map_local(split, meta):
    """Training and validation positions in local metres, centred on the training mean."""
    train, val = meta.loc[split["train"]], meta.loc[split["val"]]
    lat0, lon0 = train["latitude"].mean(), train["longitude"].mean()
    fig, ax = plt.subplots(figsize=(8, 7.6))
    for df, color, size, label in [(train, "tab:orange", 14, "training"), (val, "tab:blue", 46, "validation")]:
        x, y = gps_to_metres(df["latitude"], df["longitude"], lat0, lon0)
        ax.scatter(x, y, s=size, c=color, edgecolors="black", linewidths=0.3, label=f"{label} ({len(df)})")
    ax.set_aspect("equal")
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")
    ax.set_title("Lawn: training and validation photo positions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "map_local.png", dpi=150)
    plt.close(fig)
    return "map_local.png"


def map_satellite(split, meta, z=18, margin=15.0):
    """The same positions on Esri imagery (cached tiles; only tile numbers are sent)."""
    names = split["train"] + split["val"]
    df = meta.loc[names]
    m_per_px = EARTH_PX * math.cos(math.radians(df["latitude"].mean())) / (256 * 2 ** z)
    px, py = to_pixel(df["latitude"].to_numpy(), df["longitude"].to_numpy(), z)
    pad = margin / m_per_px
    left, top = int(px.min() - pad), int(py.min() - pad)
    w, h = int(px.max() + pad) - left, int(py.max() + pad) - top
    cache = DL_OUTPUT_ROOT / "satellite_tiles"
    canvas = Image.new("RGB", (w, h))
    for tx in range(left // 256, (left + w) // 256 + 1):
        for ty in range(top // 256, (top + h) // 256 + 1):
            canvas.paste(fetch_tile(z, tx, ty, cache), (tx * 256 - left, ty * 256 - top))
    x, y = px - left, py - top
    n = len(split["train"])
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.5))
    ax.imshow(canvas, interpolation="bilinear")
    ax.scatter(x[:n], y[:n], s=14, c="tab:orange", edgecolors="black", linewidths=0.3, label=f"training ({n})")
    ax.scatter(x[n:], y[n:], s=46, c="deepskyblue", edgecolors="black", linewidths=0.5,
               label=f"validation ({len(names) - n})")
    ax.text(w - 2, h - 2, "Imagery: Esri, Maxar, Earthstar Geographics", color="white", fontsize=7,
            ha="right", va="bottom")
    ax.legend(loc="upper left")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "map_satellite.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "map_satellite.png"


def successes(per_image, meta, method, title, n=4):
    """The n validation photos with the smallest error, each next to the training photo KNN retrieved."""
    rows = per_image[(per_image["method"] == method) & (per_image["quota"].astype(str) == "all")]
    rows = rows.sort_values("error_m").head(n)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 9.4))
    for col, r in enumerate(rows.itertuples()):
        q, t = meta.loc[r.query], meta.loc[r.neighbour]
        dist = haversine(q["latitude"], q["longitude"], t["latitude"], t["longitude"])
        for row, (name, label) in enumerate([(r.query, "validation query"), (r.neighbour, "retrieved training photo")]):
            img = Image.open(DL_DATA_ROOT / "images" / name)
            img.thumbnail((600, 600))
            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{label}\n{name[:8]}" + (f" | error {dist:.1f} m" if row else ""), fontsize=9)
            axes[row, col].axis("off")
    fig.suptitle(title)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(OUT / f"success_{method}.jpg", dpi=130)
    plt.close(fig)
    return f"success_{method}.jpg"


def table(header, rows):
    head = "".join(f"<th>{c}</th>" for c in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table dir="rtl"><tr>{head}</tr>{body}</table>'


def figure(src, caption, height=232):
    return f'<figure><img src="{src}" style="max-height:{height}mm"><figcaption>{caption}</figcaption></figure>'


def page(title, *parts, wide=False):
    return f'<section class="{"wide" if wide else ""}"><h2>{title}</h2>{"".join(parts)}</section>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    meta = pd.read_csv(DL_DATA_ROOT / "metadata_full.csv", encoding="utf-8-sig").set_index("image_name")
    per_image = pd.read_csv(EXP2 / "per_image.csv", encoding="utf-8-sig")

    res1 = pd.read_csv(EXP1 / "results.csv")
    methods = {"0_centre": "ניחוש מרכז האימון", "B_cnn": "CNN קטנה מאפס",
               "A_resnet18": "ResNet18 מאומנת מראש, רגרסיה", "C_knn_k1": "ResNet18 קפואה + KNN (k=1)"}
    rows1 = []
    for key, label in methods.items():
        tr = res1[(res1["method"] == key) & (res1["split"] == "train")].iloc[0]
        va = res1[(res1["method"] == key) & (res1["split"] == "val")].iloc[0]
        rows1.append([label, f"{tr.median_m:.1f}", f"{va.median_m:.1f}", f"{va.p90_m:.1f}", f"{va.within_10m:.0%}"])
    table1 = table(["שיטה", "חציון אימון (מ')", "חציון ולידציה (מ')", "אחוזון 90 (מ')", "עד 10 מ'"], rows1)

    res2 = pd.read_csv(EXP2 / "metrics.csv")
    table2 = table(["רשת (KNN, k=1)", "חציון (מ')", "ממוצע (מ')", "אחוזון 90 (מ')", "עד 10 מ'"],
                   [[{"resnet18": "ResNet18", "dinov2": "DINOv2 ViT-S/14"}[r.method], f"{r.median_m:.1f}",
                     f"{r.mean_m:.1f}", f"{r.p90_m:.1f}", f"{r.pct_within_10m:.0f}%"] for r in res2.itertuples()])

    comp = pd.read_csv(DL_OUTPUT_ROOT / "exp4_angles_dinov2" / "comparison.csv", encoding="utf-8-sig")
    table5 = table(["מקסימום כיוונים לנקודה", "רשת", "תמונות", "חציון (מ')", "אחוזון 90 (מ')", "עד 10 מ' (%)"],
                   [["הכול" if str(r.quota) == "all" else r.quota, r.model, r.photos, f'<bdi>{r.median_m}</bdi>',
                     f'<bdi>{r.p90_m}</bdi>', f'<bdi>{r.pct_within_10m}</bdi>'] for r in comp.itertuples()])

    figs = EXP1 / "figures"
    audit = EXP1 / "knn_audit"
    sections = [
        page("1. מפות פריסה של תמונות האימון והוולידציה",
             "<p>מדשאה: 340 תמונות אימון (22.12, 10:59-11:17), 33 תמונות ולידציה שצולמו בנפרד (15:01-15:06). "
             "אלה התמונות שעליהן רצו כל הניסויים בקובץ.</p>",
             figure(map_local(split, meta), "מיקומים במטרים מקומיים")),
        page("1. מפת לוויין של המדשאה",
             figure(map_satellite(split, meta), "אותם מיקומים על צילום לוויין. דיוק ה-GPS הוא כמה מטרים")),
        page("1. כיסוי כל ארבעת האזורים (עדיין בלי חלוקה לאימון וולידציה)",
             figure(shrink(DL_OUTPUT_ROOT / "maps" / "photo_coverage_satellite.png"),
                    "1,223 תמונות, לפי שעת הצילום. לא שימשו באף ניסוי בקובץ", 160), wide=True),
        page("2. גרפי אימון וולידציה",
             figure(shrink(figs / "learning_curves.png"),
                    "הפסד וחציון שגיאה לפי epoch. קו רציף: אימון. קו מקווקו: ולידציה. "
                    "חציון האימון בגרף נמדד תוך כדי אימון, עם אוגמנטציה", 95),
             table1,
             "<p>ל-KNN ולניחוש המרכז אין גרף אימון, כי אין בהם אימון. שגיאת האימון של KNN מחושבת בלי נקודת "
             "העמידה של התמונה עצמה.</p>", wide=True),
        page("3. תחזיות מול מיקומי אמת: ניסוי 1",
             figure(shrink(figs / "val_map_pred_vs_true.png", 2200),
                    "ירוק: מיקום אמת. אדום: תחזית. אפור: תמונות אימון", 70),
             figure(shrink(figs / "val_error_hist.png"), "התפלגות שגיאות הוולידציה", 85), wide=True),
        page("3. תחזיות מול מיקומי אמת: ResNet18 מול DINOv2",
             figure(shrink(EXP2 / "val_map_pred_vs_true.png"), "KNN עם k=1 על תכונות קפואות", 125),
             table2,
             "<p>רווחי הסמך (bootstrap) להפרשים בין שתי הרשתות כוללים אפס: היתרון של DINOv2 לא מוכח.</p>", wide=True),
        page("4. דוגמאות להצלחות: ResNet18 + KNN",
             figure(successes(per_image, meta, "resnet18", "ResNet18 + KNN: 4 smallest validation errors"),
                    "למעלה: תמונת ולידציה. למטה: תמונת האימון שנבחרה", 165), wide=True),
        page("4. דוגמאות להצלחות: DINOv2 + KNN",
             figure(successes(per_image, meta, "dinov2", "DINOv2 + KNN: 4 smallest validation errors"),
                    "למעלה: תמונת ולידציה. למטה: תמונת האימון שנבחרה", 165), wide=True),
        page("4. הטובות והגרועות של KNN",
             figure(shrink(figs / "knn_best_worst_val.png"), "4 הטובות ו-4 הגרועות (ResNet18)"), wide=True),
        *[page(f"4. השוואת תמונות שכנות ({i} מתוך 4)",
               figure(shrink(audit / f"similar_views_page_0{i}.png", 1100),
                      "שאילתה, השכן ש-KNN (ResNet18) בחר, ותמונת אימון שצולמה קרוב ובכיוון דומה"))
          for i in range(1, 5)],
        page("4. מקרים ש-DINOv2 תיקן",
             figure(shrink(EXP2 / "cases_two_largest.png"), "שתי השגיאות הגדולות של ResNet18")),
        *[page(f"4. מקרים ש-DINOv2 החמיר ({i} מתוך 2)", figure(src, "להשוואה הוגנת: גם מקרים שנכשלו", 240))
          for i, src in enumerate(halves(EXP2 / "cases_dinov2_worse.png", 1497), 1)],
        page("5. מספר כיווני צילום: ResNet18",
             figure(shrink(DL_OUTPUT_ROOT / "exp3_angles" / "error_vs_directions.png"),
                    "ממוצע וסטיית תקן על 10 בחירות של כיוונים", 100),
             "<p>ב-4 כיוונים השגיאה גדולה בבירור. מ-8 ומעלה ההבדלים קטנים. ב-12, בשלוש מתוך 21 נקודות היו פחות "
             "מ-12 תמונות.</p>", wide=True),
        page("5. מספר כיווני צילום: ResNet18 מול DINOv2",
             figure(shrink(DL_OUTPUT_ROOT / "exp4_angles_dinov2" / "directions_resnet_vs_dinov2.png"),
                    "אותן תמונות ואותם זרעים בשתי הרשתות", 72),
             table5,
             "<p>סטיית התקן משקפת רק את בחירת הכיוונים, לא אי-ודאות על תמונות ולידציה חדשות. "
             "לא נבדקה העברה של תקציב התמונות לנקודות עמידה נוספות.</p>", wide=True),
    ]

    css = """
    @page { size: A4; margin: 12mm; }
    body { font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; margin: 0; color: #111; }
    h1 { font-size: 20pt; margin: 0 0 2mm; } h2 { font-size: 14pt; margin: 0 0 4mm; }
    section { break-after: page; } section:last-child { break-after: auto; }
    figure { margin: 0 0 5mm; text-align: center; break-inside: avoid; }
    @page wide { size: A4 landscape; margin: 12mm; } section.wide { page: wide; }
    img { max-width: 100%; }
    figcaption { font-size: 9.5pt; color: #444; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 4mm; font-size: 10pt; }
    th, td { border: 1px solid #999; padding: 1.2mm 2mm; text-align: center; }
    th { background: #eee; }
    """
    cover = ('<section><h1>Campus Image-to-GPS: ריכוז תוצאות ביניים</h1>'
             "<p>ניסויי המדשאה, 22-23.12. כל התוצאות ראשוניות: 33 תמונות ולידציה, אזור אחד, טלפון אחד.</p>"
             + table(["סעיף", "תוכן"], [["1", "מפות פריסה של תמונות אימון וולידציה"],
                                        ["2", "גרפי אימון וולידציה של המודלים"],
                                        ["3", "תחזיות מול מיקומי אמת"],
                                        ["4", "תמונות שכנות ודוגמאות להצלחות"],
                                        ["5", "ניסויי מספר כיווני הצילום"]])
             + "</section>")
    html = OUT / "summary.html"
    html.write_text(f'<!DOCTYPE html><html lang="he" dir="rtl"><meta charset="utf-8"><style>{css}</style>'
                    f'<body>{cover}{"".join(sections)}</body></html>', encoding="utf-8")

    PDF.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={OUT / 'edge_profile'}", f"--print-to-pdf={PDF}", html.resolve().as_uri()],
                   check=True, timeout=180)
    print(f"{PDF} ({PDF.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
