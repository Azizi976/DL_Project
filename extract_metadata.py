"""
extract_metadata.py - מוציא מטא-דאטה מתוך קבצי תמונה אל CSV ו-JSON.

שימוש:
    python extract_metadata.py <תיקיית תמונות> [--out metadata.csv] [--json metadata.json]

דרישות:  pip install pillow
(אופציונלי ל-EXIF מלא: pip install piexif - לא חובה)

מה נאסף לכל תמונה:
  * מידע על הקובץ: נתיב, שם, סיומת, גודל בבתים, תאריך שינוי, תיקיית האב (לעיתים זו התווית!)
  * מידע על התמונה: פורמט, רוחב, גובה, מצב צבע (RGB/L...), מספר ערוצים, DPI
  * EXIF (אם קיים): כל התגיות בשמות קריאים, כולל GPS
  * טקסט מוטמע (PNG text chunks / info dict): למשל תיאורים או תוויות
  * סטטיסטיקות פיקסלים: ממוצע וסטיית תקן לכל ערוץ (שימושי לנרמול בהמשך)
  * חלקי שם הקובץ: פיצול לפי _ - . רווח, כדי לזהות מזהים/תוויות שמקודדים בשם
"""
import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ExifTags, ImageStat

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def _clean(v):
    """הופך ערכי EXIF לערכים שניתנים לסריאליזציה."""
    if isinstance(v, bytes):
        try:
            return v.decode("utf-8", "replace").strip("\x00")
        except Exception:
            return v.hex()
    if isinstance(v, (tuple, list)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if hasattr(v, "numerator") and hasattr(v, "denominator"):  # IFDRational
        try:
            return float(v)
        except Exception:
            return str(v)
    return v


def read_exif(img):
    out = {}
    try:
        exif = img.getexif()
    except Exception:
        return out
    for tag_id, val in exif.items():
        out[ExifTags.TAGS.get(tag_id, str(tag_id))] = _clean(val)
    # תתי-תיקיות: Exif ו-GPS
    for ifd_id, name in ((0x8769, "Exif"), (0x8825, "GPS")):
        try:
            sub = exif.get_ifd(ifd_id)
        except Exception:
            continue
        table = ExifTags.GPSTAGS if name == "GPS" else ExifTags.TAGS
        for tag_id, val in sub.items():
            out[f"{name}.{table.get(tag_id, tag_id)}"] = _clean(val)
    return out


def filename_parts(stem):
    return [p for p in re.split(r"[_\-.\s]+", stem) if p]


def extract(path: Path, root: Path):
    st = path.stat()
    rec = {
        "path": str(path.relative_to(root)),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "parent_folder": path.parent.name,
        "file_size_bytes": st.st_size,
        "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "filename_parts": filename_parts(path.stem),
    }
    try:
        with Image.open(path) as img:
            rec.update(
                format=img.format,
                width=img.width,
                height=img.height,
                mode=img.mode,
                channels=len(img.getbands()),
                n_frames=getattr(img, "n_frames", 1),
            )
            dpi = img.info.get("dpi")
            rec["dpi"] = _clean(dpi) if dpi else None
            rec["exif"] = read_exif(img)
            # טקסט מוטמע (PNG tEXt/iTXt וכד') - בלי נתונים בינאריים גדולים
            rec["embedded_info"] = {
                k: _clean(v) for k, v in img.info.items()
                if isinstance(v, (str, int, float)) and k not in ("dpi",)
            }
            rgb = img.convert("RGB") if img.mode not in ("L", "RGB") else img
            stat = ImageStat.Stat(rgb)
            rec["pixel_mean"] = [round(x, 3) for x in stat.mean]
            rec["pixel_std"] = [round(x, 3) for x in stat.stddev]
    except Exception as e:  # קובץ פגום - לא עוצרים את הריצה
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def main():
    ap = argparse.ArgumentParser(description="Extract metadata from images")
    ap.add_argument("folder", type=Path, help="תיקיית התמונות (נסרקת רקורסיבית)")
    ap.add_argument("--out", type=Path, default=Path("metadata.csv"))
    ap.add_argument("--json", type=Path, default=Path("metadata.json"))
    a = ap.parse_args()

    if not a.folder.is_dir():
        sys.exit(f"לא נמצאה תיקייה: {a.folder}")
    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit("לא נמצאו קבצי תמונה בתיקייה.")

    records = [extract(p, a.folder) for p in files]
    a.json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # CSV שטוח: ערכים מורכבים נשמרים כ-JSON; כל תגית EXIF בעמודה משלה
    flat, cols = [], []
    for r in records:
        row = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
               for k, v in r.items() if k not in ("exif", "embedded_info")}
        for k, v in r.get("exif", {}).items():
            row[f"exif.{k}"] = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
        for k, v in r.get("embedded_info", {}).items():
            row[f"info.{k}"] = v
        flat.append(row)
        for k in row:
            if k not in cols:
                cols.append(k)
    with a.out.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig לפתיחה תקינה באקסל
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(flat)

    # סיכום קצר למסך
    errs = sum("error" in r for r in records)
    sizes = {(r.get("width"), r.get("height")) for r in records}
    print(f"עובדו {len(records)} תמונות ({errs} שגיאות)")
    print(f"גדלים שונים: {len(sizes)} | פורמטים: {sorted({r.get('format') for r in records if r.get('format')})}")
    print(f"עם EXIF: {sum(bool(r.get('exif')) for r in records)}")
    print(f"נכתב: {a.out} , {a.json}")


if __name__ == "__main__":
    main()
