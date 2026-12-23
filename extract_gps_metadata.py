"""
extract_gps_metadata.py - מוציא קואורדינטות GPS (EXIF) מתמונות טלפון ובונה dataset בפורמט הנדרש בפרויקט.

פלט (בתיקיית --out):
    metadata_full.csv  שורה לכל תמונה שנסרקה, גם אם נפסלה. הקובץ מצטבר בין הרצות:
                       הרצה חדשה מוסיפה/מעדכנת שורות ולא מוחקת תמונות מהרצות קודמות.
                       עמודות עיקריות: image_name (שם ייחודי), original_name, file_hash, source_path, area, status, has_gps, in_gt,
                       latitude, longitude, gps_h_error_m, error_level, high_error_flag
                       status = ok, או סיבת הפסילה (no GPS in EXIF / aspect ... is not 4:3 /
                       duplicate image / unreadable ...). has_gps = האם נמצא מיקום ב-EXIF.
    gt.csv             לא נוצר בהרצה רגילה. קובץ העבודה הוא metadata_full.csv. ההגשה דורשת gt.csv,
                       ולכן מייצרים אותו לפי בקשה: --gt (בסוף סריקה) או --gt-only (בלי סריקה, רק
                       מתוך metadata_full.csv הקיים). 3 עמודות בלי כותרת: image_name, latitude, longitude,
                       מכל השורות עם in_gt=True. השמות בו ובתיקיית images/ הם השמות הייחודיים.
    rejected.csv       תצוגה נוחה: רק השורות ש-status שלהן אינו ok
    images/            עותק התמונות שנכנסו ל-gt (רק עם --copy)

מזהה ייחודי: לכל תמונה נוצר image_name = <שם מקורי>_<8 תווים מ-SHA1 של תוכן הקובץ>.<סיומת>,
    למשל IMG_7029_a1b2c3d4.jpg (הסיומת תמיד jpg). המזהה יציב בין הרצות, שתי תמונות שונות עם אותו שם מקורי
    (מטלפונים שונים) מקבלות מזהים שונים, ואותה תמונה פעמיים (אותו תוכן) מסומנת duplicate image.
    קבצי המקור לא משתנים. עם --copy נשמר ב-images/ עותק JPG זקוף (EXIF orientation מוחל),
    ברזולוציה מלאה ובאיכות 95, בשם הייחודי; HEIC/PNG מומרים ל-JPG.
אזור (area): שם תיקיית המשנה של התמונה תחת תיקיית הקלט ("root" אם ישירות בשורש).
דגל שגיאה: gps_h_error_m הוא רדיוס אי-הוודאות שהטלפון מדווח (לא שגיאה שנמדדה מול האמת).
    ok = עד --max-error מטר | high = מעל הסף | unknown = לא דווח.
    high_error_flag=True לכל מי שאינו ok. עם --drop-flagged תמונה כזאת לא נכנסת ל-gt.csv.

שימוש:
    python extract_gps_metadata.py <תיקיית תמונות גולמיות> --out dataset_root [--copy]
                                   [--max-error 10] [--drop-flagged] [--exclude Demo_Photos] [--gt]
    python extract_gps_metadata.py --out dataset_root --gt-only     # יצירת gt.csv להגשה

--exclude (אפשר כמה פעמים): שם תיקייה או תבנית נתיב שלא נסרקים (למשל תמונות ניסיון).

דרישות: pip install pillow   (ל-HEIC של אייפון: pip install pillow-heif)
"""
import argparse
import csv
import fnmatch
import hashlib
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

try:  # תמיכה אופציונלית ב-HEIC
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff", ".webp"}
GPS_IFD, EXIF_IFD = 0x8825, 0x8769
FIRST_COLS = ["image_name", "original_name", "file_hash", "source_path", "area", "status", "has_gps", "in_gt", "latitude", "longitude",
              "gps_h_error_m", "error_level", "high_error_flag"]


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def dms_to_deg(dms, ref):
    """(מעלות, דקות, שניות) + N/S/E/W -> מעלות עשרוניות. דרום ומערב שליליים."""
    d, m, s = (to_float(x) for x in dms)
    if None in (d, m, s):
        return None
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    if str(ref).strip().upper() in ("S", "W"):
        deg = -deg
    return deg


def read_gps(exif):
    gps = exif.get_ifd(GPS_IFD)
    # מפתחות GPS: 1=LatRef 2=Lat 3=LonRef 4=Lon 5=AltRef 6=Alt 31=HPositioningError
    if not gps or 2 not in gps or 4 not in gps:
        return None
    lat = dms_to_deg(gps[2], gps.get(1, "N"))
    lon = dms_to_deg(gps[4], gps.get(3, "E"))
    if lat is None or lon is None:
        return None
    alt = to_float(gps.get(6))
    if alt is not None and gps.get(5) in (1, b"\x01"):
        alt = -alt
    return {"lat": lat, "lon": lon, "alt": alt, "h_error_m": to_float(gps.get(31))}


def process(path):
    """מחזיר (record, reject_reason)."""
    rec = {"image_name": path.name}
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            ex = exif.get_ifd(EXIF_IFD)
            rec["raw_width"], rec["raw_height"] = img.size
            rec["orientation_tag"] = exif.get(0x0112)
            # מידות אחרי החלת כיוון EXIF = כפי שהמודל יראה אחרי טעינה נכונה
            w, h = ImageOps.exif_transpose(img).size
            rec["width"], rec["height"] = w, h
            rec["aspect"] = round(max(w, h) / min(w, h), 4)
            rec["is_portrait"] = h > w
            rec["make"] = str(exif.get(0x010F, "")).strip()
            rec["model"] = str(exif.get(0x0110, "")).strip()
            rec["datetime"] = str(ex.get(0x9003) or exif.get(0x0132) or "")
            rec["focal_35mm"] = to_float(ex.get(0xA405))
            rec["exposure_s"] = to_float(ex.get(0x829A))
            rec["iso"] = ex.get(0x8827)
            g = read_gps(exif)
    except Exception as e:
        return rec, f"unreadable: {type(e).__name__}"
    if g is None:
        return rec, "no GPS in EXIF"
    rec.update(latitude=g["lat"], longitude=g["lon"], altitude_m=g["alt"], gps_h_error_m=g["h_error_m"])
    if not (-90 <= g["lat"] <= 90 and -180 <= g["lon"] <= 180) or (g["lat"] == 0 and g["lon"] == 0):
        return rec, "invalid GPS values"
    return rec, None


def file_hash(path):
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_jpg(src, dst):
    """JPG זקוף, ברזולוציה מלאה ובאיכות גבוהה. JPG מקורי שכבר זקוף מועתק כמו שהוא (בלי איבוד איכות)."""
    if src.suffix.lower() in (".jpg", ".jpeg"):
        with Image.open(src) as im:
            if im.getexif().get(0x0112) in (None, 1):
                shutil.copy2(src, dst)
                return
    with Image.open(src) as im:
        ImageOps.exif_transpose(im).convert("RGB").save(dst, "JPEG", quality=95, subsampling=0)


def write_gt(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([r["image_name"], f"{float(r['latitude']):.8f}", f"{float(r['longitude']):.8f}"])


def excluded(rel, patterns):
    return any(fnmatch.fnmatch(rel.as_posix(), pat) or pat in rel.parts[:-1] for pat in patterns)


def load_existing(path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {r["source_path"]: r for r in csv.DictReader(f) if r.get("source_path")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?", help="תיקיית תמונות גולמיות מהטלפון (רקורסיבי)")
    ap.add_argument("--gt", action="store_true", help="לכתוב גם gt.csv (3 עמודות) בסוף ההרצה")
    ap.add_argument("--gt-only", action="store_true", help="רק לבנות gt.csv מתוך metadata_full.csv הקיים, בלי לסרוק")
    ap.add_argument("--out", type=Path, default=Path("dataset_root"))
    ap.add_argument("--copy", action="store_true", help="להעתיק את התמונות שנכנסו ל-gt אל out/images")
    ap.add_argument("--max-error", type=float, default=10.0,
                    help="סף שגיאת GPS מדווחת במטרים לדגל high_error_flag (ברירת מחדל 10)")
    ap.add_argument("--drop-flagged", action="store_true",
                    help="להוציא מ-gt.csv תמונות עם דגל. ברירת מחדל: הכול נכנס והדגל רק מסומן")
    ap.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                    help="שם תיקייה או תבנית נתיב שלא נסרקים (אפשר כמה פעמים)")
    ap.add_argument("--min-aspect", type=float, default=1.30)
    ap.add_argument("--max-aspect", type=float, default=1.36, help="4:3 = 1.333")
    a = ap.parse_args()

    if a.gt_only:
        existing = load_existing(a.out / "metadata_full.csv")
        if not existing:
            sys.exit(f"לא נמצא metadata_full.csv ב-{a.out}")
        write_gt(a.out / "gt.csv", [r for r in existing.values() if str(r.get("in_gt")) == "True"])
        print(f"נכתב gt.csv עם {sum(str(r.get('in_gt')) == 'True' for r in existing.values())} תמונות ב-{a.out.resolve()}")
        return
    if a.folder is None:
        ap.error("חובה לציין תיקיית תמונות (או --gt-only)")
    files = sorted(p for p in a.folder.rglob("*")
                   if p.suffix.lower() in EXTS and not excluded(p.relative_to(a.folder), a.exclude))
    if not files:
        sys.exit("לא נמצאו תמונות (אולי הכול הוחרג).")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.copy:
        (a.out / "images").mkdir(exist_ok=True)

    rows = load_existing(a.out / "metadata_full.csv")  # source_path -> row (הרצות קודמות)
    hashes = {p: file_hash(p) for p in files}
    # תמונה שהועברה לתיקייה אחרת: מסירים את השורה הישנה (אותו תוכן, הנתיב הישן כבר לא קיים)
    cur = {p.relative_to(a.folder).as_posix() for p in files}
    for k in [k for k, r in rows.items()
              if r.get("file_hash") in set(hashes.values()) and k not in cur and not (a.folder / k).exists()]:
        del rows[k]
    seen_hash = {}
    for p in files:
        rel = p.relative_to(a.folder)
        key = rel.as_posix()
        rec, why = process(p)
        h = hashes[p]
        rec["original_name"] = p.name
        rec["file_hash"] = h
        rec["image_name"] = f"{p.stem}_{h[:8]}.jpg"  # ההגשה דורשת png/jpg; HEIC מומר ל-JPG
        rec["source_path"] = key
        rec["area"] = rel.parent.as_posix() if rel.parts[:-1] else "root"
        if why is None and not (a.min_aspect <= rec["aspect"] <= a.max_aspect):
            why = f"aspect {rec['aspect']} is not 4:3"
        # אותה תמונה (אותו תוכן) כבר נספרה מנתיב אחר, בהרצה זו או קודמת
        if why is None:
            first = seen_hash.get(h) or next((k for k, r in rows.items() if k != key and r.get("file_hash") == h
                                              and r.get("status") == "ok"), None)
            if first:
                why = f"duplicate image (same content as {first})"
        rec["status"] = why or "ok"
        rec["has_gps"] = rec.get("latitude") is not None
        err = rec.get("gps_h_error_m")
        if why is None or why.startswith("aspect") or why.startswith("duplicate"):
            rec["error_level"] = "unknown" if err is None else ("ok" if err <= a.max_error else "high")
            rec["high_error_flag"] = rec["error_level"] != "ok"
        rec["in_gt"] = why is None and not (a.drop_flagged and rec.get("high_error_flag"))
        if a.copy and rec["in_gt"]:
            save_jpg(p, a.out / "images" / rec["image_name"])
        if why is None:
            seen_hash[h] = key
        rows[key] = rec

    allrows = list(rows.values())
    cols = list(FIRST_COLS)
    for r in allrows:
        cols += [k for k in r if k not in cols]

    def dump(path, selected):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            dw = csv.DictWriter(f, fieldnames=cols)
            dw.writeheader()
            dw.writerows(selected)

    dump(a.out / "metadata_full.csv", allrows)
    bad = [r for r in allrows if r.get("status") != "ok"]
    if bad:
        dump(a.out / "rejected.csv", bad)
    elif (a.out / "rejected.csv").exists():
        (a.out / "rejected.csv").unlink()
    used = [r for r in allrows if str(r.get("in_gt")) == "True"]
    if a.gt:
        write_gt(a.out / "gt.csv", used)

    # סיכום
    print(f"הרצה זו: נסרקו {len(files)} | סה\"כ ב-metadata_full.csv: {len(allrows)} | מתאימות ל-gt: {len(used)}")
    for st in sorted({r.get("status") for r in allrows if r.get("status") != "ok"}):
        print(f"   נפסלו ({sum(r.get('status') == st for r in allrows)}): {st}")
    good = [r for r in allrows if r.get("status") == "ok"]
    for lvl in ("ok", "high", "unknown"):
        print(f"   רמת שגיאה {lvl}: {sum(r.get('error_level') == lvl for r in good)}")
    for area in sorted({r.get("area") for r in allrows}):
        sub = [r for r in allrows if r.get("area") == area]
        print(f"   אזור {area}: {len(sub)} תמונות, {sum(str(r.get('in_gt')) == 'True' for r in sub)} ב-gt")
    print(f"נכתב ל: {a.out.resolve()}")


if __name__ == "__main__":
    main()
