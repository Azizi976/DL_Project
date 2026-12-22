"""
extract_gps_metadata.py - מוציא קואורדינטות GPS (EXIF) מתמונות טלפון ובונה dataset בפורמט הנדרש בפרויקט.

פלט (בתיקיית --out):
    images/            עותק של התמונות התקינות (רק עם --copy)
    gt.csv             3 עמודות בלי כותרת: image_name, latitude, longitude  (הפורמט הנדרש)
    metadata_full.csv  נתונים לבקרת איכות: זמן צילום, מכשיר, גודל, יחס מידות, כיוון,
                       גובה, דיוק GPS אם קיים
    rejected.csv       תמונות שנפסלו וסיבת הפסילה (בלי GPS, יחס מידות לא 4:3 וכו')

שימוש:
    python extract_gps_metadata.py <תיקיית תמונות גולמיות> --out dataset_root [--copy]

דרישות: pip install pillow   (ל-HEIC של אייפון: pip install pillow-heif)
"""
import argparse
import csv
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="תיקיית תמונות גולמיות מהטלפון (רקורסיבי)")
    ap.add_argument("--out", type=Path, default=Path("dataset_root"))
    ap.add_argument("--copy", action="store_true", help="להעתיק את התמונות התקינות ל-out/images")
    ap.add_argument("--min-aspect", type=float, default=1.30)
    ap.add_argument("--max-aspect", type=float, default=1.36, help="4:3 = 1.333")
    a = ap.parse_args()

    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit("לא נמצאו תמונות.")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.copy:
        (a.out / "images").mkdir(exist_ok=True)

    ok, bad, seen = [], [], set()
    for p in files:
        rec, why = process(p)
        if why is None and not (a.min_aspect <= rec["aspect"] <= a.max_aspect):
            why = f"aspect {rec['aspect']} is not 4:3"
        if why is None and p.name in seen:
            why = "duplicate file name"
        if why:
            rec["reason"] = why
            bad.append(rec)
            continue
        seen.add(p.name)
        if a.copy:
            shutil.copy2(p, a.out / "images" / p.name)
        ok.append(rec)

    # gt.csv - בדיוק 3 עמודות, שורה לכל תמונה
    with (a.out / "gt.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in ok:
            w.writerow([r["image_name"], f"{r['latitude']:.8f}", f"{r['longitude']:.8f}"])

    def dump(path, rows):
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            dw = csv.DictWriter(f, fieldnames=cols)
            dw.writeheader()
            dw.writerows(rows)

    if ok:
        dump(a.out / "metadata_full.csv", ok)
    if bad:
        dump(a.out / "rejected.csv", bad)

    print(f"נסרקו {len(files)} | תקינות {len(ok)} | נפסלו {len(bad)}")
    for reason in sorted({b["reason"] for b in bad}):
        print(f"   נפסלו ({sum(b['reason'] == reason for b in bad)}): {reason}")
    if ok:
        lats, lons = [r["latitude"] for r in ok], [r["longitude"] for r in ok]
        print(f"טווח lat: {min(lats):.6f}..{max(lats):.6f} | lon: {min(lons):.6f}..{max(lons):.6f}")
        print("מכשירים:", sorted({(r["make"] + " " + r["model"]).strip() for r in ok}))
        errs = [r["gps_h_error_m"] for r in ok if r.get("gps_h_error_m") is not None]
        if errs:
            print(f"שגיאת GPS מדווחת: ממוצע {sum(errs)/len(errs):.1f} מ', מקס' {max(errs):.1f} מ'")
    print(f"נכתב ל: {a.out.resolve()}")


if __name__ == "__main__":
    main()
