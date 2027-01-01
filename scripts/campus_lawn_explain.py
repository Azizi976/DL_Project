"""One Hebrew HTML file that explains the suspect lawn day_1 sequence (read-only on the data).

    .venv/Scripts/python scripts/campus_lawn_explain.py
"""
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _path  # noqa: F401
from campus_audit_base import THUMBS, features, load
from utils import PROJECT_DIR

OUT = PROJECT_DIR / "outputs" / "review_2026-12-31" / "2_lawn_sequence" / "lawn_problem_explained.html"
RANGES = ((1853, 1856), (1866, 1896))
STRONG = 0.85


def b64(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def main():
    d = load()
    f = features(d)
    number = d.original_name.str.extract(r"IMG_(\d+)")[0].astype(float)
    lawn = (d.split == "train") & (d.area == "Lawn")
    in_range = np.logical_or.reduce([number.between(*r) for r in RANGES])
    group = d[lawn & (d["round"] == "day_1") & d.original_name.str.contains(r"\(1\)") & in_range].sort_values("time").index
    ref = d.index[lawn & (d["round"] == "day_2")]
    sim = f[group] @ f[ref].T
    best, score = ref[sim.argmax(1)], sim.max(1)
    dist = np.hypot(d.x_m[group].to_numpy() - d.x_m[best].to_numpy(), d.y_m[group].to_numpy() - d.y_m[best].to_numpy())
    strong = score >= STRONG

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(d.x_m[lawn], d.y_m[lawn], s=4, c="#dddddd", label="all lawn training photos")
    for a, b in zip(group[strong], best[strong]):
        ax.plot([d.x_m[a], d.x_m[b]], [d.y_m[a], d.y_m[b]], c="#999999", lw=0.6)
    ax.scatter(d.x_m[group], d.y_m[group], s=40, c="red", label="recorded GPS of the suspect photos")
    ax.scatter(d.x_m[best[strong]], d.y_m[best[strong]], s=40, c="green", label="GPS of the look-alike day_2 photo")
    ax.set(aspect="equal", xlabel="x east (m)", ylabel="y north (m)")
    ax.legend()
    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=130, bbox_inches="tight")
    plt.close(fig)

    def figure(i, caption):
        return (f'<figure><img src="{b64((THUMBS / f"{d.image_id[i]}.jpg").read_bytes())}">'
                f'<figcaption dir="ltr">{caption}</figcaption></figure>')

    pairs = []
    for a, b, s, m in zip(group, best, score, dist):
        weak = "" if s >= STRONG else ' <span class="weak">התאמה חלשה, לא להסתמך עליה</span>'
        pairs.append(
            f'<section><h3><bdi>{d.original_name[a]}</bdi> · {d.time[a]:%H:%M:%S} · '
            f'מרחק בין המיקומים הרשומים: {m:.0f} מ\'{weak}</h3><div class="pair">'
            + figure(a, f"SUSPECT  day_1  GPS accuracy {d.gps_h_error_m[a]:.0f} m")
            + figure(b, f"LOOK-ALIKE  day_2  {d.original_name[b]}  accuracy {d.gps_h_error_m[b]:.0f} m  sim {s:.2f}")
            + "</div></section>")

    html = f"""<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><title>רצף המדשאה הבעייתי</title>
<style>body{{font-family:Arial,sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6}}
img{{max-width:100%}} .pair{{display:flex;gap:12px;direction:ltr}} .pair figure{{flex:1;margin:0}}
figcaption{{font-size:13px}} section{{border-top:1px solid #ccc}} .weak{{color:#b00}}</style>
<h1>רצף המדשאה הבעייתי: מה לא בסדר</h1>
<p><b>הבעיה:</b> המיקום שרשום בתמונות האלה כנראה אינו המקום שבו צולמו.</p>
<p><b>אילו תמונות:</b> {len(group)} תמונות מהסבב הראשון, מהטלפון שקבציו מסומנים <bdi>(1)</bdi>, בין
{d.time[group].min():%H:%M:%S} ל־ {d.time[group].max():%H:%M:%S}: מספרים 1853–1856 ו־ 1866–1896.</p>
<p><b>איך רואים:</b> ל־ {int(strong.sum())} מהן יש תמונה דומה מהסבב השני (דמיון {STRONG} ומעלה), עם אותם בניינים,
עצים ואבנים. המרחק החציוני בין שני המיקומים הרשומים הוא {np.median(dist[strong]):.0f} מטרים. שתי תמונות של אותו
נוף לא אמורות להיות כל כך רחוקות.</p>
<p><b>למה זה חשוב:</b> המודל ילמד שהנוף הזה נמצא במקום הלא נכון.</p>
<p><b>מה לא בטוח:</b> ההשוואה היא לפי דמיון חזותי, ולא לפי מדידה בשטח. כנראה לא מדובר בנקודת עמידה אחת, כי יש
כמה סיבובי צילום עם כיוונים חופפים.</p>
<p><b>אפשרויות:</b> לתת מיקום ידני על מפה, להוציא את התמונות מהאימון, או להשאיר ולסמן. כרגע המיקום שלהן לא שונה.</p>
<h2>מפה</h2>
<p>אדום: המיקום שרשום בתמונות הבעייתיות. ירוק: המיקום של התמונות הדומות מהסבב השני. אפור: שאר תמונות האימון במדשאה.</p>
<img src="{b64(buf.getvalue())}">
<h2>התמונות, זוג אחר זוג</h2>
<p>משמאל התמונה הבעייתית, מימין התמונה הדומה מהסבב השני.</p>
{''.join(pairs)}
</html>"""
    OUT.write_text(html, encoding="utf-8")
    print(len(group), "photos,", int(strong.sum()), "strong matches, median distance", round(float(np.median(dist[strong]))))
    for lo, hi in RANGES:
        m = number[group].between(lo, hi).to_numpy() & strong
        print(lo, hi, int(m.sum()), "strong, median", round(float(np.median(dist[m]))) if m.any() else None)


if __name__ == "__main__":
    main()
