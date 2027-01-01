"""Experiments 5-7: merge finished runs (local and imported from Colab), check them, make tables and figures.

    .venv/Scripts/python experiments/exp5_report.py
    .venv/Scripts/python experiments/exp5_report.py --import-zip Downloads/campus_exp_colab_results.zip
"""
import argparse
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import _path  # noqa: F401
from campus_exp import VERSION, is_done, load_data, read_json, verify
from evaluation import md_table
from utils import PROJECT_DIR

ROOT = PROJECT_DIR / "outputs" / "campus_exp_5_7"
DATA, RUNS = ROOT / "package" / "data", ROOT / VERSION
IMPORT, REPORT = RUNS / "colab_import", RUNS / "report"


def import_zip(path):
    """Results from Colab go to their own folder and never overwrite an existing run."""
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            target = (IMPORT / name).resolve()
            assert target.is_relative_to(IMPORT.resolve()), f"unsafe path in zip: {name}"
            if target.exists():
                assert target.read_bytes() == z.read(name), f"{name} differs from an earlier import"
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))


def collect(val, signature):
    """One row per finished run; a run with other validation ids, labels or data is rejected."""
    rows, preds, rejected = [], {}, []
    truth = val.set_index("image_id")
    for d in sorted([*RUNS.glob("*_s42_*"), *IMPORT.glob("*_s42_*")]):
        if not is_done(d):
            continue
        c, p = read_json(d / "config.json"), pd.read_csv(d / "predictions_val.csv")
        ok = (c["data_signature"] == signature and p.image_id.is_unique and set(p.image_id) == set(truth.index)
              and np.allclose(p.set_index("image_id").loc[truth.index, ["true_lat", "true_lon"]],
                              truth[["latitude", "longitude"]], atol=1e-7))
        if not ok:
            rejected.append(d.name)
            continue
        err = p.error_m.to_numpy()
        night = p.error_m[p["round"] == "evening"]
        preds[d.name] = p
        rows.append({"run_id": d.name, "model": c["model"], "percent": c["percent"],
                     "train_photos": c.get("train_photos"), "k": c.get("k"), "weighting": c.get("weighting"),
                     "loss": c.get("loss"), "unfreeze": c.get("unfreeze"),
                     "environment": read_json(d / "status.json")["environment"],
                     "seconds": read_json(d / "status.json")["seconds"], "median_m": np.median(err),
                     "mean_m": err.mean(), "p90_m": np.percentile(err, 90),
                     **{f"pct_within_{t}m": 100 * (err <= t).mean() for t in (5, 10, 20)},
                     **{f"n_within_{t}m": int((err <= t).sum()) for t in (5, 10, 20)},
                     "n_over_30m": int((err > 30).sum()), "night_median_m": night.median(),
                     "night_p90_m": night.quantile(0.9)})
    return pd.DataFrame(rows), preds, rejected


def rank(table):
    """Pilot rule: best median; among runs within 1 m of it, the lower 90th percentile."""
    best = table.median_m.min()
    near = table.median_m <= best + 1
    return pd.concat([table[near].sort_values("p90_m"), table[~near].sort_values("median_m")])


def figures(base, table, preds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for model, g in base.groupby("model"):
        g = g.sort_values("percent")
        axes[0].plot(g.percent, g.median_m, "o-", label=model)
        axes[1].plot(g.percent, g.p90_m, "o-", label=model)
    for ax, title in zip(axes, ("Median error (m)", "90th percentile error (m)")):
        ax.set(title=title, xlabel="training data used (%)", xticks=[25, 50, 75, 100])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT / "error_vs_data.png", dpi=140)
    plt.close(fig)

    full = base[base.percent == 100]
    lim = None
    for r in full.itertuples():
        p = preds[r.run_id]
        lim = lim or [(p.true_x_m.min() - 10, p.true_x_m.max() + 10), (p.true_y_m.min() - 10, p.true_y_m.max() + 10)]
        fig, ax = plt.subplots(figsize=(13, 5.5))
        ax.plot([p.true_x_m, p.pred_x_m], [p.true_y_m, p.pred_y_m], c="#bbbbbb", lw=0.5)
        ax.scatter(p.true_x_m, p.true_y_m, s=8, c="green", label="true")
        ax.scatter(p.pred_x_m, p.pred_y_m, s=8, c="red", label="predicted")
        ax.set(xlim=lim[0], ylim=lim[1], aspect="equal", title=f"{r.model} 100%: median {r.median_m:.1f} m",
               xlabel="x east (m)", ylabel="y north (m)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT / f"map_{r.model}.png", dpi=130)
        plt.close(fig)

        worst = p.sort_values("error_m", ascending=False).head(12)
        fig, axes = plt.subplots(2, 6, figsize=(15, 8))
        for ax, q in zip(axes.flat, worst.itertuples()):
            ax.imshow(Image.open(DATA / "images" / f"{q.image_id}.jpg"))
            ax.set_title(f"{q.error_m:.0f} m\n{q.area}, {q.round}", fontsize=9)
            ax.axis("off")
        fig.suptitle(f"Largest validation errors: {r.model} 100%")
        fig.tight_layout()
        fig.savefig(REPORT / f"worst_{r.model}.png", dpi=110)
        plt.close(fig)

    for r in table[table.model == "convnext_tiny"].itertuples():
        folder = IMPORT / r.run_id if (IMPORT / r.run_id).exists() else RUNS / r.run_id
        h = pd.read_csv(folder / "history.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].plot(h.epoch, h.train_loss)
        axes[0].set(title="Training loss", xlabel="epoch")
        axes[1].plot(h.epoch, h.val_median_m, label="median")
        axes[1].plot(h.epoch, h.val_p90_m, label="p90")
        axes[1].set(title="Validation error (m)", xlabel="epoch")
        axes[1].legend()
        fig.suptitle(f"{r.percent}% {r.loss} {r.unfreeze}")
        fig.tight_layout()
        fig.savefig(REPORT / f"learning_{r.run_id}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-zip", type=Path)
    a = ap.parse_args()
    if a.import_zip:
        import_zip(a.import_zip)
    signature = verify(DATA, images=False)["data_signature"]
    _, val, _ = load_data(DATA)
    assert len(val) == 821
    table, preds, rejected = collect(val, signature)
    REPORT.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT / "all_runs.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    is_dino = table.model.str.startswith("dino")
    base = table[(is_dino & (table.k == 1)) | (~is_dino & (table.loss == "huber") & (table.unfreeze == "partial"))]
    sizes = base.sort_values(["model", "percent"])
    params = table[table.percent == 100]
    for name, t in (("baseline_100", base[base.percent == 100]), ("data_amounts", sizes), ("parameters", params)):
        t.to_csv(REPORT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    groups = []
    for run_id in base.run_id[base.percent == 100]:
        p = preds[run_id]
        for col in ("area", "round", "device"):
            for value, g in p.groupby(col):
                groups.append({"run_id": run_id, "group": col, "value": value, "n": len(g),
                               "median_m": g.error_m.median(), "p90_m": g.error_m.quantile(0.9),
                               "pct_within_10m": 100 * (g.error_m <= 10).mean(), "n_over_30m": int((g.error_m > 30).sum())})
    groups = pd.DataFrame(groups)
    groups.to_csv(REPORT / "groups_100.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    figures(base, table, preds)

    cols = ["model", "percent", "train_photos", "median_m", "p90_m", "pct_within_10m", "n_over_30m", "night_median_m",
            "environment"]
    pcols = ["model", "k", "weighting", "loss", "unfreeze", "median_m", "p90_m", "pct_within_10m", "n_over_30m",
             "night_median_m"]
    waiting = []
    for percent, loss, unfreeze in [(100, "huber", "partial"), (50, "huber", "partial"), (25, "huber", "partial"),
                                    (75, "huber", "partial"), (100, "mse", "partial"), (100, "mae", "partial"),
                                    (100, "huber", "full")]:
        if not ((table.model == "convnext_tiny") & (table.percent == percent) & (table.loss == loss)
                & (table.unfreeze == unfreeze)).any():
            waiting.append(f"ConvNeXt {percent}% {loss} {unfreeze}")
    if not (table.model == "dinov3_vits16").any():
        waiting.append("DINOv3 (ממתין לאישור גישה למשקולות)")
    lines = ["# ניסויים 5–7: מצב ותוצאות", "",
             "נוצר על ידי `experiments/exp5_report.py`. כל המספרים על 821 תמונות הוולידציה, לפיתוח בלבד.", "",
             "## בסיס, 100% מהאימון", "", md_table(rank(base[base.percent == 100])[cols].fillna("")), "",
             "## כמויות דאטה", "", md_table(sizes[cols].fillna("")), "",
             "## שינויי פרמטרים, 100%", "", md_table(rank(params)[pcols].fillna("")), "",
             "## לפי אזור, סבב ומכשיר (בסיס 100%)", "",
             md_table(groups.assign(run_id=groups.run_id.str.split("_s42").str[0]).fillna("")) if len(groups) else "",
             "", "## ממתין להרצה", "", *[f"- {w}" for w in waiting], ""]
    if rejected:
        lines += ["## ריצות שנדחו (אי־התאמה לדאטה או לוולידציה)", "", *[f"- `{r}`" for r in rejected], ""]
    (REPORT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(table[cols + ["k", "weighting"]].round(2).to_string(index=False))
    print(groups.round(2).to_string(index=False))
    print("waiting:", waiting, "| rejected:", rejected)


if __name__ == "__main__":
    main()
