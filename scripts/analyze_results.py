"""Read-only analysis of the finished experiments 5-8 (nothing is trained, no experiment file is changed).

    .venv/Scripts/python scripts/analyze_results.py                       # DINO, SALAD and MTL runs
    .venv/Scripts/python scripts/analyze_results.py --include-convnext    # also imported/local finished ConvNeXt runs
    .venv/Scripts/python scripts/analyze_results.py --convnext-zip <campus_exp_colab_results.zip>
    .venv/Scripts/python scripts/analyze_results.py --zip-only <folder>   # rebuild the ZIP of an existing analysis

Every call writes a new folder outputs/analysis_<date>[_vN] (or --out, which must not exist).
The pilot experiments 1-4 (lawn only) are not read.
"""
import argparse
import shutil
import zipfile
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import _path  # noqa: F401
from campus_audit_base import load as load_audit
from campus_exp import PERCENTS, is_done, load_data, read_json, verify
from evaluation import md_table
from utils import PROJECT_DIR, haversine

ROOT = PROJECT_DIR / "outputs" / "campus_exp_5_7"
DATA, RUNS = ROOT / "package" / "data", ROOT / "campus_clean_v1"
MTL = PROJECT_DIR / "outputs" / "exp8_mtl"
FAMILIES = {"DINOv2 + KNN": "#1f77b4", "DINOv3 + KNN": "#ff7f0e", "DINOv2-SALAD + KNN": "#2ca02c",
            "DINOv3 regression head": "#9467bd", "DINOv3 MTL": "#8c564b", "ConvNeXt-Tiny": "#d62728"}
AREAS = ["Area 26", "Area 32-34", "Mexican", "Lawn"]
ROUNDS = ["day_1", "day_2", "evening"]
N_BOOT, BOOT_SEED = 5000, 42
NOTE = "Preliminary validation results (ConvNeXt pending; settings were compared on the validation set itself)."


# ---------------------------------------------------------------- loading
def describe(c):
    """Family, short label and configuration id (seeds share an id) of one run."""
    model = c["model"]
    if model.endswith("_knn") or c.get("method") == "knn":
        fam = {"dinov2_vits14": "DINOv2 + KNN", "dinov3_vits16": "DINOv3 + KNN",
               "dinov2_salad": "DINOv2-SALAD + KNN"}[model]
        w = "weighted" if c["weighting"] != "mean" else "mean"
        return fam, f"K={c['k']} {w}, {c['percent']}%", f"{model}|k{c['k']}|{w}|p{c['percent']}"
    if model == "dinov3_vits16_mtl":
        fam = "DINOv3 regression head" if c["lambda"] == 0 else "DINOv3 MTL"
        label = f"lambda={c['lambda']}, delta={c['huber_delta']}, 100%"
        return fam, label, f"{model}|l{c['lambda']}|d{c['huber_delta']}|p100"
    label = f"{c.get('loss')} {c.get('unfreeze')}, {c['percent']}%"
    return "ConvNeXt-Tiny", label, f"{model}|{c.get('loss')}|{c.get('unfreeze')}|p{c['percent']}"


def collect(folders, val, signature):
    """Finished runs whose validation ids, labels and data signature match; the rest are listed as rejected."""
    runs, rejected, truth = [], [], val.set_index("image_id")
    for d in folders:
        if not (d.is_dir() and is_done(d) and (d / "predictions_val.csv").exists()):
            continue
        c = read_json(d / "config.json")
        p = pd.read_csv(d / "predictions_val.csv")
        ok = (c.get("data_signature") == signature and p.image_id.is_unique and len(p) == len(truth)
              and set(p.image_id) == set(truth.index))
        if ok:
            p = p.set_index("image_id").loc[truth.index].reset_index()
            ok = np.allclose(p[["true_lat", "true_lon"]], truth[["latitude", "longitude"]], atol=1e-7)
        if not ok:
            rejected.append(d.name)
            continue
        fam, label, cid = describe(c)
        runs.append({"dir": d, "run_id": d.name, "config": c, "pred": p, "family": fam, "label": label,
                     "cid": cid, "percent": c.get("percent", 100), "err": p.error_m.to_numpy()})
    return runs, rejected


def metrics(e):
    e = np.asarray(e, float)
    out = {"n": len(e), "mean_m": e.mean(), "median_m": np.median(e), "std_m": e.std(ddof=1),
           "p75_m": np.percentile(e, 75), "p90_m": np.percentile(e, 90), "p95_m": np.percentile(e, 95),
           "max_m": e.max()}
    for t in (5, 10, 20):
        out[f"pct_within_{t}m"] = 100 * (e <= t).mean()
    out["n_over_30m"] = int((e > 30).sum())
    out["pct_over_30m"] = 100 * (e > 30).mean()
    return out


def by_config(runs):
    out = {}
    for r in runs:
        out.setdefault(r["cid"], []).append(r)
    return out


def config_table(configs):
    """One row per configuration; with several seeds every metric is the mean over seeds."""
    rows = []
    for cid, rs in configs.items():
        m = pd.DataFrame([metrics(r["err"]) for r in rs]).mean().to_dict()
        night = [metrics(r["err"][r["pred"]["round"] == "evening"]) for r in rs]
        m.update({f"night_{k}": np.mean([x[k] for x in night]) for k in ("mean_m", "median_m", "p90_m", "pct_within_10m")})
        c = rs[0]["config"]
        rows.append({"config_id": cid, "family": rs[0]["family"], "setting": rs[0]["label"],
                     "percent": rs[0]["percent"], "seeds": len(rs), "k": c.get("k"), "weighting": c.get("weighting"),
                     "lambda": c.get("lambda"), "huber_delta": c.get("huber_delta"), **m})
    return pd.DataFrame(rows)


def select(t):
    """Project rule: among configurations within 1 m of the lowest median, the lowest P90."""
    near = t[t.median_m <= t.median_m.min() + 1]
    return near.sort_values(["p90_m", "median_m"]).iloc[0]


# ---------------------------------------------------------------- output helpers
class Out:
    def __init__(self, root):
        self.root = Path(root)
        self.fig = self.root / "figures"
        self.data = self.fig / "data"
        self.data.mkdir(parents=True)

    def csv(self, name, frame, where=None):
        frame.to_csv((where or self.root) / name, index=False, encoding="utf-8-sig", float_format="%.4f")

    def save(self, fig, name, data):
        fig.tight_layout()
        fig.savefig(self.fig / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(self.fig / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        self.csv(f"{name}.csv", data, self.data)

    def text(self, name, lines):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def md(frame):
    return md_table(frame.round(2).fillna(""))


# ---------------------------------------------------------------- verification
def verification(out, runs, rejected, train, val, audit):
    subsets, split = read_json(DATA / "subsets.json"), read_json(DATA / "split.json")
    lines = ["# Experiment verification", "", NOTE, ""]
    issues = []

    def check(text, ok, detail=""):
        lines.append(f"- [{'PASS' if ok else 'FAIL'}] {text}{': ' + detail if detail else ''}")
        if not ok:
            issues.append(text)

    lines += ["## Validation set and runs", ""]
    check("package files and images match the SHA-256 manifest", True, "verified at start")
    check("every included run predicts the same 821 validation ids with identical true coordinates",
          all(len(r["pred"]) == 821 for r in runs), f"{len(runs)} runs included, {len(rejected)} rejected")

    levels = {p: set(subsets["levels"][str(p)]) for p in PERCENTS}
    check("25 < 50 < 75 < 100 % training subsets are strictly nested",
          all(levels[a] < levels[b] for a, b in zip(PERCENTS, PERCENTS[1:])),
          ", ".join(f"{p}%: {len(levels[p])}" for p in PERCENTS))
    bad = []
    for r in runs:
        f = r["dir"] / "neighbours.csv"
        if f.exists() and not set(pd.read_csv(f).neighbour_id) <= levels[r["percent"]]:
            bad.append(r["run_id"])
    check("every retrieval run used only neighbours from its own training subset", not bad, ", ".join(bad))
    seeds = sorted({r["config"]["seed"] for r in runs})
    lines += ["", f"Seeds in the included runs: {seeds}. Subset seed: {subsets['seed']} (one draw only).",
              f"Sampling: {subsets['method']}.", ""]

    lines += ["## Leakage checks (training vs validation)", ""]
    check("no shared image id", not set(train.image_id) & set(val.image_id))
    check("no identical file (SHA)", not set(train.file_hash) & set(val.file_hash))
    ph = audit.set_index("image_id").pixel_hash
    check("no identical decoded pixels", not set(ph.loc[train.image_id].dropna()) & set(ph.loc[val.image_id].dropna()))
    xy, rows = train[["x_m", "y_m"]].to_numpy(), []
    t_time = audit.set_index("image_id").time.loc[train.image_id]
    v_time = audit.set_index("image_id").time.loc[val.image_id]
    for i, q in enumerate(val.itertuples()):
        dist = np.hypot(*(xy - [q.x_m, q.y_m]).T)
        dh = np.abs((train.heading_deg.to_numpy() - q.heading_deg + 180) % 360 - 180)
        same = (train.model == q.model).to_numpy()
        gap = np.abs((t_time[same] - v_time.iloc[i]).dt.total_seconds()).min() if same.any() else np.nan
        rows.append({"image_id": q.image_id, "nearest_train_m": dist.min(),
                     "near_same_view": bool(((dist <= 2) & (dh <= 15)).any()), "min_seconds_same_phone_model": gap})
    cover = pd.DataFrame(rows)
    out.csv("validation_vs_training.csv", cover)
    lines += [f"- Nearest training position: median {cover.nearest_train_m.median():.2f} m, "
              f"P90 {cover.nearest_train_m.quantile(0.9):.2f} m.",
              f"- Validation photos with a training photo within 2 m and 15 deg heading: {int(cover.near_same_view.sum())} of 821.",
              f"- Validation photos with a same-phone-model training photo taken within 60 s: "
              f"{int((cover.min_seconds_same_phone_model <= 60).sum())} of 821.",
              "- Interpretation: no exact duplicate, but validation was shot in the same areas and period as training. "
              "It is not an independent test.", ""]

    lines += ["## Coordinates and error in metres", ""]
    worst = max(np.abs(haversine(r["pred"].true_lat, r["pred"].true_lon, r["pred"].pred_lat, r["pred"].pred_lon)
                       - r["err"]).max() for r in runs)
    check("stored error equals haversine(true, predicted) recomputed from GPS", worst < 0.01, f"max difference {worst:.2e} m")
    planar = max(np.abs(np.hypot(r["pred"].true_x_m - r["pred"].pred_x_m, r["pred"].true_y_m - r["pred"].pred_y_m)
                        - r["err"]).max() for r in runs)
    check("planar (x, y) distance agrees with haversine", planar < 0.1, f"max difference {planar:.4f} m")
    check("x, y centre is the mean of the training labels",
          np.allclose([split["centre"]["lat0"], split["centre"]["lon0"]],
                      [train.latitude.mean(), train.longitude.mean()], atol=1e-7))

    lines += ["", "## Known inconsistencies and differences (reported, not changed)", "",
              "- Input size differs: DINOv2 and SALAD 294x224, DINOv3 304x224 (patch 14 vs 16).",
              "- SALAD uses a ViT-B/14 backbone; the plain DINOv2 and DINOv3 runs use ViT-S.",
              "- MTL was run at 100% only; its epoch count was chosen on 15% of the training standing points.",
              "- MTL has 3 seeds; KNN is deterministic; the subset draw has one seed.",
              "- Standing points are estimated from time, position and heading (not recorded in the field).", ""]

    lines += ["## Distribution (photos / estimated standing points / standing point x 45 deg directions)", ""]
    info = audit.set_index("image_id")
    dist_rows = []
    for name, ids in [(f"train {p}%", subsets["levels"][str(p)]) for p in PERCENTS] + [("validation", list(val.image_id))]:
        g = info.loc[ids]
        for (a, r), s in [(("all", "all"), g), *g.groupby(["area", "round"])]:
            dist_rows.append({"set": name, "area": a, "round": r, "photos": len(s), "standing_points": s.stop_id.nunique(),
                              "directions": len(s[["stop_id", "sector"]].drop_duplicates())})
    dist = pd.DataFrame(dist_rows)
    out.csv("distribution.csv", dist)
    lines += [md(dist), "", "## Result", "",
              "All checks passed." if not issues else "FAILED checks: " + "; ".join(issues), ""]
    if rejected:
        lines += ["Rejected runs: " + ", ".join(rejected)]
    out.text("EXPERIMENT_VERIFICATION.md", lines)
    return dist, cover, issues


# ---------------------------------------------------------------- statistics
def bootstrap(a, b, groups):
    """Paired difference a - b (seeds x photos), resampling whole estimated standing points."""
    rng = np.random.default_rng(BOOT_SEED)
    idx_of = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = {"median": lambda e: np.median(e, axis=1).mean(), "mean": lambda e: e.mean(),
             "p90": lambda e: np.percentile(e, 90, axis=1).mean()}
    draws = {k: np.empty(N_BOOT) for k in stats}
    for i in range(N_BOOT):
        idx = np.concatenate([idx_of[j] for j in rng.integers(len(idx_of), size=len(idx_of))])
        for k, f in stats.items():
            draws[k][i] = f(a[:, idx]) - f(b[:, idx])
    out = {}
    for k, f in stats.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out.update({f"d_{k}_m": f(a) - f(b), f"d_{k}_lo": lo, f"d_{k}_hi": hi,
                    f"d_{k}_supported": bool(lo > 0 or hi < 0)})
    return out


# ---------------------------------------------------------------- figures
def bars(out, name, sel, cols, labels, title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4))
    x, w = np.arange(len(sel)), 0.8 / len(cols)
    for i, (c, lab) in enumerate(zip(cols, labels)):
        b = ax.bar(x + (i - (len(cols) - 1) / 2) * w, sel[c], w, label=lab, color=[FAMILIES[f] for f in sel.family],
                   alpha=1 - 0.3 * i, edgecolor="black", linewidth=0.5)
        ax.bar_label(b, fmt="%.1f", fontsize=7)
    ax.set_xticks(x, [f.replace(" + ", "\n+ ").replace(" regression", "\nregression") for f in sel.family], fontsize=8)
    ax.set(ylabel=ylabel, title=title)
    leg = ax.legend(fontsize=8)
    for i, h in enumerate(leg.legend_handles):
        h.set_facecolor("grey")
        h.set_alpha(1 - 0.3 * i)
    out.save(fig, name, sel[["family", "setting", *cols]])


def heatmap(out, name, table, title):
    fig, ax = plt.subplots(figsize=(1.3 * table.shape[1] + 3, 0.55 * table.shape[0] + 1.8))
    im = ax.imshow(table.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > table.values.max() * 0.65 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="m")
    out.save(fig, name, table.reset_index())


def gallery(out, name, rows, title):
    """Validation photo next to the retrieved training photo."""
    fig, axes = plt.subplots(5, 4, figsize=(11, 20))
    for i, r in enumerate(rows.itertuples()):
        q, n = axes[i // 2, (i % 2) * 2], axes[i // 2, (i % 2) * 2 + 1]
        q.imshow(Image.open(DATA / "images" / f"{r.image_id}.jpg"))
        n.imshow(Image.open(DATA / "images" / f"{r.neighbour_id}.jpg"))
        q.set_title(f"query {r.image_id.rsplit('_', 1)[0]} | {r.area}, {r.round}\nGT {r.true_lat:.6f}, {r.true_lon:.6f}\n"
                    f"pred {r.pred_lat:.6f}, {r.pred_lon:.6f}\nerror {r.error_m:.1f} m | GPS acc. {r.gps_h_error_m:.1f} m",
                    fontsize=7)
        n.set_title(f"top-1 retrieved (training)\n{r.neighbour_id.rsplit('_', 1)[0]}\ncosine {r.cosine:.3f}\n"
                    f"distance to GT {r.neighbour_m:.1f} m", fontsize=7)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title, y=1.0)
    out.save(fig, name, rows)


def make_figures(out, table, configs, sel, val):
    fams = list(sel.family)
    reps = {r.family: configs[r.config_id][0] for r in sel.itertuples()}      # first seed for per-photo plots
    bars(out, "fig01_mean_median", sel, ["median_m", "mean_m"], ["median", "mean"], "Selected configuration per family", "error (m)")
    bars(out, "fig02_p90_p95", sel, ["p90_m", "p95_m"], ["P90", "P95"], "Tail errors", "error (m)")
    bars(out, "fig06_within", sel, ["pct_within_5m", "pct_within_10m", "pct_within_20m"], ["<=5 m", "<=10 m", "<=20 m"],
         "Accuracy within distance thresholds", "% of validation photos")

    size = table[(table.k == 1) | ((table.family == "ConvNeXt-Tiny") & table.setting.str.contains("huber partial"))]
    size = size.sort_values(["family", "percent"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, title in zip(axes, ("median_m", "mean_m", "p90_m"), ("Median error (m)", "Mean error (m)", "P90 error (m)")):
        for fam, g in size.groupby("family"):
            ax.plot(g.percent, g[col], "o-", color=FAMILIES[fam], label=fam)
        ax.set(title=title, xlabel="training data used (%)", xticks=PERCENTS)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    out.save(fig, "fig03_dataset_size", size[["family", "percent", "median_m", "mean_m", "p90_m"]])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cdf = {}
    for fam in fams:
        e = np.sort(reps[fam]["err"])
        ax.plot(e, 100 * np.arange(1, len(e) + 1) / len(e), color=FAMILIES[fam], label=fam)
        cdf[fam] = e
    ax.set(xlim=(0, 60), ylim=(0, 100), xlabel="localization error (m)", ylabel="cumulative % of validation photos",
           title="CDF of errors (axis cut at 60 m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out.save(fig, "fig04_cdf", pd.DataFrame(cdf))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    boxes = ax.boxplot([reps[f]["err"] for f in fams], patch_artist=True, flierprops={"markersize": 2})
    for patch, fam in zip(boxes["boxes"], fams):
        patch.set_facecolor(FAMILIES[fam])
    ax.set_xticks(range(1, len(fams) + 1), [f.replace(" + ", "\n+ ").replace(" regression", "\nregression") for f in fams], fontsize=8)
    ax.set(yscale="log", ylabel="error (m, log scale)", title="Error distribution (all outliers shown)")
    out.save(fig, "fig05_boxplots", pd.DataFrame(cdf))

    for col, values, name, title in (("area", AREAS, "fig07_heatmap_area", "Median error by area (m)"),
                                     ("round", ROUNDS, "fig08_heatmap_round", "Median error by shooting round (m)")):
        t = pd.DataFrame({v: [np.median(reps[f]["err"][reps[f]["pred"][col] == v]) for f in fams] for v in values},
                         index=pd.Index(fams, name="model"))
        heatmap(out, name, t, title)
        t90 = pd.DataFrame({v: [np.percentile(reps[f]["err"][reps[f]["pred"][col] == v], 90) for f in fams] for v in values},
                           index=pd.Index(fams, name="model"))
        heatmap(out, name + "_p90", t90, title.replace("Median", "P90"))

    knn = table[(table.percent == 100) & table.k.notna()].sort_values(["family", "k"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in zip(axes, ("median_m", "p90_m"), ("Median error (m)", "P90 error (m)")):
        for (fam, w), g in knn.groupby(["family", "weighting"]):
            ax.plot(g.k, g[col], "o-" if w != "mean" else "o--", color=FAMILIES[fam],
                    label=f"{fam}, {'weighted' if w != 'mean' else 'mean'}")
        ax.set(title=title, xlabel="K", xticks=[1, 3, 5, 10])
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    out.save(fig, "fig09_knn_parameters", knn[["family", "k", "weighting", "median_m", "mean_m", "p90_m"]])

    mtl = table[table["lambda"].notna()].sort_values(["huber_delta", "lambda"])
    if len(mtl):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, col, title in zip(axes, ("median_m", "mean_m", "p90_m"), ("Median (m)", "Mean (m)", "P90 (m)")):
            for d, g in mtl.groupby("huber_delta"):
                ax.plot(g["lambda"], g[col], "o-" if d == "1.0" else "o--", color=FAMILIES["DINOv3 MTL"], label=f"Huber delta={d}")
            ax.set(title=title, xlabel="lambda (area classification weight)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        out.save(fig, "fig10_mtl_lambda", mtl[["huber_delta", "lambda", "median_m", "mean_m", "p90_m"]])

    curves = []
    for rs in configs.values():
        r = rs[0]
        f = r["dir"] / ("history_holdout.csv" if (r["dir"] / "history_holdout.csv").exists() else "history.csv")
        if f.exists() and (r["family"] == "ConvNeXt-Tiny" or r["config"].get("huber_delta") == "1.0"):
            curves.append(pd.read_csv(f).assign(run=r["label"], family=r["family"]))
    if curves:
        curves = pd.concat(curves)
        cols = [c for c in ("huber", "cross_entropy", "holdout_median_m", "train_loss", "val_median_m") if c in curves]
        fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.5))
        for ax, col in zip(np.atleast_1d(axes), cols):
            for run, g in curves.dropna(subset=[col]).groupby("run"):
                ax.plot(g.epoch, g[col], label=run.replace(", 100%", ""))
            ax.set(title=col, xlabel="epoch", yscale="log")
        np.atleast_1d(axes)[0].legend(fontsize=6)
        out.save(fig, "fig11_training_curves", curves)

    pos = []
    n = len(fams)
    for kind, name in (("map", "fig12_spatial_error"), ("pred", "fig13_true_vs_predicted")):
        fig, axes = plt.subplots(n, 1, figsize=(11, 3.3 * n))
        for ax, fam in zip(np.atleast_1d(axes), fams):
            p = reps[fam]["pred"]
            if kind == "map":
                s = ax.scatter(p.true_x_m, p.true_y_m, c=np.clip(p.error_m, 0, 30), s=10, cmap="turbo", vmin=0, vmax=30)
                fig.colorbar(s, ax=ax, label="error (m), clipped at 30")
                pos.append(p[["image_id", "true_x_m", "true_y_m", "pred_x_m", "pred_y_m", "error_m"]].assign(family=fam))
            else:
                ax.plot([p.true_x_m, p.pred_x_m], [p.true_y_m, p.pred_y_m], c="#999999", lw=0.4, alpha=0.6)
                ax.scatter(p.true_x_m, p.true_y_m, s=5, c="black", label="ground truth")
                ax.scatter(p.pred_x_m, p.pred_y_m, s=5, c=FAMILIES[fam], label="predicted")
                ax.legend(fontsize=7)
            ax.set(aspect="equal", title=fam, xlabel="x east (m)", ylabel="y north (m)")
        out.save(fig, name, pd.concat(pos))


# ---------------------------------------------------------------- analyses
def error_analysis(out, configs, sel, val, train, audit, cover):
    base = val[["image_id", "area", "round", "latitude", "longitude", "gps_h_error_m"]].copy()
    base["stop_id"] = audit.set_index("image_id").stop_id.loc[val.image_id].to_numpy()
    base["nearest_train_m"] = cover.nearest_train_m.to_numpy()
    info = train.set_index("image_id")
    retrieval, long = {}, []
    for r in sel.itertuples():
        run = configs[r.config_id][0]
        t = base.copy()
        p = run["pred"]
        t["family"], t["setting"], t["error_m"] = r.family, r.setting, p.error_m
        for c in ("true_lat", "true_lon", "pred_lat", "pred_lon"):
            t[c] = p[c]
        f = run["dir"] / "neighbours.csv"
        if f.exists():
            top = pd.read_csv(f).query("rank == 1").set_index("image_id").loc[val.image_id]
            t["neighbour_id"], t["cosine"] = top.neighbour_id.to_numpy(), top.cosine.to_numpy()
            n = info.loc[t.neighbour_id]
            t["neighbour_m"] = haversine(val.latitude.to_numpy(), val.longitude.to_numpy(),
                                         n.latitude.to_numpy(), n.longitude.to_numpy())
            t["neighbour_gps_h_error_m"] = n.gps_h_error_m.to_numpy()
            retrieval[r.family] = t
        long.append(t)
    long = pd.concat(long, ignore_index=True)
    fail = (long.assign(f=long.error_m > 30).groupby("image_id").f.sum())
    long["n_families_over_30m"] = long.image_id.map(fail)
    out.csv("ERROR_ANALYSIS.csv", long)

    bins = []
    for col, edges in (("nearest_train_m", [0, 1, 2, 4, 1e9]), ("gps_h_error_m", [0, 4, 6, 10, 20, 1e9]),
                       ("cosine", None)):
        for fam, g in long.groupby("family"):
            v = g[col] if col in g else pd.Series(dtype=float)
            if v.notna().sum() == 0:
                continue
            cut = pd.qcut(v, 4, duplicates="drop") if edges is None else pd.cut(v, edges, include_lowest=True)
            rho = v.rank().corr(g.error_m.rank())
            for b, s in g.groupby(cut, observed=True):
                bins.append({"variable": col, "family": fam, "bin": str(b).replace("1000000000.0", "inf"), "n": len(s),
                             "median_error_m": s.error_m.median(), "p90_error_m": s.error_m.quantile(0.9),
                             "spearman_rho": rho})
    bins = pd.DataFrame(bins)
    out.csv("error_vs_factors.csv", bins)

    failures = (long[long.n_families_over_30m >= 3].groupby(["image_id", "area", "round", "gps_h_error_m", "n_families_over_30m"])
                .error_m.median().reset_index().sort_values(["n_families_over_30m", "error_m"], ascending=False))
    out.csv("repeated_failures.csv", failures)

    for fam, t in retrieval.items():
        slug = fam.split(" +")[0].replace("-", "_").replace(" ", "_")
        order = t.sort_values("error_m")
        gallery(out, f"fig14_best_{slug}", order.head(10), f"10 smallest errors, {fam}")
        gallery(out, f"fig14_worst_{slug}", order.tail(10).iloc[::-1], f"10 largest errors, {fam}")
    return long, bins, failures, retrieval


def mtl_analysis(out, configs, val):
    rows, conf = [], []
    for cid, rs in configs.items():
        c = rs[0]["config"]
        if c["model"] != "dinov3_vits16_mtl":
            continue
        for r in rs:
            p = r["pred"]
            h = pd.read_csv(r["dir"] / "history_holdout.csv")
            train_median = pd.read_csv(MTL / "all_runs.csv").set_index("run").train_median_m[r["run_id"]]
            ok = p.area_correct.astype(bool).to_numpy()
            rows.append({"run_id": r["run_id"], "lambda": c["lambda"], "huber_delta": c["huber_delta"], "seed": c["seed"],
                         "best_epoch": c["epochs"], "epochs_run": len(h), "hit_50_epoch_cap": c["epochs"] >= 48,
                         "train_median_m": train_median, "holdout_median_m": h.holdout_median_m.min(),
                         "val_median_m": np.median(r["err"]), "area_accuracy_pct": 100 * ok.mean() if c["lambda"] else np.nan,
                         "median_m_area_correct": np.median(r["err"][ok]) if c["lambda"] else np.nan,
                         "median_m_area_wrong": np.median(r["err"][~ok]) if c["lambda"] and (~ok).any() else np.nan,
                         "n_area_wrong": int((~ok).sum()) if c["lambda"] else np.nan})
            if c["lambda"] and c["seed"] == 42 and c["huber_delta"] == "1.0":
                m = pd.crosstab(p.area, p.pred_area).reindex(index=AREAS, columns=AREAS, fill_value=0)
                conf.append(m.reset_index().assign(**{"lambda": c["lambda"]}))
    runs = pd.DataFrame(rows)
    if len(runs):
        out.csv("mtl_training_summary.csv", runs)
    if conf:
        out.csv("mtl_confusion_matrices.csv", pd.concat(conf))
        fig, axes = plt.subplots(1, len(conf), figsize=(3.6 * len(conf), 3.3))
        for ax, m in zip(np.atleast_1d(axes), conf):
            v = m[AREAS].to_numpy()
            ax.imshow(v, cmap="Blues")
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, v[i, j], ha="center", va="center", fontsize=8,
                            color="white" if v[i, j] > v.max() / 2 else "black")
            ax.set_xticks(range(4), AREAS, rotation=45, fontsize=7)
            ax.set_yticks(range(4), AREAS, fontsize=7)
            ax.set(title=f"lambda={m['lambda'].iloc[0]}", xlabel="predicted area")
        out.save(fig, "fig10b_mtl_confusion", pd.concat(conf))
    return runs


ARCH = [
    ("DINOv2 + KNN", "ViT-S/14, LVD-142M self-supervised (torch.hub, pinned)", "all", 0, "384", "none (retrieval)", "K, weighting, cosine"),
    ("DINOv3 + KNN", "ViT-S/16 distilled, LVD-1689M (Meta)", "all", 0, "384", "none (retrieval)", "K, weighting, cosine"),
    ("DINOv2-SALAD + KNN", "ViT-B/14 + SALAD, released weights (serizba/salad; authors trained them for place recognition)",
     "all", 0, "8448", "none here", "K, weighting, cosine"),
    ("DINOv3 regression head / MTL", "DINOv3 ViT-S/16 + Linear(384,256)-ReLU-Dropout(0.2) + xy head (2) + area head (4)",
     "backbone", 384 * 256 + 256 + 256 * 2 + 2 + 256 * 4 + 4, "384", "Huber + lambda x cross-entropy",
     "AdamW lr 1e-3, batch 64, <=50 epochs, patience 10"),
]


# ---------------------------------------------------------------- text and LaTeX
def tex(s):
    return str(s).replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("<=", r"$\leq$")


def latex(out, sel, chosen):
    d = out.root / "overleaf"
    (d / "figures").mkdir(parents=True)
    main = ["fig04_cdf", "fig03_dataset_size", "fig08_heatmap_round"]
    appendix = ["fig07_heatmap_area", "fig09_knn_parameters", "fig10_mtl_lambda", "fig11_training_curves", "fig12_spatial_error"]
    for n in main + appendix:
        if (out.fig / f"{n}.pdf").exists():
            shutil.copyfile(out.fig / f"{n}.pdf", d / "figures" / f"{n}.pdf")
    cap = {"fig04_cdf": "Cumulative distribution of validation localization error, selected configuration per family.",
           "fig03_dataset_size": "Error versus fraction of training data (K=1 retrieval).",
           "fig08_heatmap_round": "Median error (m) by shooting round.",
           "fig07_heatmap_area": "Median error (m) by campus area.",
           "fig09_knn_parameters": "Effect of K and distance weighting.",
           "fig10_mtl_lambda": "Effect of the area-classification weight $\\lambda$ (mean of 3 seeds).",
           "fig11_training_curves": "Head training curves (15\\% standing-point holdout).",
           "fig12_spatial_error": "Spatial distribution of errors (clipped at 30 m)."}
    lines = [r"% requires \usepackage{booktabs}", r"\begin{table}[t]\centering\small",
             r"\caption{Preliminary validation results (821 images). Configuration per family chosen by the rule: within 1 m of the best median, lowest P90.}",
             r"\label{tab:main}", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Method & Setting & Median & Mean & P90 & $\leq$5 m & $\leq$10 m \\", r"\midrule"]
    for r in sel.itertuples():
        row = (f"{tex(r.family)} & {tex(r.setting.replace('lambda', 'lam.'))} & {r.median_m:.2f} & {r.mean_m:.2f} & "
               f"{r.p90_m:.2f} & {r.pct_within_5m:.1f}\\% & {r.pct_within_10m:.1f}\\% \\\\")
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (d / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figs = [r"% requires \usepackage{graphicx}"]
    for part, names in (("Main report", main), ("Appendix", appendix)):
        figs.append(f"% ---- {part} ----")
        for n in names:
            if (d / "figures" / f"{n}.pdf").exists():
                figs += [r"\begin{figure}[t]\centering", rf"\includegraphics[width=\linewidth]{{figures/{n}.pdf}}",
                         rf"\caption{{{cap[n]}}}\label{{fig:{n}}}", r"\end{figure}", ""]
    (d / "figures.tex").write_text("\n".join(figs), encoding="utf-8")
    (d / "README.md").write_text("\n".join([
        "# Overleaf material", "", "- Main report: `table_main.tex` (primary table), " + ", ".join(main) + ".",
        "- Appendix: " + ", ".join(appendix) + ".",
        "- `results_discussion.tex` is an outline of verified facts, not finished prose: the course does not allow "
        "AI-written report text, so write the sentences yourselves.", ""]), encoding="utf-8")
    return d


def findings(table, sel, chosen, stats, size, mtl, dist, cover, val, long, failures, configs):
    """Numbers used by both summaries, all computed from the predictions."""
    f = {}
    best = lambda col, hi=False: table.loc[table[col].idxmax() if hi else table[col].idxmin()]
    f["best"] = [("median", best("median_m"), "median_m"), ("mean", best("mean_m"), "mean_m"), ("P90", best("p90_m"), "p90_m"),
                 ("within 5 m", best("pct_within_5m", True), "pct_within_5m"),
                 ("within 10 m", best("pct_within_10m", True), "pct_within_10m"),
                 ("night median", best("night_median_m"), "night_median_m"), ("night P90", best("night_p90_m"), "night_p90_m")]
    fam = {r.family: r for r in sel.itertuples()}
    k1 = {r.family: r for r in table[(table.k == 1) & (table.percent == 100)].itertuples()}
    f["fam"], f["k1"] = fam, k1
    rep = configs[chosen.config_id][0]
    p = rep["pred"]
    f["area"] = p.groupby("area").error_m.agg(["count", "median", "mean", lambda e: e.quantile(0.9)])
    f["area"].columns = ["n", "median_m", "mean_m", "p90_m"]
    night = []
    for r in sel.itertuples():
        x = configs[r.config_id][0]["pred"]
        day, eve = x.error_m[x["round"] != "evening"], x.error_m[x["round"] == "evening"]
        night.append({"family": r.family, "day_median": day.median(), "night_median": eve.median(),
                      "day_p90": day.quantile(0.9), "night_p90": eve.quantile(0.9), "n_day": len(day), "n_night": len(eve)})
    f["night"] = pd.DataFrame(night)
    e = rep["err"]
    f["mean_wo_top10pct"] = e[e <= np.percentile(e, 90)].mean()
    f["share_top10pct"] = 100 * e[e > np.percentile(e, 90)].sum() / e.sum()
    f["gps_val_median"] = val.gps_h_error_m.median()
    f["gps_val_p90"] = val.gps_h_error_m.quantile(0.9)
    f["n_fail"] = len(failures)
    return f


def summaries(out, table, sel, chosen, stats, size, mtl, dist, cover, val, long, failures, configs, issues):
    f = findings(table, sel, chosen, stats, size, mtl, dist, cover, val, long, failures, configs)
    bt = pd.DataFrame([{"metric": m, "family": r.family, "setting": r.setting, "value": r[c]} for m, r, c in f["best"]])

    def ci(a, b, k="median"):
        s = stats[(stats.a == a) & (stats.b == b)]
        if not len(s):
            return "n/a"
        s = s.iloc[0]
        return f"{s[f'd_{k}_m']:+.2f} m [{s[f'd_{k}_lo']:+.2f}, {s[f'd_{k}_hi']:+.2f}]"

    c, k1 = chosen, f["k1"]
    d2, d3, sa = k1["DINOv2 + KNN"], k1["DINOv3 + KNN"], k1["DINOv2-SALAD + KNN"]
    nb = f["night"]
    areas = f["area"].sort_values("median_m", ascending=False)
    ms = size[size.smallest_within_1m]
    he_size = "; ".join(f"{r.family}: {r.percent}% ({r.train_photos} תמונות, {r.standing_points} נקודות)" for r in ms.itertuples())
    reg = sel[sel.family == "DINOv3 regression head"].iloc[0]
    l0 = table[(table["lambda"] == 0) & (table.huber_delta == "1.0")].iloc[0]
    lam = table[(table["lambda"] > 0) & (table.huber_delta == "1.0")].sort_values("lambda")
    lam_txt = "; ".join(f"lambda={r['lambda']}: חציון {r.median_m:.2f}, P90 {r.p90_m:.2f}" for _, r in lam.iterrows())

    he = ["# סיכום ניתוח התוצאות (ראשוני)", "",
          "**כל המסקנות הן תוצאות ולידציה ראשוניות.** `ConvNeXt` לא נכלל אם טרם הסתיים, וההגדרות הושוו על סט הוולידציה עצמו.",
          "", f"בדיקות עקביות: {'כולן עברו' if not issues else 'נכשלו: ' + '; '.join(issues)}.", "",
          "## 1. איזה מודל הוא הטוב ביותר ולמה?",
          f"- לפי כלל הבחירה (עד 1 מ' מהחציון הטוב, ואז `P90` הנמוך): **{c.family}, {c.setting}**.",
          f"- ההבדל מול `DINOv3` בהגדרה הנבחרת (חציון, רווח סמך 95%): {ci(c.family, 'DINOv3 + KNN')}.",
          "- מה שנמדד: שכן קרוב על מאפיינים שאומנו לזיהוי מקום. למה זה עוזר הוא השערה, כי לא הופרדו הרשת הגדולה והצבירה.",
          "", "## 2. מה השגיאה הממוצעת והחציון שלו?",
          f"- חציון {c.median_m:.2f} מ', ממוצע {c.mean_m:.2f} מ', `P90` {c.p90_m:.2f} מ', `P95` {c.p95_m:.2f} מ', מקסימום {c.max_m:.1f} מ'.",
          f"- עד 5 / 10 / 20 מ': {c.pct_within_5m:.1f}% / {c.pct_within_10m:.1f}% / {c.pct_within_20m:.1f}%. מעל 30 מ': {c.n_over_30m:.0f} תמונות.",
          "", "## 3. למה יש הבדל בין הממוצע לחציון?",
          f"- ההתפלגות בעלת זנב ארוך: 10% התמונות הגרועות אחראיות ל־{f['share_top10pct']:.0f}% מסכום השגיאות.",
          f"- בלעדיהן הממוצע הוא {f['mean_wo_top10pct']:.2f} מ' (חישוב להמחשה בלבד; שום תמונה לא הוסרה).",
          "", "## 4. איזו גישה מצמצמת הכי טוב טעויות קיצוניות?",
          *[f"- {m}: {r.family}, {r.setting} = {r[col]:.2f}" for m, r, col in f["best"] if m in ("P90", "night P90")],
          "", "## 5. האם `DINOv3` טוב מ־`DINOv2`?",
          f"- `K=1`, 100%: חציון {d3.median_m:.2f} מול {d2.median_m:.2f}, `P90` {d3.p90_m:.2f} מול {d2.p90_m:.2f}.",
          f"- הפרש חציון {ci('DINOv3 + KNN', 'DINOv2 + KNN')}; ממוצע {ci('DINOv3 + KNN', 'DINOv2 + KNN', 'mean')}; `P90` {ci('DINOv3 + KNN', 'DINOv2 + KNN', 'p90')}.",
          "", "## 6. האם `SALAD` שיפר?",
          f"- `K=1`, 100%: חציון {sa.median_m:.2f} מול {d2.median_m:.2f}, ממוצע {sa.mean_m:.2f} מול {d2.mean_m:.2f}, `P90` {sa.p90_m:.2f} מול {d2.p90_m:.2f}.",
          f"- הפרש חציון {ci('DINOv2-SALAD + KNN', 'DINOv2 + KNN')}; `P90` {ci('DINOv2-SALAD + KNN', 'DINOv2 + KNN', 'p90')}.",
          "- ההשוואה כוללת גם החלפה מ־`ViT-S` ל־`ViT-B`.",
          "", "## 7. האם `MTL` שיפר?",
          f"- לא. `lambda=0`: חציון {l0.median_m:.2f}, `P90` {l0.p90_m:.2f}. {lam_txt}.",
          f"- ראש הרגרסיה חלש משמעותית מ־`DINOv3 + KNN` (חציון {reg.median_m:.2f} מול {d3.median_m:.2f}).",
          "", "## 8. כמה נתוני אימון צריך באמת?",
          f"- הכמות הקטנה ביותר עם חציון עד 1 מ' מהמאגר המלא (`K=1`): {he_size}.",
          "- ההגרעון ב־`P90` גדול יותר, ראו `DATASET_SIZE_ANALYSIS.csv`. הדגימה נעשתה פעם אחת (`seed` 42).",
          "", "## 9. איזה אזור הכי קשה?",
          *[f"- {a}: חציון {r.median_m:.2f}, `P90` {r.p90_m:.2f} (n={int(r.n)})" for a, r in areas.iterrows()],
          "- הדירוג תלוי במדד ובמודל, ראו `AREA_ANALYSIS.csv`.",
          "", "## 10. כמה הלילה משפיע?",
          *[f"- {r.family}: חציון {r.day_median:.2f} ביום מול {r.night_median:.2f} בלילה; `P90` {r.day_p90:.2f} מול {r.night_p90:.2f}."
            for r in nb.itertuples()],
          f"- n: {nb.n_day.iloc[0]} יום, {nb.n_night.iloc[0]} ערב.",
          "", "## 11. מגבלות עיקריות",
          f"- הוולידציה אינה עצמאית: {int(cover.near_same_view.sum())} מתוך 821 תמונות עם תמונת אימון עד 2 מ' ו־15 מעלות.",
          f"- דיוק ה־`GPS` המדווח בוולידציה: חציון {f['gps_val_median']:.1f} מ', `P90` {f['gps_val_p90']:.1f} מ'. שגיאות מתחת לכמה מטרים אינן ניתנות להבחנה מרעש התווית.",
          "- ארבעה אזורים בלבד; אין מבחן של צלם אחר; `K` וההגדרות נבחרו על הוולידציה; תת־הקבוצות נדגמו פעם אחת.",
          "- נקודות העמידה משוערות.",
          "", "## 12. אילו ניסויים כדאי לעשות הלאה? (המלצות, לא אושרו)",
          "- סט מבחן עצמאי של צלם אחר, ביום אחר. זה החשוב ביותר.",
          "- `DINOv2 ViT-B/14` עם `CLS`, כדי להפריד בין גודל הרשת לבין `SALAD`.",
          "- לסיים את `ConvNeXt` ולהריץ את הניתוח מחדש.",
          "- תוספת תמונות ערב, וראש רגרסיה עם מאפיינים מתוקננים ותקרת אפוקים גבוהה יותר (נבחרים על ה־holdout של האימון).",
          ""]
    out.text("RESULTS_SUMMARY_HE.md", he)

    def bullet_groups():
        return [
            ("Setup", ["821 validation images, 4,570 training images, 4 areas, 3 shooting rounds.",
                       "Error: haversine distance (m). " + NOTE]),
            ("Model comparison", [f"{r.family} ({r.setting}): median {r.median_m:.2f}, mean {r.mean_m:.2f}, P90 {r.p90_m:.2f} m; "
                                  f"{r.pct_within_5m:.1f}% <= 5 m, {r.pct_within_10m:.1f}% <= 10 m." for r in sel.itertuples()]
             + [f"Selected by rule: {c.family}, {c.setting}."]),
            ("Backbone and aggregation", [f"DINOv3 - DINOv2 (K=1): median {ci('DINOv3 + KNN', 'DINOv2 + KNN')}.",
                                          f"SALAD - DINOv2 (K=1): median {ci('DINOv2-SALAD + KNN', 'DINOv2 + KNN')}, "
                                          f"P90 {ci('DINOv2-SALAD + KNN', 'DINOv2 + KNN', 'p90')}.",
                                          "Confound: ViT-B vs ViT-S and weights trained for place recognition."]),
            ("Learned head and multi-task", [f"Regression head (lambda=0): median {l0.median_m:.2f} m vs {d3.median_m:.2f} m for DINOv3 KNN.",
                                             *[f"lambda={r['lambda']}: median {r.median_m:.2f}, P90 {r.p90_m:.2f} m (3 seeds)." for _, r in lam.iterrows()],
                                             "The auxiliary task did not improve localization."]),
            ("Amount of data", [f"{r.family} {r.percent}%: {r.train_photos} photos, median {r.median_m:.2f}, P90 {r.p90_m:.2f} m."
                                for r in size.itertuples()]),
            ("Areas and lighting", [f"{a}: median {r.median_m:.2f}, P90 {r.p90_m:.2f} m (n={int(r.n)}), selected model." for a, r in areas.iterrows()]
             + [f"{r.family}: night P90 {r.night_p90:.1f} m vs day {r.day_p90:.1f} m." for r in nb.itertuples()]),
            ("Limitations", ["Validation shares areas and period with training; not an independent test.",
                             f"Reported GPS accuracy of the validation labels: median {f['gps_val_median']:.1f} m.",
                             "Settings compared on the validation set; one subset draw; estimated standing points."]),
        ]

    en = ["# Results and discussion: fact outline (preliminary)", "",
          "Verified numbers in point form. It is not report prose: the course does not allow AI-written report text.", ""]
    tx = [r"% Fact outline, not prose: write the sentences yourselves (course rule on AI-written text).",
          r"\section{Results and Discussion}", r"\input{table_main}"]
    for title, items in bullet_groups():
        en += [f"## {title}", "", *[f"- {i}" for i in items], ""]
        tx += [rf"\subsection{{{tex(title)}}}", r"\begin{itemize}", *[rf"\item {tex(i)}" for i in items], r"\end{itemize}"]
    out.text("RESULTS_AND_DISCUSSION_EN.md", en)
    d = latex(out, sel, chosen)
    (d / "results_discussion.tex").write_text("\n".join(tx) + "\n", encoding="utf-8")
    out.csv("BEST_BY_METRIC.csv", bt)


def make_zip(folder):
    path = folder.with_suffix(".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file() and "_imported" not in f.parts:
                z.write(f, f.relative_to(folder.parent))
        z.write(Path(__file__), f"{folder.name}/analyze_results.py")
    print(f"zip: {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--include-convnext", action="store_true")
    ap.add_argument("--convnext-zip", type=Path)
    ap.add_argument("--extra-runs", type=Path, action="append", default=[], help="folder holding finished run folders")
    ap.add_argument("--zip-only", type=Path)
    a = ap.parse_args()
    if a.zip_only:
        return make_zip(a.zip_only.resolve())
    root = a.out
    if root is None:
        base = PROJECT_DIR / "outputs" / f"analysis_{date.today().isoformat()}"
        root, v = base, 2
        while root.exists() or root.with_suffix(".zip").exists():
            root, v = base.with_name(f"{base.name}_v{v}"), v + 1
    assert not root.exists(), f"{root} exists; an analysis is never overwritten"

    signature = verify(DATA)["data_signature"]
    train, val, _ = load_data(DATA, 100)
    audit = load_audit()
    folders = sorted([*RUNS.glob("dino*_s42_*"), *MTL.glob("mtl_*")])
    if a.include_convnext or a.convnext_zip:
        folders += sorted([*RUNS.glob("convnext*"), *(RUNS / "colab_import").glob("convnext*")])
    for extra in a.extra_runs:
        folders += sorted(extra.iterdir())
    out = Out(root)
    if a.convnext_zip:                       # unpacked inside the new folder; the experiment folders stay untouched
        target = (root / "_imported").resolve()
        with zipfile.ZipFile(a.convnext_zip) as z:
            assert all((target / n).resolve().is_relative_to(target) for n in z.namelist()), "unsafe path in zip"
            z.extractall(target)
        folders += sorted(p.parent for p in target.rglob("status.json"))
    runs, rejected = collect(folders, val, signature)
    assert len({r["run_id"] for r in runs}) == len(runs), "the same run was given twice"
    configs = by_config(runs)
    print(f"{len(runs)} runs, {len(configs)} configurations, rejected: {rejected}")

    dist, cover, issues = verification(out, runs, rejected, train, val, audit)

    table = config_table(configs).sort_values(["family", "percent", "setting"]).reset_index(drop=True)
    per_run = pd.DataFrame([{"level": "run", "config_id": r["cid"], "run_id": r["run_id"], "family": r["family"],
                             "setting": r["label"], "percent": r["percent"], "seed": r["config"]["seed"],
                             **metrics(r["err"])} for r in runs])
    out.csv("COMPLETE_RESULTS.csv", pd.concat([table.assign(level="configuration"), per_run], ignore_index=True))
    out.csv("MODEL_DETAILS.csv", pd.DataFrame(ARCH, columns=["model", "architecture_and_weights", "frozen",
                                                            "trained_parameters", "embedding_dim", "loss", "hyperparameters"]))
    sel = pd.DataFrame([select(table[(table.family == f) & (table.percent == 100)]) for f in FAMILIES
                        if ((table.family == f) & (table.percent == 100)).any()]).reset_index(drop=True)
    chosen = select(table[table.percent == 100])
    best = [("overall rule", chosen)] + [(f"rule within family", r) for _, r in sel.iterrows()]
    for name, col, hi in (("best median", "median_m", False), ("best mean", "mean_m", False), ("best P90", "p90_m", False),
                          ("best within 5 m", "pct_within_5m", True), ("best within 10 m", "pct_within_10m", True),
                          ("best night median", "night_median_m", False), ("best night P90", "night_p90_m", False)):
        best.append((name, table.loc[table[col].idxmax() if hi else table[col].idxmin()]))
    out.csv("BEST_CONFIGURATIONS.csv", pd.DataFrame([{"criterion": n, **r.to_dict()} for n, r in best]))

    # dataset size: everything except the data amount is held constant
    subs = {s["percent"]: s for s in read_json(DATA / "subsets.json")["summary"]}
    size = table[(table.k == 1) | ((table.family == "ConvNeXt-Tiny") & table.setting.str.contains("huber partial"))]
    size = size[size.groupby("family").percent.transform("nunique") > 1].sort_values(["family", "percent"]).copy()
    size["train_photos"] = size.percent.map(lambda p: subs[p]["photos"])
    size["standing_points"] = size.percent.map(lambda p: subs[p]["standing_points"])
    for col in ("median_m", "mean_m", "p90_m"):
        prev = size.groupby("family")[col].shift()
        size[f"{col}_gain_abs"] = prev - size[col]
        size[f"{col}_gain_pct"] = 100 * (prev - size[col]) / prev
    size["smallest_within_1m"] = False
    for fam, g in size.groupby("family"):
        full = g[g.percent == 100].median_m
        if len(full):
            size.loc[g[g.median_m <= full.iloc[0] + 1].percent.idxmin(), "smallest_within_1m"] = True
    out.csv("DATASET_SIZE_ANALYSIS.csv", size)

    # pairs of strong or directly comparable configurations
    groups = audit.set_index("image_id").stop_id.loc[val.image_id].to_numpy()
    stack = lambda cid: np.stack([r["err"] for r in configs[cid]])
    k1 = {r.family: r.config_id for r in table[(table.k == 1) & (table.percent == 100)].itertuples()}
    s = {r.family: r.config_id for r in sel.itertuples()}
    pairs = [("DINOv3 + KNN", "DINOv2 + KNN", k1, k1, "K=1"), ("DINOv2-SALAD + KNN", "DINOv2 + KNN", k1, k1, "K=1"),
             ("DINOv2-SALAD + KNN", "DINOv3 + KNN", k1, k1, "K=1")]
    pairs += [(chosen.family, f, s, s, "selected") for f in s if f != chosen.family]
    pairs += [(f, f, s, k1, "selected vs K=1") for f in k1 if s[f] != k1[f]]
    stats = [{"a": x, "b": y, "comparison": kind, "a_config": p[x], "b_config": q[y], **bootstrap(stack(p[x]), stack(q[y]), groups)}
             for x, y, p, q, kind in pairs]
    zero = table[(table["lambda"] == 0)].set_index("huber_delta").config_id
    for r in table[table["lambda"] > 0].itertuples():
        stats.append({"a": "DINOv3 MTL", "b": "lambda=0", "comparison": r.setting, "a_config": r.config_id,
                      "b_config": zero[r.huber_delta], **bootstrap(stack(r.config_id), stack(zero[r.huber_delta]), groups)})
    for fam, g in size.groupby("family"):
        ids = g.set_index("percent").config_id
        for lo_p, hi_p in zip(PERCENTS, PERCENTS[1:]):
            if lo_p in ids and hi_p in ids:
                stats.append({"a": f"{fam} {hi_p}%", "b": f"{fam} {lo_p}%", "comparison": "data amount", "a_config": ids[hi_p],
                              "b_config": ids[lo_p], **bootstrap(stack(ids[hi_p]), stack(ids[lo_p]), groups)})
    stats = pd.DataFrame(stats)
    out.csv("STATISTICAL_COMPARISONS.csv", stats)

    hp = table[table.percent == 100].copy()
    ref = {}
    for fam, g in hp.groupby("family"):
        base = g[g.k == 1] if g.k.notna().any() else g[(g["lambda"] == 0) & (g.huber_delta == "1.0")]
        if len(base):
            ref[fam] = base.iloc[0]
    if "DINOv3 regression head" in ref:
        ref["DINOv3 MTL"] = ref["DINOv3 regression head"]
    for col in ("median_m", "mean_m", "p90_m"):
        hp[f"change_{col}_vs_baseline"] = [r[col] - ref[r.family][col] if r.family in ref else np.nan for _, r in hp.iterrows()]
    hp["baseline"] = hp.family.map(lambda f: "K=1" if f.endswith("KNN") else "lambda=0, delta=1.0" if f.startswith("DINOv3") else "")
    out.csv("HYPERPARAMETER_ANALYSIS.csv", hp)

    area_rows, round_rows = [], []
    for r in runs:
        p = r["pred"]
        head = {"config_id": r["cid"], "family": r["family"], "setting": r["label"]}
        for col, store in (("area", area_rows), ("round", round_rows)):
            for v, g in p.groupby(col):
                store.append({**head, "group": col, "area": v if col == "area" else "all",
                              "round": v if col == "round" else "all", **metrics(g.error_m)})
        for (ar, ro), g in p.groupby(["area", "round"]):
            round_rows.append({**head, "group": "area x round", "area": ar, "round": ro, **metrics(g.error_m)})
    for name, rows in (("AREA_ANALYSIS.csv", area_rows), ("SHOOTING_ROUND_ANALYSIS.csv", round_rows)):
        t = pd.DataFrame(rows).groupby(["config_id", "family", "setting", "group", "area", "round"], sort=False).mean().reset_index()
        out.csv(name, t)

    make_figures(out, table, configs, sel, val)
    long, bins, failures, retrieval = error_analysis(out, configs, sel, val, train, audit, cover)
    mtl = mtl_analysis(out, configs, val)

    if {"DINOv2 + KNN", "DINOv2-SALAD + KNN"} <= set(retrieval):
        a2 = configs[k1["DINOv2 + KNN"]][0]["err"]
        a3 = configs[k1["DINOv2-SALAD + KNN"]][0]["err"]
        salad = []
        p = configs[k1["DINOv2 + KNN"]][0]["pred"]
        for name, mask in [("all", np.ones(len(a2), bool)), ("DINOv2 confused (>30 m)", a2 > 30),
                           *[(f"area {v}", (p.area == v).to_numpy()) for v in AREAS],
                           *[(f"round {v}", (p["round"] == v).to_numpy()) for v in ROUNDS]]:
            salad.append({"subset": name, "n": int(mask.sum()), "dinov2_median_m": np.median(a2[mask]),
                          "salad_median_m": np.median(a3[mask]), "dinov2_p90_m": np.percentile(a2[mask], 90),
                          "salad_p90_m": np.percentile(a3[mask], 90), "salad_better": int((a3[mask] < a2[mask] - 1).sum()),
                          "salad_worse": int((a3[mask] > a2[mask] + 1).sum()),
                          "salad_within_10m": int((a3[mask] <= 10).sum()), "salad_over_30m": int((a3[mask] > 30).sum())})
        out.csv("SALAD_VS_DINOV2.csv", pd.DataFrame(salad))

    summaries(out, table, sel, chosen, stats, size, mtl, dist, cover, val, long, failures, configs, issues)
    print(sel[["family", "setting", "median_m", "mean_m", "p90_m", "pct_within_5m", "pct_within_10m"]].round(2).to_string(index=False))
    print("chosen:", chosen.family, chosen.setting, "| issues:", issues)
    print(stats[["a", "b", "comparison", "d_median_m", "d_median_lo", "d_median_hi", "d_p90_m", "d_p90_lo", "d_p90_hi"]].round(2).to_string(index=False))
    print("out:", root)
    make_zip(root)


if __name__ == "__main__":
    main()
