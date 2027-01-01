"""Experiment 8: multi-task head (coordinates + campus area) on frozen DINOv3 ViT-S/16 embeddings.

    .venv/Scripts/python experiments/exp8_mtl.py

Embeddings are read from the cache written by exp5_dino_knn.py (nothing is recomputed). The number of epochs is
chosen by early stopping on 15% of the training standing points (per area); then the head is retrained on all
training photos for that many epochs. The 821 validation photos are used only to measure. Area classification is
an auxiliary task: the coordinate head never sees its output.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

import _path  # noqa: F401
from campus_exp import (group_metrics, load_data, metrics, predictions, save_run, sha256_text, verify, versions)
from evaluation import md_table
from utils import PROJECT_DIR

ROOT = PROJECT_DIR / "outputs" / "campus_exp_5_7"
DATA, KNN_RUNS = ROOT / "package" / "data", ROOT / "campus_clean_v1"
OUT = PROJECT_DIR / "outputs" / "exp8_mtl"

LAMBDAS = (0.0, 0.1, 0.3, 0.5)
SEEDS = (42, 43, 44)
# delta in normalised target units: 1.0 = PyTorch default (main); "5m" = the threshold of experiments 5-7 (check)
DELTAS = ("1.0", "5m")
LR, BATCH, MAX_EPOCHS, PATIENCE, HIDDEN, DROPOUT = 1e-3, 64, 50, 10, 256, 0.2
HOLDOUT = 0.15


class MultiTaskHead(nn.Module):
    def __init__(self, dim, areas):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dim, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        self.xy = nn.Linear(HIDDEN, 2)
        self.area = nn.Linear(HIDDEN, areas)

    def forward(self, x):
        h = self.shared(x)
        return self.xy(h), self.area(h)          # two independent heads


def holdout_mask(train):
    """True for photos of the held-out standing points (same stops for every lambda and seed)."""
    rng = np.random.default_rng(42)
    held = []
    for _, g in train.groupby("area"):
        stops = sorted(g.stop_id.astype(str).unique())
        held += list(rng.choice(stops, max(1, round(HOLDOUT * len(stops))), replace=False))
    return train.stop_id.astype(str).isin(held).to_numpy()


def fit(f, xy, area, lam, delta, seed, epochs, f_hold=None, xy_hold=None):
    """Train on (f, xy, area). With a holdout: stop early and return the best epoch count."""
    torch.manual_seed(seed)
    mean, scale = xy.mean(0), float(np.sqrt(xy.var(0).mean()))      # training statistics only
    t = torch.from_numpy((xy - mean) / scale).float()
    a = torch.from_numpy(area).long()
    model = MultiTaskHead(f.shape[1], int(area.max()) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    huber = nn.HuberLoss(delta=1.0 if delta == "1.0" else 5 / scale)
    ce = nn.CrossEntropyLoss()
    best, best_epochs, history = float("inf"), 0, []
    for epoch in range(epochs):
        model.train()
        total_h = total_c = 0.0
        order = torch.randperm(len(f))
        for i in range(0, len(f), BATCH):
            b = order[i:i + BATCH]
            out_xy, out_area = model(f[b])
            loss_h, loss_c = huber(out_xy, t[b]), ce(out_area, a[b])
            optimizer.zero_grad()
            (loss_h + lam * loss_c).backward()
            optimizer.step()
            total_h += loss_h.item() * len(b)
            total_c += loss_c.item() * len(b)
        row = {"epoch": epoch + 1, "huber": total_h / len(f), "cross_entropy": total_c / len(f)}
        if f_hold is not None:
            pred, _ = predict(model, f_hold, mean, scale)
            row["holdout_median_m"] = float(np.median(np.hypot(*(pred - xy_hold).T)))
            if row["holdout_median_m"] < best:
                best, best_epochs = row["holdout_median_m"], epoch + 1
        history.append(row)
        if f_hold is not None and epoch + 1 - best_epochs >= PATIENCE:
            break
    return model, mean, scale, best, best_epochs, pd.DataFrame(history)


@torch.no_grad()
def predict(model, f, mean, scale):
    model.eval()
    out_xy, out_area = model(f)
    return out_xy.numpy() * scale + mean, out_area.argmax(1).numpy()


def analyse(best_name, pred, train, val):
    """The 20 largest errors of the selected run next to the DINOv3 1-nearest-neighbour answer."""
    knn_dir = next(KNN_RUNS.glob("dinov3_vits16_knn_k1_p100_*"))
    knn = pd.read_csv(knn_dir / "predictions_val.csv").set_index("image_id")
    near = pd.read_csv(knn_dir / "neighbours.csv").query("rank == 1").set_index("image_id")
    txy = train[["x_m", "y_m"]].to_numpy()
    p = pred.copy()
    p["knn_error_m"] = knn.loc[p.image_id, "error_m"].to_numpy()
    p["knn_neighbour"] = near.loc[p.image_id, "neighbour_id"].to_numpy()
    p["nearest_train_m"] = [float(np.hypot(*(txy - q).T).min()) for q in val[["x_m", "y_m"]].to_numpy()]
    worst = p.sort_values("error_m", ascending=False).head(20)
    cols = ["image_id", "area", "round", "device", "error_m", "knn_error_m", "nearest_train_m",
            "knn_neighbour"]
    worst[cols].to_csv(OUT / "largest_errors.csv", index=False, encoding="utf-8-sig", float_format="%.2f")

    fig, axes = plt.subplots(8, 2, figsize=(6, 30))
    for row, q in zip(axes, worst.head(8).itertuples()):
        row[0].imshow(Image.open(DATA / "images" / f"{q.image_id}.jpg"))
        row[0].set_title(f"validation: MTL {q.error_m:.0f} m, {q.area}, {q.round}", fontsize=8)
        row[1].imshow(Image.open(DATA / "images" / f"{q.knn_neighbour}.jpg"))
        row[1].set_title(f"KNN neighbour: {q.knn_error_m:.0f} m", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "largest_errors.png", dpi=80)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    w = p.sort_values("error_m", ascending=False).head(40)
    ax.scatter(train.x_m, train.y_m, s=3, c="#cccccc", label="training photos")
    ax.plot([w.true_x_m, w.pred_x_m], [w.true_y_m, w.pred_y_m], c="#888888", lw=0.8)
    ax.scatter(w.true_x_m, w.true_y_m, s=18, c="green", label="true")
    ax.scatter(w.pred_x_m, w.pred_y_m, s=18, c="red", label="predicted")
    ax.set(aspect="equal", title=f"40 largest errors, {best_name}", xlabel="x east (m)", ylabel="y north (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "largest_errors_map.png", dpi=130)
    plt.close(fig)

    top10 = p.sort_values("error_m", ascending=False).head(int(0.1 * len(p)))
    return {"worst_10pct_n": len(top10),
            "worst_10pct_evening_share": float((top10["round"] == "evening").mean()),
            "all_evening_share": float((p["round"] == "evening").mean()),
            "worst_10pct_area_wrong_share": float((~top10.area_correct).mean()),
            "all_area_wrong_share": float((~p.area_correct).mean()),
            "worst_10pct_knn_also_over_20m_share": float((top10.knn_error_m > 20).mean()),
            "worst_10pct_median_nearest_train_m": float(top10.nearest_train_m.median()),
            "all_median_nearest_train_m": float(p.nearest_train_m.median())}


def main():
    signature = verify(DATA)["data_signature"]
    train, val, centre = load_data(DATA, 100)
    cache = torch.load(next((KNN_RUNS / "features").glob("dinov3_vits16_*.pt")), weights_only=False)
    assert cache["train_ids"] == train.image_id.tolist() and cache["val_ids"] == val.image_id.tolist()
    assert cache["key"]["data_signature"] == signature
    f_train, f_val = torch.from_numpy(cache["train"].copy()).float(), torch.from_numpy(cache["val"].copy()).float()
    names = sorted(train.area.unique())
    area = train.area.map({n: i for i, n in enumerate(names)}).to_numpy()
    xy = train[["x_m", "y_m"]].to_numpy()
    hold = holdout_mask(train)
    print(f"early-stopping holdout: {hold.sum()} of {len(train)} training photos", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    rows, preds = [], {}
    for delta in DELTAS:
        for lam in LAMBDAS:
            for seed in SEEDS:
                t0 = time.time()
                _, _, _, hold_median, epochs, hist = fit(f_train[~hold], xy[~hold], area[~hold], lam, delta, seed,
                                                         MAX_EPOCHS, f_train[hold], xy[hold])
                model, mean, scale, _, _, _ = fit(f_train, xy, area, lam, delta, seed, epochs)
                pred_xy, pred_area = predict(model, f_val, mean, scale)
                train_median = float(np.median(np.hypot(*(predict(model, f_train, mean, scale)[0] - xy).T)))
                name = f"mtl_d{delta}_l{lam}_s{seed}"
                config = {"model": "dinov3_vits16_mtl", "lambda": lam, "seed": seed, "huber_delta": delta,
                          "epochs": epochs, "lr": LR, "batch": BATCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                          "hidden": HIDDEN, "dropout": DROPOUT, "holdout_photos": int(hold.sum()),
                          "mean_m": mean.tolist(), "scale_m": scale, "areas": names, "centre": centre,
                          "data_signature": signature, "features_key": sha256_text(cache["key"])}
                pred = predictions(val, pred_xy, centre, name)
                pred["pred_area"] = [names[i] for i in pred_area]
                pred["area_correct"] = pred.pred_area == pred.area
                save_run(OUT / name, config, pred, time.time() - t0, "local")
                hist.to_csv(OUT / name / "history_holdout.csv", index=False)
                torch.save(model.state_dict(), OUT / name / "model.pt")
                preds[name] = pred
                rows.append({"run": name, "delta": delta, "lambda": lam, "seed": seed, "epochs": epochs,
                             "holdout_median_m": hold_median, "train_median_m": train_median, "area_acc_pct": 100 * pred.area_correct.mean(),
                             **metrics(pred.error_m)})
                print(f"{name}: epochs {epochs:2d} | holdout {hold_median:.2f} | val median "
                      f"{rows[-1]['median_m']:.2f} mean {rows[-1]['mean_m']:.2f} p90 {rows[-1]['p90_m']:.1f}",
                      flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "all_runs.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    cols = ["epochs", "train_median_m", "holdout_median_m", "median_m", "mean_m", "p90_m", "pct_within_5m", "pct_within_10m",
            "area_acc_pct"]
    summary = runs.groupby(["delta", "lambda"])[cols].mean().reset_index()
    summary["median_std"] = runs.groupby(["delta", "lambda"]).median_m.std().to_numpy()
    summary.to_csv(OUT / "summary_by_lambda.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # selection uses the training holdout only, main delta only
    main_delta = summary[summary.delta == "1.0"]
    lam = float(main_delta.loc[main_delta.holdout_median_m.idxmin(), "lambda"])
    best_name = f"mtl_d1.0_l{lam}_s42"

    groups = []
    for label, folder in (("DINOv3 KNN k=1", "dinov3_vits16_knn_k1_p100_*"),
                          ("DINOv3 KNN k=3 weighted", "dinov3_vits16_knn_k3w_p100_*")):
        p = pd.read_csv(next(KNN_RUNS.glob(folder)) / "predictions_val.csv")
        groups.append(group_metrics(p).assign(method=label))
    for (delta, l), g in runs.groupby(["delta", "lambda"]):
        per_seed = pd.concat([group_metrics(preds[n]) for n in g.run])
        groups.append(per_seed.groupby(["group", "value"], sort=False).mean().reset_index()
                      .assign(method=f"MTL delta={delta} lambda={l}"))
    groups = pd.concat(groups)
    groups = groups[groups.group != "device"]
    gcols = ["method", "group", "value", "n", "median_m", "mean_m", "p90_m", "pct_within_5m", "pct_within_10m"]
    groups[gcols].to_csv(OUT / "comparison_by_group.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    stats = analyse(best_name, preds[best_name], train, val)
    # with lambda=0 the area head is never trained: take the area numbers from the lambda=0.1 run
    aux = preds["mtl_d1.0_l0.1_s42"]
    far = aux.sort_values("error_m", ascending=False).head(stats["worst_10pct_n"])
    stats["worst_10pct_area_wrong_share"] = float((~far.area_correct).mean())
    stats["all_area_wrong_share"] = float((~aux.area_correct).mean())
    text = ["# Experiment 8: multi-task head on frozen DINOv3 ViT-S/16", "",
            "Generated by `experiments/exp8_mtl.py`. MTL rows are the mean of 3 seeds. 821 validation photos.",
            f"Selected by the training holdout: lambda={lam} (delta=1.0).", "",
            "## Overall", "", md_table(groups[groups.group == "all"][gcols].drop(columns=["group", "value"]).round(2)),
            "", "## By lambda", "", md_table(summary.round(2)), "",
            "## By area and round", "", md_table(groups[groups.group != "all"][gcols].round(2)), "",
            f"## Largest errors ({best_name})", "", *[f"- {k}: {v:.2f}" for k, v in stats.items()], "",
            "Area shares are from the lambda=0.1 run (its own 10% largest errors).", ""]
    (OUT / "results.md").write_text("\n".join(text), encoding="utf-8")
    print(summary.round(2).to_string(index=False))
    print(groups[groups.group == "all"][gcols].round(2).to_string(index=False))
    print("selected lambda:", lam, stats)
    print(versions())


if __name__ == "__main__":
    main()
