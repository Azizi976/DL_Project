"""Experiment 4: experiment 3 (directions per standing point) repeated with DINOv2 features.

Same seeds and same selected photos as experiment 3, so the two models are compared on identical galleries.
    python experiments/exp4_angles_dinov2.py        # writes only into outputs/exp4_angles_dinov2/
"""
import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from exp3_angles import QUOTAS, SEEDS
from evaluation import errors_m, load, md_table, summarise
from utils import DL_OUTPUT_ROOT

OUT = DL_OUTPUT_ROOT / "exp4_angles_dinov2"
ORDER = [str(q) for q in QUOTAS] + ["all"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split, meta, _ = load()
    train, val = split["train"], split["val"]
    cache = torch.load(DL_OUTPUT_ROOT / "exp2_dinov2" / "features_dinov2.pt", weights_only=False)
    assert cache["train_names"] == train and cache["val_names"] == val
    sim = (cache["val"] @ cache["train"].T).numpy()
    index = {n: i for i, n in enumerate(train)}
    selected = pd.read_csv(DL_OUTPUT_ROOT / "exp3_angles" / "selected_images.csv",
                           encoding="utf-8-sig", dtype={"quota": str})

    rows, metrics = [], []
    for quota, repeat in [("all", 0)] + [(str(q), r) for r in SEEDS for q in QUOTAS]:
        part = selected[(selected["quota"] == quota) & (selected["repeat"] == repeat)]
        idx = np.array([index[n] for n in part["image_name"]])
        neighbour = [train[i] for i in idx[np.argmax(sim[:, idx], axis=1)]]
        err = errors_m(meta, val, neighbour)
        rows += [{"query": q, "neighbour": n, "method": "dinov2", "quota": quota, "repeat": repeat, "error_m": e}
                 for q, n, e in zip(val, neighbour, err)]
        metrics.append({"quota": quota, "repeat": repeat, "gallery": len(idx), **summarise(err)})
        if quota == "all":  # must reproduce experiment 2
            assert round(float(np.median(err)), 1) == 11.3, f"median {np.median(err):.2f}, expected 11.3"

    metrics = pd.DataFrame(metrics)
    pd.DataFrame(rows).to_csv(OUT / "per_image.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "metrics_by_repeat.csv", index=False)

    resnet = pd.read_csv(DL_OUTPUT_ROOT / "exp3_angles" / "metrics_by_repeat.csv", dtype={"quota": str})
    stats = {}
    for name, m in [("ResNet18", resnet), ("DINOv2", metrics)]:
        g = m.drop(columns="repeat").groupby("quota")
        stats[name] = (g.mean().loc[ORDER], g.std().loc[ORDER].fillna(0))

    show = []
    for q in ORDER:
        for name, (mean, std) in stats.items():
            row = {"quota": q, "model": name, "photos": int(round(mean.loc[q, "gallery"]))}
            for c in ["median_m", "mean_m", "p90_m", "pct_within_5m", "pct_within_10m", "pct_within_20m", "n_over_30m"]:
                row[c] = f"{mean.loc[q, c]:.1f}" + ("" if q == "all" else f" ± {std.loc[q, c]:.1f}")
            show.append(row)
    show = pd.DataFrame(show)
    show.to_csv(OUT / "comparison.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(ORDER))
    for ax, (col, title) in zip(axes, [("median_m", "Median error (m)"), ("p90_m", "90th percentile (m)"),
                                       ("pct_within_10m", "Within 10 m (%)")]):
        top = 0
        for name, (mean, std) in stats.items():
            ax.errorbar(x, mean[col], yerr=std[col], marker="o", capsize=4, label=name)
            top = max(top, (mean[col] + std[col]).max())
        ax.set_xticks(x, ORDER)
        ax.set_xlabel("max directions per standing point")
        ax.set_title(title)
        ax.set_ylim(0, top * 1.2)
        ax.legend()
    fig.suptitle("Number of directions: ResNet18 vs DINOv2 (KNN k=1, mean ± std over 10 repeats)")
    fig.tight_layout()
    fig.savefig(OUT / "directions_resnet_vs_dinov2.png", dpi=150)
    plt.close(fig)

    text = ["# Experiment 4: directions per standing point, DINOv2 ViT-S/14 vs ResNet18 (KNN k=1)", "",
            "Same selected photos for both models (seeds 0-9 of experiment 3). Same 33 validation photos.", "",
            md_table(show), ""]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
