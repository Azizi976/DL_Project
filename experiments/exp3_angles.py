"""Experiment 3: how many viewing directions per standing point are needed? (ResNet18 features, KNN k=1)

    python experiments/exp3_angles.py        # writes only into outputs/exp3_angles/
"""
import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from evaluation import check_reference, errors_m, load, md_table, resnet_features, summarise
from utils import DL_OUTPUT_ROOT

OUT = DL_OUTPUT_ROOT / "exp3_angles"
QUOTAS = [4, 8, 12]
SEEDS = range(10)  # fixed before the run


def select(headings, quota, start):
    """Indices of `quota` different photos whose headings are closest to equally spaced targets
    (optimal assignment, minimal total circular distance). A missing heading costs 180°, so it is used last.
    A point with no more than `quota` photos keeps all of them (no duplicates)."""
    if len(headings) <= quota:
        return np.arange(len(headings))
    targets = (start + 360.0 / quota * np.arange(quota)) % 360.0
    cost = np.abs((headings[None, :] - targets[:, None] + 180.0) % 360.0 - 180.0)
    return np.sort(linear_sum_assignment(np.nan_to_num(cost, nan=180.0))[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split, meta, heading = load()
    train, val = split["train"], split["val"]
    f_train, f_val = resnet_features(split)
    sim = (f_val @ f_train.T).numpy()
    h = heading.reindex(train).to_numpy(float)
    cluster = np.array([split["train_cluster"][n] for n in train])
    points = {c: np.flatnonzero(cluster == c) for c in sorted(set(cluster))}

    rows, chosen, metrics = [], [], []

    def evaluate(quota, repeat, idx):
        best = idx[np.argmax(sim[:, idx], axis=1)]
        neighbour = [train[i] for i in best]
        err = errors_m(meta, val, neighbour)
        rows.extend({"query": q, "neighbour": n, "method": "resnet18", "quota": quota, "repeat": repeat,
                     "error_m": e} for q, n, e in zip(val, neighbour, err))
        chosen.extend({"quota": quota, "repeat": repeat, "point": int(cluster[i]), "image_name": train[i],
                       "heading": h[i]} for i in idx)
        metrics.append({"quota": str(quota), "repeat": repeat, "gallery": len(idx), **summarise(err)})
        return err

    check_reference(evaluate("all", 0, np.arange(len(train))))
    for repeat in SEEDS:
        # one start angle per point and repeat, shared by all quotas
        starts = dict(zip(points, np.random.default_rng(repeat).uniform(0, 360, len(points))))
        for quota in QUOTAS:
            idx = np.concatenate([p[select(h[p], quota, starts[c])] for c, p in points.items()])
            evaluate(quota, repeat, idx)

    metrics = pd.DataFrame(metrics)
    pd.DataFrame(rows).to_csv(OUT / "per_image.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chosen).to_csv(OUT / "selected_images.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "metrics_by_repeat.csv", index=False)

    order = [str(q) for q in QUOTAS] + ["all"]
    g = metrics.drop(columns="repeat").groupby("quota")
    mean, std = g.mean().loc[order], g.std().loc[order].fillna(0)
    pd.concat({"mean": mean, "std": std}, axis=1).to_csv(OUT / "metrics_mean_std.csv")

    sizes = {c: len(p) for c, p in points.items()}
    short = pd.DataFrame([{"quota": q, "points": len(points), "points_below_quota": sum(n < q for n in sizes.values()),
                           "photos_selected": int(sum(min(n, q) for n in sizes.values()))} for q in QUOTAS])

    show = pd.DataFrame({"quota": order, "gallery": mean["gallery"].round().astype(int).values})
    for c in mean.columns.drop("gallery"):
        show[c] = [f"{m:.1f}" if q == "all" else f"{m:.1f} ± {s:.1f}" for q, m, s in zip(order, mean[c], std[c])]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(order))
    for ax, (col, title) in zip(axes, [("median_m", "Median error (m)"), ("p90_m", "90th percentile (m)"),
                                       ("pct_within_10m", "Within 10 m (%)")]):
        ax.errorbar(x, mean[col], yerr=std[col], marker="o", capsize=4)
        ax.set_xticks(x, [f"{q}\n({int(round(n))} photos)" for q, n in zip(order, mean["gallery"])])
        ax.set_xlabel("max directions per standing point")
        ax.set_title(title)
        ax.set_ylim(0, max(mean[col] + std[col]) * 1.2)
    fig.suptitle("Effect of the number of directions (mean ± std over 10 repeats)")
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_directions.png", dpi=150)
    plt.close(fig)

    text = ["# Experiment 3: number of directions per standing point (ResNet18 features, KNN k=1)", "",
            md_table(show), "", "## Photos selected", "", md_table(short), "",
            f"Photos per standing point: {min(sizes.values())}-{max(sizes.values())}. Missing training headings: "
            f"{int(np.isnan(h).sum())}. Standing points are estimated GPS clusters, not recorded ids.", "",
            "The std only shows the effect of which directions were picked from this data set; it is not an "
            "uncertainty over new validation photos, and the experiment does not test moving the photo budget "
            "to new standing points.", ""]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
