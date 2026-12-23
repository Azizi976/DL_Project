"""Experiment 2: does frozen DINOv2 ViT-S/14 pick a closer training photo than frozen ResNet18? (KNN, k=1)

    python experiments/exp2_dinov2.py        # writes only into outputs/exp2_dinov2/
"""
import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD
from evaluation import (DEVICE, IMAGE_DIR, check_reference, errors_m, load, md_table,
                                 resnet_features, summarise)
from utils import DL_OUTPUT_ROOT

OUT = DL_OUTPUT_ROOT / "exp2_dinov2"
REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"  # pinned commit
# The ViT needs sides that are multiples of 14. The cached photos are 224x299 (w x h); resizing to 224x294
# keeps the whole field of view (a 1.7% squeeze) instead of cropping.
SIZE_HW = (294, 224)


@torch.no_grad()
def dinov2_features(model, names):
    tf = transforms.Compose([transforms.Resize(SIZE_HW, antialias=True), transforms.ToTensor(),
                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    feats = []
    for i in range(0, len(names), 32):
        x = torch.stack([tf(Image.open(IMAGE_DIR / n).convert("RGB")) for n in names[i:i + 32]])
        feats.append(model(x.to(DEVICE)).cpu())  # forward() returns the normalised CLS token
    f = torch.cat(feats)
    return f / f.norm(dim=1, keepdim=True)


def cached_dinov2(split):
    path = OUT / "features_dinov2.pt"
    if path.exists():
        c = torch.load(path, weights_only=False)
        if c["train_names"] == split["train"] and c["val_names"] == split["val"]:
            return c["train"], c["val"]
    model = torch.hub.load(REPO, "dinov2_vits14", trust_repo=True).to(DEVICE).eval()
    f_train, f_val = dinov2_features(model, split["train"]), dinov2_features(model, split["val"])
    torch.save({"train": f_train, "val": f_val, "train_names": split["train"], "val_names": split["val"],
                "model": "dinov2_vits14", "repo": REPO, "size_hw": SIZE_HW}, path)
    return f_train, f_val


def figure_per_image(wide):
    d = wide.sort_values("error_resnet18", ascending=False).reset_index(drop=True)
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(x - 0.2, d["error_resnet18"], 0.4, label="ResNet18")
    ax.bar(x + 0.2, d["error_dinov2"], 0.4, label="DINOv2 ViT-S/14")
    ax.axhline(10, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, [q.rsplit("_", 1)[0].replace("IMG_", "") for q in d["query"]], rotation=90, fontsize=8)
    ax.set_xlabel("validation photo (IMG number)")
    ax.set_ylabel("error (m)")
    ax.set_title("Error per validation photo, KNN k=1 (dashed: 10 m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "per_image_error.png", dpi=150)
    plt.close(fig)


def figure_cases(rows, path, title):
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 4.4 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows.itertuples()):
        for ax, name, text in [(ax_row[0], r.query, "Query"),
                               (ax_row[1], r.neighbour_resnet18, f"ResNet18 | {r.error_resnet18:.1f} m"),
                               (ax_row[2], r.neighbour_dinov2, f"DINOv2 | {r.error_dinov2:.1f} m")]:
            ax.imshow(Image.open(IMAGE_DIR / name))
            ax.set_title(f"{text}\n{name.rsplit('_', 1)[0]}", fontsize=10)
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()), h_pad=2)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split, meta, _ = load()
    train, val = split["train"], split["val"]
    features = {"resnet18": resnet_features(split), "dinov2": cached_dinov2(split)}

    wide = pd.DataFrame({"query": val})
    long, table = [], []
    for method, (f_train, f_val) in features.items():
        sim = f_val @ f_train.T
        top = sim.topk(1, dim=1)
        neighbour = [train[i] for i in top.indices[:, 0].tolist()]
        err = errors_m(meta, val, neighbour)
        if method == "resnet18":
            check_reference(err)
        wide[f"neighbour_{method}"], wide[f"error_{method}"] = neighbour, err
        long += [{"query": q, "neighbour": n, "method": method, "quota": "all", "repeat": 0,
                  "error_m": e, "similarity": s}
                 for q, n, e, s in zip(val, neighbour, err, top.values[:, 0].tolist())]
        table.append({"method": method, "gallery": len(train), **summarise(err)})
    wide["change_m"] = wide["error_dinov2"] - wide["error_resnet18"]  # negative = DINOv2 is better
    table = pd.DataFrame(table)

    table.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(long).to_csv(OUT / "per_image.csv", index=False, encoding="utf-8-sig")
    wide.sort_values("change_m").to_csv(OUT / "per_image_change.csv", index=False, encoding="utf-8-sig")

    worst2 = wide.nlargest(2, "error_resnet18")
    worse = wide[wide["change_m"] > 0.05].sort_values("change_m", ascending=False)
    better = wide[wide["change_m"] < -0.05]
    figure_per_image(wide)
    figure_cases(worst2, OUT / "cases_two_largest.png", "The two largest ResNet18 errors")
    if len(worse):
        figure_cases(worse.head(6), OUT / "cases_dinov2_worse.png", "Largest cases where DINOv2 is worse")

    # selection rule fixed in exp. 1: lower median; within 1 m, lower p90
    a, b = table.set_index("method").loc[["resnet18", "dinov2"]].to_dict("records")
    if abs(a["median_m"] - b["median_m"]) <= 1:
        chosen, why = ("dinov2" if b["p90_m"] < a["p90_m"] else "resnet18"), "medians within 1 m, lower p90"
    else:
        chosen, why = ("dinov2" if b["median_m"] < a["median_m"] else "resnet18"), "lower median"

    cols = ["query", "error_resnet18", "error_dinov2", "change_m"]
    text = ["# Experiment 2: ResNet18 vs DINOv2 ViT-S/14 (frozen, KNN k=1, 340 training photos)", "",
            md_table(table), "",
            f"Improved: {len(better)}, worse: {len(worse)}, unchanged: {len(wide) - len(better) - len(worse)} "
            f"(of {len(wide)}).", "", f"By the selection rule: **{chosen}** ({why}).", "",
            "## The two largest ResNet18 errors", "", md_table(worst2[cols]), "",
            "## Cases where DINOv2 is worse", "", md_table(worse[cols]), "",
            f"Input: DINOv2 gets the cached 224x299 photo resized to {SIZE_HW[1]}x{SIZE_HW[0]} (w x h), "
            "ImageNet normalisation, CLS token, L2 normalised. ResNet18 is unchanged.", ""]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
