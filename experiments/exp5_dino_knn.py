"""Experiments 5-7, local track: KNN on frozen DINO features (no training).

    .venv/Scripts/python experiments/exp5_dino_knn.py                                  # DINOv2
    .venv/Scripts/python experiments/exp5_dino_knn.py --dinov3-weights <file.pth>      # DINOv2 and DINOv3

Experiment 5/6: K=1, cosine, on 25/50/75/100% of the training list. Experiment 7 (100% only): K=3,5,10, plain
against inverse-distance weighted mean. DINOv3 weights need Meta's approval; without the file it is skipped.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

import _path  # noqa: F401
from campus_exp import (PERCENTS, SEED, VERSION, is_done, load_data, predictions, save_run, sha256, sha256_text,
                        verify, versions, write_json)
from campus_train import MEAN, STD
from utils import PROJECT_DIR

ROOT = PROJECT_DIR / "outputs" / "campus_exp_5_7"
DATA, RUNS = ROOT / "package" / "data", ROOT / VERSION
MODELS = {
    # input (h, w): short side 224, rounded to the patch size; the cached photos are 299x224
    "dinov2_vits14": {"repo": "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8", "size": (294, 224)},
    "dinov3_vits16": {"repo": "facebookresearch/dinov3", "size": (304, 224)},
}
KS = (3, 5, 10)


@torch.no_grad()
def extract(model, ids, size, device, batch=16):
    tf = transforms.Compose([transforms.Resize(size, antialias=True), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    out = []
    for i in range(0, len(ids), batch):
        x = torch.stack([tf(Image.open(DATA / "images" / f"{n}.jpg").convert("RGB")) for n in ids[i:i + batch]])
        out.append(model(x.to(device)).cpu())          # forward() returns the normalised CLS token
    f = torch.cat(out)
    return (f / f.norm(dim=1, keepdim=True)).numpy()


def features(name, train_ids, val_ids, signature, weights):
    """Cached per dataset signature, model, weights and preprocessing."""
    spec = MODELS[name]
    key = {"model": name, "repo": spec["repo"], "size_hw": spec["size"], "data_signature": signature,
           "weights_sha256": sha256(weights) if weights else "torch.hub default"}
    path = RUNS / "features" / f"{name}_{sha256_text(key)[:8]}.pt"
    if path.exists():
        c = torch.load(path, weights_only=False)
        assert c["train_ids"] == train_ids and c["val_ids"] == val_ids
        return c["train"], c["val"], key
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extra = {"weights": str(weights)} if weights else {}
    model = torch.hub.load(spec["repo"], name, trust_repo=True, **extra).to(device).eval()
    t0 = time.time()
    ft, fv = extract(model, train_ids, spec["size"], device), extract(model, val_ids, spec["size"], device)
    key["extract_seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": ft, "val": fv, "train_ids": train_ids, "val_ids": val_ids, "key": key}, path)
    print(f"{name}: features of {len(train_ids) + len(val_ids)} photos in {key['extract_seconds']}s")
    return ft, fv, key


def knn(sim, xy, k, weighted):
    idx = np.argsort(-sim, axis=1, kind="stable")[:, :max(k, 10)]
    near = idx[:, :k]
    if not weighted:
        return xy[near].mean(1), idx[:, :10]
    w = 1 / (np.maximum(0, 1 - np.take_along_axis(sim, near, 1)) + 1e-6)
    return (xy[near] * (w / w.sum(1, keepdims=True))[..., None]).sum(1), idx[:, :10]


def run(name, key, percent, k, weighted, train, val, centre, ft, fv):
    """ft: features of this level's training photos, in the order of `train`."""
    config = {**key, "method": "knn", "percent": percent, "seed": SEED, "k": k, "metric": "cosine",
              "weighting": "inverse cosine distance" if weighted else "mean", "dataset_version": VERSION,
              "train_photos": len(train), "centre": centre}
    config.pop("extract_seconds", None)
    tag = f"k{k}" + ("w" if weighted else "")
    run_id = f"{name}_knn_{tag}_p{percent}_s{SEED}_{sha256_text(config)[:8]}"
    run_dir = RUNS / run_id
    if is_done(run_dir):
        return
    t0 = time.time()
    sim = fv @ ft.T
    pred_xy, top = knn(sim, train[["x_m", "y_m"]].to_numpy(), k, weighted)
    pred = predictions(val, pred_xy, centre, run_id)
    save_run(run_dir, config, pred, time.time() - t0, "local")
    ids = train.image_id.to_numpy()
    pd.DataFrame({"image_id": val.image_id.repeat(top.shape[1]), "rank": np.tile(np.arange(1, 11), len(val)),
                  "neighbour_id": ids[top].ravel(),
                  "cosine": np.take_along_axis(sim, top, 1).ravel().round(5)}) \
        .to_csv(run_dir / "neighbours.csv", index=False, encoding="utf-8-sig")
    print(f"{run_id}: median {pred.error_m.median():.2f} m, p90 {np.percentile(pred.error_m, 90):.1f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dinov3-weights", type=Path, help="DINOv3 ViT-S/16 (LVD-1689M) weights file")
    a = ap.parse_args()
    signature = verify(DATA)["data_signature"]
    full, val, centre = load_data(DATA, 100)
    todo = {"dinov2_vits14": None}
    if a.dinov3_weights:
        todo["dinov3_vits16"] = a.dinov3_weights
    for name, weights in todo.items():
        ft, fv, key = features(name, full.image_id.tolist(), val.image_id.tolist(), signature, weights)
        row = {i: n for n, i in enumerate(full.image_id)}
        for percent in PERCENTS:
            train, _, _ = load_data(DATA, percent)
            run(name, key, percent, 1, False, train, val, centre, ft[[row[i] for i in train.image_id]], fv)
        for k in KS:
            for weighted in (False, True):
                run(name, key, 100, k, weighted, full, val, centre, ft, fv)
        # Euclidean distance between normalised vectors must give the same neighbour order as cosine
        sample = fv[::20]
        cos = np.argsort(-(sample @ ft.T), axis=1, kind="stable")[:, :10]
        euc = np.argsort(np.linalg.norm(ft[None] - sample[:, None], axis=2), axis=1, kind="stable")[:, :10]
        write_json(RUNS / f"euclidean_check_{name}.json", {
            "queries": len(sample), "same_top1": float((cos[:, 0] == euc[:, 0]).mean()),
            "same_top10_order": float((cos == euc).all(1).mean()),
            "note": "identical ranking up to ties and rounding; not an independent comparison of representations"})
        print(f"{name}: euclidean on normalised vectors gives the same top-1 in {(cos[:, 0] == euc[:, 0]).mean():.0%}")
    print(versions())


if __name__ == "__main__":
    main()
