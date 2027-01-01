"""Experiments 5-7 for DINOv2 + SALAD (frozen, no fine-tuning), same KNN settings as exp5_dino_knn.py.

    .venv/Scripts/python experiments/exp5_salad_knn.py

Original implementation and pretrained weights: github.com/serizba/salad. The released SALAD weights exist only
for the ViT-B/14 backbone, so the backbone is larger than in the DINOv2 ViT-S/14 run.
"""
import sys
import time

import numpy as np
import torch

import _path  # noqa: F401
from campus_exp import PERCENTS, load_data, sha256, sha256_text, verify, versions, write_json
from exp5_dino_knn import DATA, KS, RUNS, extract, run

NAME = "dinov2_salad"
REPO = "serizba/salad:6aede13a3f6c25750bf7fde10209c06cb73060bb"
CKPT = "dino_salad.ckpt"
SIZE_HW = (294, 224)  # same as the DINOv2 run; both sides are multiples of 14


def load_model():
    """The SALAD repo has its own `utils` and `models`; hide this project's modules of the same name while loading."""
    ours = {n: sys.modules.pop(n) for n in ("utils", "models") if n in sys.modules}
    try:
        return torch.hub.load(REPO, "dinov2_salad", trust_repo=True)
    finally:
        for n in [n for n in sys.modules if n.split(".")[0] in ("utils", "models")]:
            del sys.modules[n]
        sys.modules.update(ours)


def features(train_ids, val_ids, signature):
    """Own cache file, keyed by dataset, code, input size and weights."""
    ckpt = torch.hub.get_dir() + "/checkpoints/" + CKPT
    path = next(iter((RUNS / "features").glob(f"{NAME}_*.pt")), None)
    if path:
        c = torch.load(path, weights_only=False)
        assert c["train_ids"] == train_ids and c["val_ids"] == val_ids and c["key"]["data_signature"] == signature
        assert c["key"]["repo"] == REPO and tuple(c["key"]["size_hw"]) == SIZE_HW
        return c["train"], c["val"], c["key"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model().to(device).eval()
    key = {"model": NAME, "repo": REPO, "size_hw": SIZE_HW, "data_signature": signature,
           "weights_sha256": sha256(ckpt)}
    t0 = time.time()
    ft, fv = extract(model, train_ids, SIZE_HW, device), extract(model, val_ids, SIZE_HW, device)
    key["extract_seconds"] = round(time.time() - t0, 1)
    if device == "cuda":
        key["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    out = RUNS / "features" / f"{NAME}_{sha256_text(key)[:8]}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": ft, "val": fv, "train_ids": train_ids, "val_ids": val_ids, "key": key}, out)
    print(f"{NAME}: {ft.shape[1]}-d features of {len(train_ids) + len(val_ids)} photos in "
          f"{key['extract_seconds']}s, peak VRAM {key.get('peak_vram_gb')} GB")
    return ft, fv, key


def main():
    signature = verify(DATA)["data_signature"]
    full, val, centre = load_data(DATA, 100)
    ft, fv, key = features(full.image_id.tolist(), val.image_id.tolist(), signature)
    key = {k: v for k, v in key.items() if k not in ("extract_seconds", "peak_vram_gb")}
    row = {i: n for n, i in enumerate(full.image_id)}
    for percent in PERCENTS:
        train, _, _ = load_data(DATA, percent)
        run(NAME, key, percent, 1, False, train, val, centre, ft[[row[i] for i in train.image_id]], fv)
    for k in KS:
        for weighted in (False, True):
            run(NAME, key, 100, k, weighted, full, val, centre, ft, fv)
    # same Euclidean check as the DINO script, one query at a time (the descriptors are long)
    sample = fv[::20]
    cos = np.argsort(-(sample @ ft.T), axis=1, kind="stable")[:, :10]
    euc = np.stack([np.argsort(np.linalg.norm(ft - q, axis=1), kind="stable")[:10] for q in sample])
    write_json(RUNS / f"euclidean_check_{NAME}.json", {
        "queries": len(sample), "same_top1": float((cos[:, 0] == euc[:, 0]).mean()),
        "same_top10_order": float((cos == euc).all(1).mean()),
        "note": "identical ranking up to ties and rounding; not an independent comparison of representations"})
    print(versions())


if __name__ == "__main__":
    main()
