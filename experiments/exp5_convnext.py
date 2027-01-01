"""One ConvNeXt run of experiments 5-7 (same code locally and on Colab).

    python experiments/exp5_convnext.py --data DATA --runs RUNS                       # 100%, Huber, partial
    python experiments/exp5_convnext.py --data DATA --runs RUNS --percent 50
    python experiments/exp5_convnext.py --data DATA --runs RUNS --status              # table of the 7 runs
    python experiments/exp5_convnext.py --data DATA --runs RUNS --check               # small load/gradient test

Running the same command again continues an interrupted run; a finished run is skipped.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from campus_exp import (SEED, VERSION, is_done, load_data, predictions, read_json, save_run, sha256_text, verify,
                        versions, write_json)
from campus_train import build_model, fit, load_images, loss_function, prepare, set_train_mode, weights_sha

# priority order of the task
RUNS = [(100, "huber", "partial"), (50, "huber", "partial"), (25, "huber", "partial"), (75, "huber", "partial"),
        (100, "mse", "partial"), (100, "mae", "partial"), (100, "huber", "full")]


def make_config(percent, loss, unfreeze, signature):
    return {"model": "convnext_tiny", "weights": "IMAGENET1K_V1", "percent": percent, "seed": SEED, "loss": loss,
            "huber_delta_m": 5.0, "unfreeze": unfreeze, "optimizer": "AdamW", "lr_backbone": 1e-4, "lr_head": 1e-3,
            "weight_decay": 0.01, "effective_batch": 16, "max_epochs": 50, "patience": 7,
            "input": "224x224, aspect kept, padded", "augmentation": "brightness/contrast 0.2, no flip",
            "selection": "lowest validation median", "dataset_version": VERSION, "data_signature": signature}


def run_id(c):
    return f"convnext_tiny_{c['unfreeze']}_{c['loss']}_p{c['percent']}_s{c['seed']}_{sha256_text(c)[:8]}"


def status_table(runs, signature):
    rows = []
    for k, (percent, loss, unfreeze) in enumerate(RUNS, 1):
        d = runs / run_id(make_config(percent, loss, unfreeze, signature))
        row = {"#": k, "percent": percent, "loss": loss, "unfreeze": unfreeze, "status": "waiting",
               "epochs": "", "best_val_median_m": ""}
        if (d / "history.csv").exists():
            h = pd.read_csv(d / "history.csv")
            row.update(status="started", epochs=len(h), best_val_median_m=round(h.val_median_m.min(), 2))
        if is_done(d):
            row["status"] = "done"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True, help="folder of this environment only")
    ap.add_argument("--percent", type=int, default=100, choices=[25, 50, 75, 100])
    ap.add_argument("--loss", default="huber", choices=["huber", "mse", "mae"])
    ap.add_argument("--unfreeze", default="partial", choices=["partial", "full"])
    ap.add_argument("--batch", type=int, default=16, help="physical batch; 8 if the GPU runs out of memory")
    ap.add_argument("--environment", default="local", choices=["local", "colab"])
    ap.add_argument("--take-over", action="store_true", help="continue a run started in the other environment")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    manifest = verify(a.data, images=False)
    signature = manifest["data_signature"]
    if a.status:
        print(status_table(a.runs, signature).to_string(index=False))
        return
    verify(a.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not a.check:
        sys.exit("no GPU: run only --check here, train where a GPU is available")

    config = make_config(a.percent, a.loss, a.unfreeze, signature)
    name = run_id(config)
    run_dir = (a.runs / "_checks" / name) if a.check else (a.runs / name)
    if not a.check and is_done(run_dir):
        print(f"{name}: already finished, skipped")
        return
    if (run_dir / "status.json").exists():
        before = read_json(run_dir / "status.json")["environment"]
        assert before == a.environment or a.take_over, f"run was started on {before}; stop it there, then --take-over"

    train, val, centre = load_data(a.data, a.percent)
    xy = train[["x_m", "y_m"]].to_numpy()
    norm = {"mean_m": xy.mean(0).tolist(), "scale_m": float((xy - xy.mean(0)).std()), "from": f"training {a.percent}%"}
    train_t = torch.tensor((xy - xy.mean(0)) / norm["scale_m"], dtype=torch.float32)
    val_xy = val[["x_m", "y_m"]].to_numpy()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = build_model(a.unfreeze)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"{name}\ntrainable tensors {len(trainable)}: {sorted({'.'.join(n.split('.')[:2]) for n in trainable})}; "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    print(f"train {len(train)} | val {len(val)} | {device}")

    if a.check:
        n = min(a.batch, 16)
        images = load_images(a.data, train.image_id[:n])
        model.to(device)
        set_train_mode(model, a.unfreeze)
        x = prepare(images, device)
        out = model(x)
        loss = loss_function(a.loss, 5.0 / norm["scale_m"])(out.float(), train_t[:n].to(device))
        loss.backward()
        assert tuple(out.shape) == (n, 2) and tuple(x.shape[1:]) == (3, 224, 224) and torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        print(f"check ok: input {tuple(x.shape)}, output {tuple(out.shape)}, loss {loss.item():.3f}, gradients finite")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "norm.json", norm)
    info = {"environment": a.environment, "versions": versions(), "pretrained_sha256": weights_sha(),
            "code_commit": manifest["git_commit"], "physical_batch": a.batch,
            "started": datetime.now().isoformat(timespec="seconds")}
    sessions = read_json(run_dir / "sessions.json") if (run_dir / "sessions.json").exists() else []
    write_json(run_dir / "sessions.json", sessions + [info])
    write_json(run_dir / "status.json", {"status": "running", "environment": a.environment})
    t0 = time.time()
    print("loading images ...", flush=True)
    train_images, val_images = load_images(a.data, train.image_id), load_images(a.data, val.image_id)
    try:
        history, pred_xy = fit(model, train_images, train_t, val_images, val_xy, norm, config, run_dir, device,
                               a.batch)
    except torch.cuda.OutOfMemoryError:
        sys.exit("out of GPU memory: run the same command with --batch 8 (continues from the last checkpoint)")
    seconds = sum(r["seconds"] for r in history)
    best = int(np.argmin([r["val_median_m"] for r in history]))
    save_run(run_dir, {**config, "best_epoch": history[best]["epoch"], "epochs_run": len(history),
                       "update_steps": history[-1]["steps"], "train_photos": len(train), "norm": norm,
                       "centre": centre}, predictions(val, pred_xy, centre, name), seconds, a.environment)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    print(pd.read_csv(run_dir / "metrics.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
