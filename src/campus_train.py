"""ConvNeXt-Tiny regression for experiments 5-7: images in memory, AdamW, mixed precision, resumable.

The loop of experiment 1 (src/train.py) is left as it was.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

from campus_exp import sha256, write_json

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = 224


def load_images(data, ids):
    """All photos as one uint8 tensor (N, 3, H, W): long side 224, aspect kept. Padding is added per batch."""
    out = None
    for i, image_id in enumerate(ids):
        with Image.open(Path(data) / "images" / f"{image_id}.jpg") as im:
            s = SIZE / max(im.size)
            a = np.array(im.convert("RGB").resize((round(im.width * s), round(im.height * s)), Image.BILINEAR))
        if out is None:
            out = torch.empty((len(ids), 3, a.shape[0], a.shape[1]), dtype=torch.uint8)
        out[i] = torch.from_numpy(a).permute(2, 0, 1)
    return out


def prepare(batch, device, generator=None):
    """uint8 -> normalised 224x224. With a generator (training only): brightness and contrast up to 0.2."""
    x = batch.to(device, non_blocking=True).float() / 255
    if generator is not None:
        f = 0.8 + 0.4 * torch.rand(2, len(x), 1, 1, 1, generator=generator)
        f = f.to(device)
        x = (x * f[0]).clamp(0, 1)
        grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2)).view(-1, 1, 1, 1)
        x = ((x - grey) * f[1] + grey).clamp(0, 1)
    x = (x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)
    h, w = x.shape[2:]
    left, top = (SIZE - w) // 2, (SIZE - h) // 2
    return F.pad(x, (left, SIZE - w - left, top, SIZE - h - top))  # 0 after normalising = the mean colour


def build_model(unfreeze):
    """ImageNet ConvNeXt-Tiny with a 2-output head. partial: last stage, final norm and head are trained."""
    model = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    if unfreeze == "partial":
        model.requires_grad_(False)
        model.features[7].requires_grad_(True)
        model.classifier.requires_grad_(True)
    return model


def weights_sha():
    name = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[1]
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    return sha256(path) if path.exists() else "not downloaded"


def set_train_mode(model, unfreeze):
    model.train()
    if unfreeze == "partial":          # frozen blocks must not use stochastic depth
        for i in range(7):
            model.features[i].eval()


def loss_function(name, delta):
    """All three on the same normalised targets; delta = the Huber threshold in the same units."""
    return {"huber": nn.HuberLoss(delta=delta, reduction="sum"), "mse": nn.MSELoss(reduction="sum"),
            "mae": nn.L1Loss(reduction="sum")}[name]


@torch.no_grad()
def predict(model, images, device, batch=64):
    model.eval()
    return torch.cat([model(prepare(images[i:i + batch], device)).float().cpu()
                      for i in range(0, len(images), batch)]).numpy()


class Checkpoints:
    """Write a new file, read it back, only then move the pointer. Keeps the last two."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir) / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)

    def pointer(self, name):
        p = self.dir / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def save(self, name, epoch, state, keep=2):
        path = self.dir / f"{name}_e{epoch:03d}.pt"
        torch.save(state, path)
        torch.load(path, map_location="cpu", weights_only=False)
        write_json(self.dir / f"{name}.json", {"file": path.name, "epoch": epoch})
        for old in sorted(self.dir.glob(f"{name}_e*.pt"))[:-keep]:
            old.unlink()

    def load(self, name):
        p = self.pointer(name)
        return None if p is None else torch.load(self.dir / p["file"], map_location="cpu", weights_only=False)


def fit(model, train_images, train_t, val_images, val_xy, norm, config, run_dir, device, physical_batch,
        max_epochs=None):
    """Train until no better validation median for `patience` epochs. Resumes from the last checkpoint.
    Returns (history, predictions in metres of the best epoch)."""
    mean, scale = np.array(norm["mean_m"]), norm["scale_m"]
    effective, seed = config["effective_batch"], config["seed"]
    model.to(device)
    head = list(model.classifier[2].parameters())
    ids = {id(p) for p in head}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    optimizer = torch.optim.AdamW([{"params": body, "lr": config["lr_backbone"]},
                                   {"params": head, "lr": config["lr_head"]}], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = loss_function(config["loss"], config["huber_delta_m"] / scale)
    ck = Checkpoints(run_dir)
    start, best, best_epoch, history, steps = 0, float("inf"), -1, [], 0
    state = ck.load("last")
    if state is not None:
        assert state["config"] == config, "checkpoint belongs to another configuration"
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        start, best, best_epoch, history, steps = (state[k] for k in
                                                   ("next_epoch", "best", "best_epoch", "history", "steps"))
        print(f"resuming at epoch {start} (best {best:.2f} m at epoch {best_epoch})")

    last_epoch = max_epochs or config["max_epochs"]
    for epoch in range(start, last_epoch):
        if epoch - 1 - best_epoch >= config["patience"]:
            break
        t0 = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        set_train_mode(model, config["unfreeze"])
        # order and augmentation depend only on seed and epoch, so a resumed run is the same run
        g = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = torch.randperm(len(train_images), generator=g)
        total = 0.0
        for b in range(0, len(order), effective):
            group = order[b:b + effective]
            optimizer.zero_grad()
            for c in range(0, len(group), physical_batch):
                idx = group[c:c + physical_batch]
                with torch.autocast("cuda", enabled=device == "cuda"):
                    out = model(prepare(train_images[idx], device, g))
                loss = loss_fn(out.float(), train_t[idx].to(device)) / (2 * len(group))
                scaler.scale(loss).backward()
                total += loss.item() * len(group)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
        pred = predict(model, val_images, device) * scale + mean
        err = np.hypot(*(pred - val_xy).T)
        row = {"epoch": epoch, "train_loss": total / len(order), "val_median_m": float(np.median(err)),
               "val_mean_m": float(err.mean()), "val_p90_m": float(np.percentile(err, 90)),
               "seconds": round(time.time() - t0, 1),
               "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0,
               "physical_batch": physical_batch, "steps": steps}
        history.append(row)
        if row["val_median_m"] < best:
            best, best_epoch = row["val_median_m"], epoch
            ck.save("best", epoch, {"model": model.state_dict(), "epoch": epoch, "config": config, "norm": norm},
                    keep=1)
        ck.save("last", epoch, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "next_epoch": epoch + 1, "best": best, "best_epoch": best_epoch, "history": history, "steps": steps,
            "config": config, "norm": norm, "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None})
        pd.DataFrame(history).to_csv(Path(run_dir) / "history.csv", index=False)
        print(f"epoch {epoch:2d} | loss {row['train_loss']:.4f} | val median {row['val_median_m']:.2f} m "
              f"p90 {row['val_p90_m']:.1f} | best {best:.2f} (e{best_epoch}) | {row['seconds']}s "
              f"| {row['gpu_peak_gb']} GB", flush=True)
        if epoch < 3:
            avg = np.mean([r["seconds"] for r in history])
            print(f"   about {avg:.0f}s per epoch; at most {avg * (last_epoch - epoch - 1) / 60:.0f} more minutes "
                  "(early stopping usually ends sooner)", flush=True)
    model.load_state_dict(ck.load("best")["model"])
    return history, predict(model, val_images, device) * scale + mean
