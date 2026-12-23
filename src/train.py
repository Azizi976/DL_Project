"""One training loop shared by both trained models (Adam, early stopping, a checkpoint every epoch)."""
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the loader; trains when an optimizer is given. Returns mean loss, predictions, targets."""
    model.train(optimizer is not None)
    total, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            preds.append(out.detach().cpu())
            targets.append(y.cpu())
    return total / len(loader.dataset), torch.cat(preds).numpy(), torch.cat(targets).numpy()


def median_error_m(pred, target, scale):
    """Median distance in metres between normalised predictions and targets."""
    d = (pred - target) * scale
    return float(np.median(np.hypot(d[:, 0], d[:, 1])))


def train(model, train_loader, val_loader, scale, out_dir, lr, epochs, device,
          loss_fn=nn.MSELoss(), patience=10, extra=None):
    """Train with Adam. Keeps the epoch with the lowest validation median error (best.pt).
    Saves last.pt every epoch, so a rerun after a disconnect resumes where it stopped.
    extra: values stored next to the weights (centre, scale...) for predict_gps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start, best, best_epoch, history = 0, float("inf"), -1, []

    if (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start, best, best_epoch, history = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["history"]
        print(f"resuming after epoch {ck['epoch']} (best {best:.2f} m at epoch {best_epoch})")

    for epoch in range(start, epochs):
        if epoch - best_epoch > patience:  # early stopping: no improvement for `patience` epochs
            print(f"early stop: no improvement since epoch {best_epoch}")
            break
        t0 = time.time()
        tr_loss, tr_pred, tr_y = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_pred, va_y = run_epoch(model, val_loader, loss_fn, device)
        row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
               "train_median_m": median_error_m(tr_pred, tr_y, scale),  # measured during training (augmented, train mode)
               "val_median_m": median_error_m(va_pred, va_y, scale), "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if row["val_median_m"] < best:
            best, best_epoch = row["val_median_m"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, **(extra or {})}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "history": history}, out_dir / "last.pt")
        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        print(f"epoch {epoch:3d} | loss train {tr_loss:.3f} val {va_loss:.3f} | "
              f"median m train {row['train_median_m']:.1f} val {row['val_median_m']:.1f} | {row['seconds']}s")

    model.load_state_dict(torch.load(out_dir / "best.pt", weights_only=False)["model"])
    print(f"loaded best epoch {best_epoch}: val median {best:.2f} m")
    return history
