"""
train.py — Training loop for the CNN-MIL model with early stopping.

Usage:
    python -m mil.train    (from project root)
"""
import numpy as np
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG, seed_everything


def train_mil(model, dl_train, dl_val, device="cpu",
              epochs=CFG["epochs"], lr=CFG["lr"], patience=CFG["patience"]):
    """
    Train the MIL model with Huber loss and AdamW optimizer.

    Args:
        model:    MILRegressor instance (already on device)
        dl_train: DataLoader for training bags
        dl_val:   DataLoader for validation bags
        device:   'cpu' or 'cuda'
        epochs:   max training epochs
        lr:       learning rate
        patience: early-stopping patience

    Returns:
        dict with training history: {epoch_losses, val_maes, best_val_mae}
    """
    seed_everything(CFG["rng_seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=10.0)

    best = {"val": 1e9, "state": None}
    remaining_patience = patience
    history = {"epoch_losses": [], "val_maes": []}

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────────
        model.train()
        tr_loss = 0.0
        for bag, y, _ in dl_train:
            bag = bag.squeeze(0).to(device)
            y = y.to(device).view(1)
            opt.zero_grad()
            m, a, _ = model(bag)
            pred = (0.5 * m + 0.5 * a).view(1)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item()

        avg_loss = tr_loss / max(1, len(dl_train))
        history["epoch_losses"].append(avg_loss)

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        val_mae_list = []
        with torch.no_grad():
            for bag, y, _ in dl_val:
                bag = bag.squeeze(0).to(device)
                y = y.to(device).view(1)
                m, a, _ = model(bag)
                pred = (0.5 * m + 0.5 * a).view(1)
                val_mae_list.append(abs((pred - y).item()))

        val_mae = float(np.mean(val_mae_list)) if val_mae_list else float("inf")
        history["val_maes"].append(val_mae)

        print(f"  epoch {epoch:02d}  train_loss={avg_loss:.3f}  val_MAE={val_mae:.3f}")

        # ── Early stopping ────────────────────────────────────────────
        if val_mae < best["val"] - 1e-6:
            best.update(val=val_mae, state={k: v.clone() for k, v in model.state_dict().items()})
            remaining_patience = patience
        else:
            remaining_patience -= 1
            if remaining_patience == 0:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Restore best checkpoint
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    history["best_val_mae"] = best["val"]
    return history
