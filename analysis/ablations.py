"""
ablations.py — Pooling ablation and bag-size sensitivity analysis.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG
from analysis.evaluate import spearman_rho


def ablate_pooling(model, dl_test, device="cpu"):
    """
    Compare mean-pooling vs attention-pooling predictions.

    Returns:
        (mean_pool_metrics, attn_pool_metrics) — each a dict.
    """
    model.eval()
    y_true, y_mean, y_attn = [], [], []

    with torch.no_grad():
        for bag, y, _ in dl_test:
            bag = bag.squeeze(0).to(device)
            y_val = y.item()
            mean_pred, attn_pred, _ = model(bag)
            y_true.append(y_val)
            y_mean.append(mean_pred.item())
            y_attn.append(attn_pred.item())

    def metrics(t, p):
        return {
            "MAE": mean_absolute_error(t, p),
            "R2":  r2_score(t, p),
            "rho": spearman_rho(t, p),
        }

    return metrics(y_true, y_mean), metrics(y_true, y_attn)


def bag_size_sensitivity(model, dl_test, device="cpu",
                         bag_sizes=(64, 128, 256)):
    """
    Measure MAE sensitivity to different bag sizes at test time.

    Returns:
        pd.DataFrame with columns [bag_size, MAE]
    """
    out = []
    for bs in bag_sizes:
        ys, ps = [], []
        with torch.no_grad():
            for bag, y, _ in dl_test:
                full = bag.squeeze(0)
                rows = torch.randperm(full.shape[0])[:min(bs, full.shape[0])]
                bag_bs = full[rows].to(device)
                mean_pred, attn_pred, _ = model(bag_bs)
                ps.append(0.5 * mean_pred.item() + 0.5 * attn_pred.item())
                ys.append(y.item())
        out.append({"bag_size": bs, "MAE": mean_absolute_error(ys, ps)})

    return pd.DataFrame(out)
