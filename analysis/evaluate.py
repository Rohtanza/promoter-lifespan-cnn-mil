"""
evaluate.py — Evaluation with bootstrap confidence intervals.

Functions:
    safe_rmse           — sklearn-version-safe RMSE
    spearman_rho        — scipy-version-safe Spearman ρ
    metric_bootstrap    — paired bootstrap CIs for MAE, RMSE, R², ρ
    eval_dl             — evaluate MIL model on a DataLoader
"""
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG


def safe_rmse(y_true, y_pred):
    """RMSE compatible with sklearn versions lacking `squared` kwarg."""
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def spearman_rho(y_true, y_pred):
    """Spearman ρ compatible with both old and new scipy API."""
    r = spearmanr(y_true, y_pred)
    if hasattr(r, "statistic"):
        return float(r.statistic)
    if hasattr(r, "correlation"):
        return float(r.correlation)
    try:
        return float(r[0])
    except Exception:
        return float(np.nan)


def metric_bootstrap(y_true, y_pred, reps=CFG["n_boot"], seed=CFG["rng_seed"]):
    """
    Compute 95% bootstrap confidence intervals for MAE, RMSE, R², and ρ.

    Returns:
        dict with keys MAE_CI, RMSE_CI, R2_CI, rho_CI — each a (lo, hi) tuple.
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    maes, rmses, r2s, rhos = [], [], [], []

    for _ in range(reps):
        idx = rng.integers(0, n, size=n)
        yti, ypi = yt[idx], yp[idx]
        maes.append(mean_absolute_error(yti, ypi))
        rmses.append(safe_rmse(yti, ypi))
        r2s.append(r2_score(yti, ypi))
        rhos.append(spearman_rho(yti, ypi))

    def ci(a):
        lo, hi = np.percentile(a, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "MAE_CI":  ci(maes),
        "RMSE_CI": ci(rmses),
        "R2_CI":   ci(r2s),
        "rho_CI":  ci(rhos),
    }


def eval_dl(model, dl, device="cpu"):
    """
    Evaluate MIL model on a DataLoader.

    Returns:
        (metrics_dict, y_true, y_pred, attention_records)
    """
    model.eval()
    y_true, y_pred, attn_records = [], [], []

    with torch.no_grad():
        for bag, y, s in dl:
            bag = bag.squeeze(0).to(device)
            y_val = float(y.item())
            m, a, w = model(bag)
            pred = 0.5 * float(m.item()) + 0.5 * float(a.item())
            y_true.append(y_val)
            y_pred.append(pred)
            attn_records.append({
                "species": s[0],
                "weights": w.detach().cpu().numpy(),
            })

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    metrics = {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": safe_rmse(y_true, y_pred),
        "R2":   r2_score(y_true, y_pred),
        "rho":  spearman_rho(y_true, y_pred),
    }
    return metrics, y_true, y_pred, attn_records


def acceptance_gate(test_metrics, y_true):
    """
    Check if MIL model beats the naive-mean baseline.

    Returns:
        (passed: bool, naive_mae: float)
    """
    naive = float(np.mean(y_true))
    naive_mae = float(np.mean(np.abs(y_true - naive)))
    passed = (test_metrics["MAE"] + 1e-9 < naive_mae) and (test_metrics["R2"] > 0)
    return passed, naive_mae
