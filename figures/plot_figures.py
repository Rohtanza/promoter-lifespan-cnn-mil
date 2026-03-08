"""
plot_figures.py — Publication-grade figures for the paper.

Generates:
    - EDA overview (lifespan distribution, promoters/species, GC%)
    - Baselines pred-vs-true scatter
    - MIL pred-vs-true scatter
    - MIL residual plots (histogram + scatter)
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import REPORTS_DIR


sns.set_context("talk")


def plot_eda_overview(meta, X, save_dir=REPORTS_DIR):
    """EDA: lifespan distribution, promoters per species, GC% subset."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(meta["lifespan_years"], bins=15, edgecolor="black")
    axes[0].set_title("Species lifespan (years)")
    axes[0].set_xlabel("years")
    axes[0].set_ylabel("count")

    axes[1].hist(meta["row_end"] - meta["row_start"], bins=15, edgecolor="black")
    axes[1].set_title("Promoters per species")
    axes[1].set_xlabel("promoters")

    idx = np.random.choice(len(X), size=min(2000, len(X)), replace=False)
    gc = (X[idx, 1].sum(1) + X[idx, 2].sum(1)) / 1000.0
    axes[2].hist(gc, bins=15, edgecolor="black")
    axes[2].set_title("GC% (subset)")
    axes[2].set_xlabel("fraction")

    plt.tight_layout()
    path = save_dir / "eda_overview.png"
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def plot_baselines_pred_vs_true(t_ridge, p_ridge, t_gbr, p_gbr, Y,
                                 save_dir=REPORTS_DIR):
    """Scatter plot of baseline predictions vs true lifespan."""
    plt.figure(figsize=(6, 6))
    plt.scatter(t_ridge, p_ridge, alpha=0.6, label="Ridge")
    plt.scatter(t_gbr, p_gbr, alpha=0.6, label="GBR")
    mn = min(Y.min(), p_ridge.min(), p_gbr.min())
    mx = max(Y.max(), p_ridge.max(), p_gbr.max())
    plt.plot([mn, mx], [mn, mx], "k--", lw=1)
    plt.xlabel("True lifespan (years)")
    plt.ylabel("Predicted")
    plt.title("Baselines — Pred vs True")
    plt.legend()
    plt.tight_layout()
    path = save_dir / "baselines_pred_vs_true.png"
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def plot_mil_pred_vs_true(y_true, y_pred, mae, r2, save_dir=REPORTS_DIR):
    """Scatter plot of MIL predictions vs true lifespan."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    mn = float(min(y_true.min(), y_pred.min()))
    mx = float(max(y_true.max(), y_pred.max()))
    plt.plot([mn, mx], [mn, mx], "k--", lw=1)
    plt.xlabel("True lifespan (years)")
    plt.ylabel("Predicted")
    plt.title(f"MIL — Pred vs True (MAE={mae:.2f}, R²={r2:.2f})")
    plt.tight_layout()
    path = save_dir / "mil_pred_vs_true.png"
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def plot_mil_residuals(y_true, y_pred, save_dir=REPORTS_DIR):
    """Residual histogram and residual-vs-predicted scatter."""
    resid = y_true - y_pred
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(resid, kde=True, ax=ax[0])
    ax[0].set_title("Residuals")
    sns.scatterplot(x=y_pred, y=resid, ax=ax[1])
    ax[1].axhline(0, color="k", ls="--", lw=1)
    ax[1].set_xlabel("Predicted")
    ax[1].set_ylabel("Residual")
    plt.tight_layout()
    path = save_dir / "mil_residuals.png"
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")
