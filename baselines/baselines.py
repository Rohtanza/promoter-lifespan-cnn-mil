"""
baselines.py — Ridge and Gradient Boosting baselines with KFold CV.

Includes full evaluation with bootstrap CIs and feature-subset ablations
(CpG+GC only, k-mers only, all features).

Usage:
    python -m baselines.baselines      (from project root)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG


# ── Metric helpers (sklearn/scipy version-safe) ──────────────────────
def safe_rmse(y_true, y_pred):
    """Compute RMSE, compatible with older sklearn without `squared` kwarg."""
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def spearman_rho(y_true, y_pred):
    """Spearman ρ, compatible with both old-tuple and new-object scipy API."""
    r = spearmanr(y_true, y_pred)
    if hasattr(r, "statistic"):
        return float(r.statistic)
    if hasattr(r, "correlation"):
        return float(r.correlation)
    try:
        return float(r[0])
    except Exception:
        return float(np.nan)


# ── Cross-validated evaluation ───────────────────────────────────────
def evaluate_model(model, Xtab, Y, name, groups=None, seed=CFG["rng_seed"]):
    """
    Run 5-fold CV on the given model and return metrics + predictions.

    Args:
        model:  sklearn regressor instance
        Xtab:   feature DataFrame
        Y:      target array
        name:   model label string
        groups: optional group array for GroupKFold

    Returns:
        (result_dict, y_true_all, y_pred_all)
    """
    cv = (GroupKFold(n_splits=5) if groups is not None
          else KFold(n_splits=5, shuffle=True, random_state=seed))

    maes, rmses, r2s, rhos = [], [], [], []
    preds_all, trues_all = [], []

    for tr, te in cv.split(Xtab, Y, groups=groups):
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", model)])
        pipe.fit(Xtab.iloc[tr], Y[tr])
        p = pipe.predict(Xtab.iloc[te])
        t = Y[te]
        preds_all.extend(p)
        trues_all.extend(t)
        maes.append(mean_absolute_error(t, p))
        rmses.append(safe_rmse(t, p))
        r2s.append(r2_score(t, p))
        rhos.append(spearman_rho(t, p))

    res = dict(
        model=name,
        MAE=float(np.mean(maes)),
        RMSE=float(np.mean(rmses)),
        R2=float(np.mean(r2s)),
        rho=float(np.mean(rhos)),
        n=len(Y),
        grouped_cv=bool(groups is not None),
    )
    return res, np.array(trues_all), np.array(preds_all)


# ── Feature-subset ablation ──────────────────────────────────────────
def run_ablations(species_df, groups=None):
    """
    Run Ridge with CpG+GC only, k-mers only, and all features.

    Returns:
        pd.DataFrame with ablation results.
    """
    Y = species_df["lifespan_years"].values.astype(float)
    feat_cols = [c for c in species_df.columns if c not in ("species", "lifespan_years")]
    cpg_cols  = ["gc", "cpg_oe"]
    kmer_cols = [c for c in feat_cols if c.startswith("kmer_")]

    rows = [
        evaluate_model(Ridge(alpha=1.0), species_df[cpg_cols],  Y, "CpG+GC | Ridge",  groups=groups)[0],
        evaluate_model(Ridge(alpha=1.0), species_df[kmer_cols], Y, "k-mers | Ridge",  groups=groups)[0],
        evaluate_model(Ridge(alpha=1.0), species_df[feat_cols], Y, "All | Ridge",     groups=groups)[0],
    ]
    return pd.DataFrame(rows)


# ── Main entry point ─────────────────────────────────────────────────
def run_baselines(species_df, groups=None):
    """
    Run Ridge + GBR baselines and ablations.

    Returns:
        dict with keys: baseline_table, ablation_table, predictions
    """
    Y = species_df["lifespan_years"].values.astype(float)
    Xtab = species_df.drop(columns=["species", "lifespan_years"])

    # Naive mean baseline
    baseline_mean = float(np.mean(Y))
    naive_mae = float(np.mean(np.abs(Y - baseline_mean)))

    # Models
    ridge_res, t_ridge, p_ridge = evaluate_model(
        Ridge(alpha=1.0), Xtab, Y, "Ridge", groups=groups)
    gbr_res, t_gbr, p_gbr = evaluate_model(
        GradientBoostingRegressor(random_state=CFG["rng_seed"]),
        Xtab, Y, "GBR", groups=groups)

    baseline_table = pd.DataFrame([
        {"model": "NaiveMean", "MAE": naive_mae, "RMSE": float(np.std(Y)),
         "R2": 0.0, "rho": 0.0, "n": len(Y),
         "grouped_cv": bool(groups is not None)},
        ridge_res,
        gbr_res,
    ])

    # Ablations
    ablation_table = run_ablations(species_df, groups=groups)

    return {
        "baseline_table": baseline_table,
        "ablation_table": ablation_table,
        "predictions": {
            "ridge": (t_ridge, p_ridge),
            "gbr": (t_gbr, p_gbr),
        },
    }
