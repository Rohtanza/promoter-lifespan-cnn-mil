"""
feature_extraction.py — Compute CpG O:E, GC content, and 4-mer features.

Reads one-hot promoter arrays (shape [N, 4, 1000]) and a promoter index
to produce a species-level feature matrix.

Functions:
    promoter_features(one_hot)    → per-promoter feature vector [2 + 4^k]
    species_feature_matrix(...)   → DataFrame w/ species × features
"""
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG, DATA_DIR

BASES = "ACGT"
K = CFG["kmer_k"]
KMERS = ["".join(p) for p in itertools.product(BASES, repeat=K)]
F_DIM = 2 + (4 ** K)  # gc + cpg_oe + 256 4-mers


def promoter_features(one_hot: np.ndarray) -> np.ndarray:
    """
    Compute feature vector for a single promoter (4×L one-hot matrix).

    Returns:
        np.ndarray of shape [F_DIM] = [gc, cpg_oe, kmer_AAAA, ..., kmer_TTTT]
    """
    L = one_hot.shape[1]
    a, c, g, t = one_hot.sum(1)
    gc = (g + c) / L

    # CpG observed / expected
    cpg_obs = (one_hot[1] * np.roll(one_hot[2], -1)).sum()
    cpg_exp = (c / L) * (g / L) * L if L else 1
    cpg_oe = float(cpg_obs / cpg_exp) if cpg_exp else 0.0

    # k-mer frequencies
    seq = "".join(BASES[i] for i in one_hot.argmax(0))
    km = Counter(seq[i:i + K] for i in range(L - K + 1))
    kvec = np.array([km.get(k, 0) / (L - K + 1) for k in KMERS], dtype=np.float32)

    return np.concatenate(([gc, cpg_oe], kvec)).astype(np.float32)


def build_or_load_cache(X: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
    """
    Compute per-promoter features with disk caching via memmap.

    Args:
        X: one-hot promoter array of shape [N, 4, 1000]
        cache_path: optional path for the memmap cache file

    Returns:
        np.ndarray of shape [N, F_DIM]
    """
    if cache_path is None:
        cache_path = DATA_DIR / f"prom_feature_cache_k{K}.memmap"

    if cache_path.exists():
        try:
            return np.memmap(cache_path, mode="r", dtype=np.float32,
                             shape=(len(X), F_DIM))
        except Exception:
            cache_path.unlink(missing_ok=True)

    fmat = np.memmap(cache_path, mode="w+", dtype=np.float32,
                     shape=(len(X), F_DIM))
    for i in tqdm(range(len(X)), desc="Computing features"):
        fmat[i] = promoter_features(X[i])
    del fmat
    return np.memmap(cache_path, mode="r", dtype=np.float32,
                     shape=(len(X), F_DIM))


def species_feature_matrix(meta: pd.DataFrame, fmat: np.ndarray) -> pd.DataFrame:
    """
    Aggregate per-promoter features to species-level means.

    Args:
        meta: DataFrame with columns [species, row_start, row_end, lifespan_years]
        fmat: per-promoter feature matrix [N, F_DIM]

    Returns:
        DataFrame with columns: [species, gc, cpg_oe, kmer_*, lifespan_years]
    """
    rows = []
    for _, r in meta.iterrows():
        sl = slice(int(r.row_start), int(r.row_end))
        agg = fmat[sl].mean(0)
        rows.append((r["species"], *agg, r["lifespan_years"]))
    cols = ["species", "gc", "cpg_oe"] + [f"kmer_{k}" for k in KMERS] + ["lifespan_years"]
    return pd.DataFrame(rows, columns=cols)
