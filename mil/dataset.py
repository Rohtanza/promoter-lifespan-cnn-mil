"""
dataset.py — Data ingestion, species-level splits, and MIL bag Dataset.

Handles:
    - Loading promoter arrays (.npy) and promoter_index.tsv
    - Robust label loading (CSV or NPY, multiple formats)
    - PII scanning for text columns
    - Optional clade-aware splitting via taxonomy.csv
    - PyTorch Dataset for species-level bags
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG, DATA_DIR


# ── PII scanning ─────────────────────────────────────────────────────
def pii_scan_text(s: str) -> bool:
    """Check if a string contains email-like or phone-like patterns."""
    patterns = [
        r"[A-Za-z0-9\._%+-]+@[A-Za-z0-9\.-]+\.[A-Za-z]{2,}",
        r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
    ]
    try:
        return any(re.search(p, s) for p in patterns)
    except Exception:
        return False


# ── Label loading ────────────────────────────────────────────────────
def load_labels(path: Path, meta: pd.DataFrame, n_promoters: int) -> pd.DataFrame:
    """
    Load species lifespan labels from CSV or NPY.

    Returns DataFrame with columns [species, lifespan_years].
    Supports multiple formats: CSV, 1-D NPY, pickled dict/DataFrame, etc.
    """
    def finalize(df):
        if "species" not in df.columns or "lifespan_years" not in df.columns:
            raise ValueError("Labels must have 'species' and 'lifespan_years' columns.")
        df["species"] = df["species"].astype(str).str.strip()
        df["lifespan_years"] = pd.to_numeric(df["lifespan_years"], errors="coerce")
        return df.dropna(subset=["lifespan_years"]).drop_duplicates(subset=["species"])

    # CSV
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        cols = {c.lower(): c for c in df.columns}
        sp_key = cols.get("species") or cols.get("species_name") or cols.get("taxon")
        life_key = next(
            (cols[k] for k in ("lifespan_years", "lifespan", "max_lifespan",
                                "maximum_lifespan", "mlsp", "max_lifespan_years")
             if k in cols), None)
        if not sp_key or not life_key:
            raise ValueError(f"Labels CSV needs species + lifespan columns. Found: {list(df.columns)}")
        return finalize(df.rename(columns={sp_key: "species", life_key: "lifespan_years"})[
            ["species", "lifespan_years"]])

    # NPY
    if path.suffix.lower() != ".npy":
        raise ValueError(f"Unsupported labels format: {path.suffix}")

    arr = np.load(path, allow_pickle=True)
    n_species = meta["species"].nunique()

    # 1-D numeric vector
    if isinstance(arr, np.ndarray) and arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
        if len(arr) == n_species:
            sp_order = meta.drop_duplicates("species", keep="first")["species"].tolist()
            return finalize(pd.DataFrame({"species": sp_order, "lifespan_years": arr}))
        if len(arr) == n_promoters:
            rows = []
            for _, r in meta.iterrows():
                vals = arr[int(r.row_start):int(r.row_end)].astype(float)
                rows.append((r.species, float(np.nanmedian(vals))))
            return finalize(pd.DataFrame(rows, columns=["species", "lifespan_years"]))
        raise ValueError(f"Labels length {len(arr)} ≠ n_species {n_species} or n_promoters {n_promoters}")

    # Pickled object
    if isinstance(arr, np.ndarray) and arr.shape == ():
        obj = arr.item()
        if isinstance(obj, pd.DataFrame):
            lc = {c.lower(): c for c in obj.columns}
            renames = {}
            for alt in ("species_name", "taxon", "name"):
                if alt in lc and "species" not in lc:
                    renames[lc[alt]] = "species"
            for lk in ("lifespan_years", "lifespan", "max_lifespan", "maximum_lifespan", "mlsp"):
                if lk in lc:
                    renames[lc[lk]] = "lifespan_years"
            return finalize(obj.rename(columns=renames))
        if isinstance(obj, dict) and "species" in obj:
            life_key = next((k for k in ("lifespan_years", "lifespan", "max_lifespan") if k in obj), None)
            if life_key:
                return finalize(pd.DataFrame({"species": obj["species"], "lifespan_years": obj[life_key]}))

    raise ValueError("Unrecognized labels format.")


# ── Ingestion ────────────────────────────────────────────────────────
def ingest(promoters_npy: Path | None = None,
           index_tsv: Path | None = None,
           labels_path: Path | None = None,
           taxonomy_path: Path | None = None):
    """
    Load promoter data, metadata, and labels.

    Falls back to demo mode (synthetic data) if files are not found.

    Returns:
        (X, meta, labels, taxonomy, mode)
    """
    # Default paths
    prom_dir = DATA_DIR / "promoters"
    if promoters_npy is None:
        promoters_npy = prom_dir / "all_promoters.npy"
    if index_tsv is None:
        index_tsv = prom_dir / "promoter_index.tsv"
    if labels_path is None:
        labels_path = DATA_DIR / "labels.csv"

    demo = not (promoters_npy.exists() and index_tsv.exists() and labels_path.exists())

    if demo:
        print("[DEMO MODE] Data files not found — generating synthetic data.")
        S, P, L = CFG["demo_species"], CFG["demo_promoters"], 1000
        rng = np.random.default_rng(CFG["rng_seed"])
        X = np.zeros((S * P, 4, L), dtype=np.float32)
        cpg_bias = rng.uniform(0, 1, size=S)
        lifespans = []
        for si in range(S):
            for pi in range(P):
                idx = si * P + pi
                seq = rng.integers(0, 4, size=L)
                for j in range(L - 1):
                    if rng.random() < 0.02 * cpg_bias[si]:
                        seq[j], seq[j + 1] = 1, 2  # CG
                X[idx, seq, np.arange(L)] = 1.0
            lifespans.append(10 + 20 * cpg_bias[si] + rng.normal(0, 3))

        meta = pd.DataFrame({
            "row_start": np.arange(0, S * P, P),
            "row_end":   np.arange(P, (S + 1) * P, P),
            "species":   [f"sp_{i:03d}" for i in range(S)],
            "assembly":  [f"asm_{i:03d}" for i in range(S)],
        })
        labels = pd.DataFrame({"species": meta["species"],
                                "lifespan_years": lifespans})
        return X, meta, labels, None, "demo"

    # Real data
    print(f"Loading promoters: {promoters_npy}")
    print(f"Loading index:     {index_tsv}")
    print(f"Loading labels:    {labels_path}")

    X = np.load(promoters_npy, mmap_mode="r")
    meta = pd.read_csv(index_tsv, sep="\t")

    # Normalise column names
    meta_cols = {c.lower(): c for c in meta.columns}
    rename_map = {}
    for want, cands in {
        "row_start": ("row_start", "start_row", "rowstart", "start_idx", "start"),
        "row_end":   ("row_end", "end_row", "rowend", "end_idx", "end"),
        "species":   ("species", "species_name", "taxon", "name", "sp"),
        "assembly":  ("assembly", "assembly_accession", "asm", "accession"),
    }.items():
        for cand in cands:
            if cand in meta_cols:
                rename_map[meta_cols[cand]] = want
                break
    meta = meta.rename(columns=rename_map)

    for col in ("row_start", "row_end"):
        if col not in meta.columns:
            raise ValueError(f"Index TSV missing column: {col}")
    meta["row_start"] = pd.to_numeric(meta["row_start"], errors="raise").astype(int)
    meta["row_end"]   = pd.to_numeric(meta["row_end"],   errors="raise").astype(int)
    meta["species"]   = meta["species"].astype(str).str.strip()
    if "assembly" not in meta.columns:
        meta["assembly"] = "NA"

    # Load labels
    labels = load_labels(labels_path, meta, len(X))

    # PII check
    for df, name in [(labels, "labels")]:
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]):
                if df[col].astype(str).map(pii_scan_text).any():
                    raise RuntimeError(f"PII-like token found in {name}.{col}")

    # Optional taxonomy
    taxonomy = None
    if taxonomy_path and Path(taxonomy_path).exists():
        taxonomy = pd.read_csv(taxonomy_path)

    return X, meta, labels, taxonomy, "real"


# ── Species-level splits ─────────────────────────────────────────────
def make_splits(species_list, groups=None, seed=CFG["rng_seed"]):
    """
    Create train/val/test splits at the species level.

    If groups is provided, splits are clade-aware.
    Returns dict: {"train": indices, "val": indices, "test": indices}
    """
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(species_list))

    if groups is None:
        rng.shuffle(idx_all)
        n = len(idx_all)
        n_test = int(n * CFG["test_split"])
        n_val = int(n * CFG["val_split"])
        te = idx_all[:n_test]
        va = idx_all[n_test:n_test + n_val]
        tr = idx_all[n_test + n_val:]
    else:
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        n_test_groups = max(1, int(len(uniq) * CFG["test_split"] + 0.5))
        test_groups = set(uniq[:n_test_groups])
        rem = [g for g in uniq if g not in test_groups]
        n_val_groups = max(1, int(len(rem) * CFG["val_split"] /
                                  (1 - CFG["test_split"] + 1e-9) + 0.5)) if rem else 0
        val_groups = set(rem[:n_val_groups])
        te = np.array([i for i, g in enumerate(groups) if g in test_groups])
        va = np.array([i for i, g in enumerate(groups) if g in val_groups])
        tr = np.array([i for i in range(len(species_list))
                       if i not in set(te) | set(va)])

    return {"train": tr, "val": va, "test": te}


# ── PyTorch Dataset ──────────────────────────────────────────────────
class SpeciesBags(Dataset):
    """
    PyTorch Dataset yielding one bag of promoters per species.

    Each item: (bag_tensor [n, 4, 1000], lifespan_scalar, species_name)
    """

    def __init__(self, X, species_rows, lifespan_map, split_indices,
                 species_list, bag_size=CFG["bag_size"]):
        self.X = X
        self.species_rows = species_rows
        self.lifespan_map = lifespan_map
        self.indices = split_indices
        self.species_list = species_list
        self.bag_size = bag_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.species_list[self.indices[i]]
        a, b = [(a, b) for ss, a, b in self.species_rows if ss == s][0]
        rows = np.arange(a, b)
        if len(rows) > self.bag_size:
            rows = np.random.choice(rows, self.bag_size, replace=False)
        bag = torch.tensor(self.X[rows], dtype=torch.float32)
        y = torch.tensor(self.lifespan_map[s], dtype=torch.float32)
        return bag, y, s
