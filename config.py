"""
config.py — Central configuration for the promoter-lifespan pipeline.

All paths are relative to the project root.
All hyperparameters and random seeds are defined here for reproducibility.
"""
import random
from pathlib import Path

import numpy as np
import torch

# ── Paths (relative to project root) ──────────────────────────────────
ROOT = Path(__file__).resolve().parent

DATA_DIR     = ROOT / "data" / "processed"
RAW_DIR      = ROOT / "data" / "raw"
REPORTS_DIR  = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts"

for _d in [DATA_DIR, RAW_DIR, REPORTS_DIR, ARTIFACTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────
CFG = dict(
    rng_seed        = 42,
    kmer_k          = 4,
    bag_size         = 256,
    epochs          = 15,
    batch_size      = 1,
    lr              = 5e-4,
    patience        = 4,
    atten_dim       = 64,
    conv_filters    = 64,
    conv_kernel     = 9,
    val_split       = 0.15,
    test_split      = 0.15,
    n_boot          = 1000,
    demo_species    = 30,
    demo_promoters  = 400,
    use_gpu         = torch.cuda.is_available(),
)


# ── Reproducibility ──────────────────────────────────────────────────
def seed_everything(seed: int = CFG["rng_seed"]):
    """Pin all random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
