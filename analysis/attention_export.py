"""
attention_export.py — Export top-N attention-weighted promoters per species.
"""
import numpy as np
import pandas as pd
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import CFG


def export_top_attention(model, dl_test, X, species_rows, device="cpu",
                         top_n=10, bag_size=CFG["bag_size"]):
    """
    For each test species, extract the top-N promoters by attention weight.

    Returns:
        pd.DataFrame with columns [species, rank, global_row, weight]
    """
    model.eval()
    attn_rows = []

    with torch.no_grad():
        for bag, y, s in dl_test:
            s = s[0]
            a, b = [(a, b) for ss, a, b in species_rows if ss == s][0]
            rows = np.arange(a, b)
            if len(rows) > bag_size:
                rows = np.random.choice(rows, bag_size, replace=False)
            bag_tensor = torch.tensor(X[rows], dtype=torch.float32).to(device)
            _, _, weights = model(bag_tensor)
            w = weights.detach().cpu().numpy()
            top_idx = np.argsort(-w)[:min(top_n, len(w))]
            for rank, i_local in enumerate(top_idx, 1):
                attn_rows.append({
                    "species": s,
                    "rank": rank,
                    "global_row": int(rows[i_local]),
                    "weight": float(w[i_local]),
                })

    return pd.DataFrame(attn_rows).sort_values(["species", "rank"])
