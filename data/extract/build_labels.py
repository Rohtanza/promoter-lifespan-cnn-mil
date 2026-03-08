#!/usr/bin/env python3
"""
build_labels.py — Create per-promoter lifespan label vector.

Reads the promoter index (from merge_promoters.py) and the species
shortlist CSV to produce ``labels.npy`` — a float32 vector of length N
where each promoter is assigned its species' maximum lifespan.

Also produces ``labels.csv`` (species-level) for use by the baselines.

Usage:
    python build_labels.py \
        --index ./data/processed/promoters/promoter_index.tsv \
        --species-csv ./species_list.csv \
        --out-dir ./data/processed
"""
import argparse
import pathlib
import warnings

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(
        description="Build per-promoter lifespan labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=pathlib.Path,
                    default=pathlib.Path("data/processed/promoters/promoter_index.tsv"),
                    help="Promoter index TSV from merge_promoters.py")
    ap.add_argument("--species-csv", type=pathlib.Path,
                    default=pathlib.Path("species_list.csv"),
                    help="Species shortlist CSV with max_lifespan_years column")
    ap.add_argument("--out-dir", type=pathlib.Path,
                    default=pathlib.Path("data/processed"),
                    help="Output directory for labels.npy and labels.csv")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load species metadata ──────────────────────────────────────
    meta_df = pd.read_csv(args.species_csv)
    meta_df["max_lifespan_years"] = pd.to_numeric(
        meta_df["max_lifespan_years"], errors="coerce")
    life_lookup = dict(zip(meta_df["assembly_accession"],
                           meta_df["max_lifespan_years"]))

    # ── 2. Build per-promoter label vector ────────────────────────────
    idx_df = pd.read_csv(args.index, sep="\t")
    total_promoters = int(idx_df["row_end"].iloc[-1])
    labels = np.empty(total_promoters, dtype=np.float32)

    species_rows = []
    for _, row in idx_df.iterrows():
        acc  = row["assembly"]
        life = life_lookup.get(acc, np.nan)
        if np.isnan(life):
            warnings.warn(f"{acc}: lifespan missing — filled with NaN")
        labels[row["row_start"]:row["row_end"]] = life

        # Also build species-level CSV
        species_name = meta_df.loc[
            meta_df["assembly_accession"] == acc, "species_name"
        ]
        sp = species_name.iloc[0] if len(species_name) > 0 else acc
        species_rows.append({
            "species": sp,
            "assembly": acc,
            "lifespan_years": life,
        })

    # ── 3. Save per-promoter labels (.npy) ────────────────────────────
    label_npy = out_dir / "labels.npy"
    np.save(label_npy, labels)
    n_valid = int(np.isfinite(labels).sum())
    print(f"✓ Per-promoter labels → {label_npy}  shape={labels.shape}  "
          f"({n_valid:,} valid, {total_promoters - n_valid:,} NaN)")

    # ── 4. Save species-level labels (.csv) ───────────────────────────
    label_csv = out_dir / "labels.csv"
    sp_df = pd.DataFrame(species_rows).drop_duplicates(subset=["species"])
    sp_df.to_csv(label_csv, index=False)
    print(f"✓ Species-level labels → {label_csv}  ({len(sp_df)} species)")


if __name__ == "__main__":
    main()
