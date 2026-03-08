#!/usr/bin/env python3
"""
merge_promoters.py — Concatenate per-species promoter .npy files.

After running extract_promoters.py, each species has its own
``{accession}_promoters.npy`` file.  This script:

  1. Optionally filters out promoters with >50% Ns.
  2. Concatenates all per-species arrays into a single
     ``all_promoters.npy`` of shape [N, 4, 1000].
  3. Writes ``promoter_index.tsv`` mapping each species/assembly
     to its row range in the concatenated array.

Usage:
    python merge_promoters.py \
        --promoter-dir ./data/promoters \
        --out-dir ./data/processed/promoters \
        --filter-threshold 0.50
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser(
        description="Concatenate per-species promoter .npy files.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--promoter-dir", type=pathlib.Path,
                    default=pathlib.Path("data/promoters"),
                    help="Directory containing per-species *_promoters.npy files")
    ap.add_argument("--out-dir", type=pathlib.Path,
                    default=pathlib.Path("data/processed/promoters"),
                    help="Output directory for merged array + index")
    ap.add_argument("--filter-threshold", type=float, default=0.50,
                    help="Drop promoters with more than this fraction of Ns "
                         "(0.0 = keep all, 0.50 = drop >50%% Ns)")
    ap.add_argument("--no-filter", action="store_true",
                    help="Skip the N-filtering step entirely")
    args = ap.parse_args()

    prom_dir = args.promoter_dir.resolve()
    out_dir  = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(prom_dir.glob("*_promoters.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No *_promoters.npy files found in {prom_dir}")
    print(f"Found {len(npy_files)} per-species .npy files in {prom_dir}")

    # ── 1. Optional filtering ────────────────────────────────────────
    if not args.no_filter:
        thresh = args.filter_threshold
        print(f"\nFiltering: dropping promoters with >{thresh*100:.0f}% Ns")
        for npy in tqdm(npy_files, desc="Filtering"):
            arr = np.load(npy)
            # Fraction of defined bases per promoter
            defined_frac = arr.sum(axis=1).sum(axis=1) / arr.shape[2]
            keep = defined_frac >= (1 - thresh)
            filtered_path = npy.with_suffix(".filtered.npy")
            np.save(filtered_path, arr[keep])
            print(f"  {npy.name}: kept {keep.sum():,}/{len(keep):,} promoters")

    # ── 2. Concatenate ───────────────────────────────────────────────
    print("\nConcatenating into single array...")
    arrays = []
    meta_rows = []
    offset = 0

    for npy in tqdm(sorted(prom_dir.glob("*_promoters.npy")), desc="Merging"):
        acc = npy.stem.replace("_promoters", "")

        # Prefer filtered version if it exists
        filtered = npy.with_suffix(".filtered.npy")
        use_npy = filtered if filtered.exists() and not args.no_filter else npy

        arr = np.load(use_npy, mmap_mode="r")
        arrays.append(arr)
        n = arr.shape[0]

        meta_rows.append({
            "assembly":    acc,
            "source_npy":  use_npy.name,
            "n_promoters": n,
            "row_start":   offset,
            "row_end":     offset + n,
        })
        offset += n

    # Save concatenated array
    big = np.concatenate(arrays, axis=0)
    feat_file = out_dir / "all_promoters.npy"
    np.save(feat_file, big)
    print(f"\n✓ Promoter array saved → {feat_file}  shape={big.shape}")

    # Save index TSV
    idx_tsv = out_dir / "promoter_index.tsv"
    pd.DataFrame(meta_rows).to_csv(idx_tsv, sep="\t", index=False)
    print(f"✓ Index written      → {idx_tsv}")

    return feat_file, idx_tsv


if __name__ == "__main__":
    main()
