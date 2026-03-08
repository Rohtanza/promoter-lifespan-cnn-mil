#!/usr/bin/env python3
"""
Step 1 — Build species shortlist.

Intersect NCBI RefSeq mammalian assemblies with AnAge longevity data
to produce ``species_shortlist.csv``.

Usage:
    python step1_build_shortlist.py \
        --ncbi ../../data/raw/ncbi_dataset.tsv \
        --anage ../../data/raw/anage_data.txt \
        --out species_shortlist.csv
"""
import argparse
import re

import pandas as pd


def normalise(name: str) -> str:
    """Normalise taxon name to 'genus species' (lower-case)."""
    if pd.isna(name):
        return ""
    name = re.split(r"[,(]", name)[0]
    tokens = re.sub(r"\s+", " ", name.strip()).split()[:2]
    return " ".join(tokens).lower() if len(tokens) == 2 else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ncbi", type=str, default="../../data/raw/ncbi_dataset.tsv",
                        help="Path to NCBI RefSeq assembly table (TSV)")
    parser.add_argument("--anage", type=str, default="../../data/raw/anage_data.txt",
                        help="Path to AnAge full dataset (tab-separated)")
    parser.add_argument("--out", type=str, default="species_shortlist.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    # ── 1. Load NCBI table ────────────────────────────────────────────
    ncbi = pd.read_csv(args.ncbi, sep="\t", dtype=str)

    name_col = next(c for c in ncbi.columns
                    if c.lower().startswith(("scientific name", "organism")))
    try:
        acc_col = next(c for c in ncbi.columns
                       if "refseq" in c.lower() and "accession" in c.lower())
    except StopIteration:
        acc_col = next(c for c in ncbi.columns if "assembly accession" in c.lower())
    level_col = next(c for c in ncbi.columns if "assembly level" in c.lower())

    ncbi["species_name"] = ncbi[name_col].apply(normalise)
    ncbi_subset = ncbi[["species_name", acc_col, level_col]].copy()
    ncbi_subset.columns = ["species_name", "assembly_accession", "assembly_level"]

    # ── 2. Load AnAge table ───────────────────────────────────────────
    anage = pd.read_csv(args.anage, sep="\t", dtype=str, na_values=["", "NA"])
    anage["species_name"] = (
        anage["Genus"].str.cat(anage["Species"], sep=" ").apply(normalise)
    )
    anage_subset = anage[["species_name", "Maximum longevity (yrs)"]].copy()
    anage_subset.columns = ["species_name", "max_lifespan_years"]

    # ── 3. Inner join ─────────────────────────────────────────────────
    shortlist = ncbi_subset.merge(anage_subset, on="species_name", how="inner")
    shortlist.to_csv(args.out, index=False)

    # ── 4. Diagnostics ────────────────────────────────────────────────
    print(f"\nTotal species after intersect: {shortlist.shape[0]}")
    print(shortlist.head(10).to_string(index=False))
    print(f"\nRows in NCBI table : {len(ncbi_subset)}")
    print(f"Rows in AnAge table: {len(anage_subset)}")
    common = set(ncbi_subset["species_name"]) & set(anage_subset["species_name"])
    print(f"Raw intersection size: {len(common)}")


if __name__ == "__main__":
    main()
