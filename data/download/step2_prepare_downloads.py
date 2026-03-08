#!/usr/bin/env python3
"""
Step 2 — Prepare download list.

Clean the species shortlist (drop missing lifespans) and select one
best assembly per species, preferring Complete Genome > Chromosome >
Scaffold > Contig.

Usage:
    python step2_prepare_downloads.py \
        --input species_shortlist.csv \
        --clean species_shortlist_clean.csv \
        --oneasm species_shortlist_oneasm.csv
"""
import argparse

import pandas as pd


ASSEMBLY_RANK = {
    "Complete Genome": 0,
    "Chromosome":      1,
    "Scaffold":        2,
    "Contig":          3,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=str, default="species_shortlist.csv",
                        help="Input shortlist CSV (from step 1)")
    parser.add_argument("--clean", type=str, default="species_shortlist_clean.csv",
                        help="Output: shortlist with NaN lifespans removed")
    parser.add_argument("--oneasm", type=str, default="species_shortlist_oneasm.csv",
                        help="Output: one best assembly per species")
    args = parser.parse_args()

    short = pd.read_csv(args.input)

    # Drop rows without lifespan
    clean = short.dropna(subset=["max_lifespan_years"])
    removed = len(short) - len(clean)
    print(f"Removed {removed} species without lifespan; {len(clean)} remain.")
    clean.to_csv(args.clean, index=False)

    # Pick best assembly per species
    clean["rank"] = clean["assembly_level"].map(
        lambda x: ASSEMBLY_RANK.get(x, 4))
    oneasm = (clean
              .sort_values(["rank", "assembly_accession"])
              .drop_duplicates("species_name", keep="first")
              .drop(columns="rank"))
    oneasm.to_csv(args.oneasm, index=False)

    print(f"\nPreview of {args.oneasm}:")
    print(oneasm.head(10).to_string(index=False))
    print(f"\nFinal species count: {len(oneasm)}")


if __name__ == "__main__":
    main()
