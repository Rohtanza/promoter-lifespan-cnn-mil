#!/usr/bin/env python3
"""
extract_promoters.py — Download genomes and extract 1 kb promoter sequences.

For each species in the shortlist, this script:
  1. Downloads the genome + GFF3 via NCBI datasets CLI.
  2. Parses gene features from GFF3, extracts 1 kb upstream of each TSS.
  3. One-hot encodes the promoter sequences and saves per-species .npy files.
  4. Deletes the genome files immediately to conserve disk space.

Usage:
    python extract_promoters.py --root ./project_root

Expects ``species_shortlist_oneasm.csv`` in the project root (or --root).
"""
from __future__ import annotations

import argparse
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import List, Tuple

import numpy as np
import pandas as pd
from Bio import SeqIO
from rich.console import Console
from tqdm.auto import tqdm

# ── Configuration ─────────────────────────────────────────────────────
PROMLEN      = 1_000                # promoter window (bp upstream of TSS)
GFF_FEATURES = {"gene", "mRNA"}     # GFF3 feature types considered genes
N_THRESH     = 0.50                 # drop promoters with >50% Ns
DATASETS_URL = ("https://ftp.ncbi.nlm.nih.gov/pub/datasets/"
                "command-line/v2/linux-amd64/datasets")

DNA2IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
console = Console(highlight=False)


# ── Utilities ─────────────────────────────────────────────────────────
def one_hot(seq: str, L: int = PROMLEN) -> np.ndarray:
    """Return 4×L uint8 one-hot; columns with unknown bases are all-zero."""
    mat = np.zeros((4, L), np.uint8)
    for i, nt in enumerate(seq.upper()[:L]):
        j = DNA2IDX.get(nt)
        if j is not None:
            mat[j, i] = 1
    return mat


def safe_run(cmd: List[str]) -> bool:
    """Run subprocess; return True on success."""
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Command failed:[/] {' '.join(cmd)}")
        console.print(e.stderr.decode()[:400])
        return False


def ensure_datasets_cli(bin_path: pathlib.Path) -> None:
    """Download NCBI datasets CLI if not already present."""
    if bin_path.exists():
        return
    console.print("• Downloading NCBI datasets CLI …")
    if not safe_run(["curl", "-sSL", "-o", str(bin_path), DATASETS_URL]):
        sys.exit("Failed to fetch datasets binary.")
    bin_path.chmod(0o755)
    console.print("[green]datasets CLI ready[/]")


def download_assembly(datasets_bin: pathlib.Path,
                      acc: str, zip_path: pathlib.Path) -> bool:
    """Download a single genome assembly."""
    return safe_run([str(datasets_bin), "download", "genome", "accession", acc,
                     "--include", "genome,gff3",
                     "--filename", str(zip_path)])


def extract_promoters(acc: str, workdir: pathlib.Path,
                      out_dir: pathlib.Path) -> Tuple[int, int]:
    """Extract promoters from a downloaded genome.  Returns (#kept, #total)."""
    gff = next(workdir.rglob("*.gff*"), None)
    fna = next(workdir.rglob("*.fna*"), None)
    if not (gff and fna):
        raise FileNotFoundError("missing .gff or .fna in extracted archive")

    genome = {rec.id.split()[0]: rec.seq.upper()
              for rec in SeqIO.parse(str(fna), "fasta")}

    fa_out  = out_dir / f"{acc}_promoters.fa"
    bed_out = out_dir / f"{acc}_promoters.bed"
    npy_out = out_dir / f"{acc}_promoters.npy"
    if npy_out.exists():
        return 0, 0  # already processed

    kept, total, mats = 0, 0, []
    with open(fa_out, "w") as fa, open(bed_out, "w") as bed, open(gff) as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            parts = ln.rstrip().split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feat, start, end, _, strand, _, attrs = parts
            if feat not in GFF_FEATURES:
                continue
            start, end = int(start), int(end)
            total += 1
            tss = start if strand == "+" else end

            if strand == "+":
                p0, p1 = max(0, tss - PROMLEN), tss
            else:
                p0, p1 = tss, min(len(genome.get(chrom, "")), tss + PROMLEN)

            if chrom not in genome:
                continue
            seq = genome[chrom][p0:p1]
            if strand == "-":
                seq = seq.reverse_complement()
            mat = one_hot(str(seq))
            if 1 - mat.sum() / PROMLEN > N_THRESH:
                continue

            gid_m = re.search(r"ID=([^;]+)", attrs)
            gid = gid_m.group(1) if gid_m else f"{chrom}:{tss}"
            fa.write(f">{gid}|{chrom}:{p0+1}-{p1}({strand})\n{seq}\n")
            bed.write(f"{chrom}\t{p0}\t{p1}\t{gid}\t0\t{strand}\n")
            mats.append(mat)
            kept += 1

    if kept:
        np.save(npy_out, np.stack(mats))
    else:
        fa_out.unlink(missing_ok=True)
        bed_out.unlink(missing_ok=True)

    return kept, total


# ── Main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Download genomes and extract 1 kb promoter sequences.")
    ap.add_argument("--root", type=pathlib.Path, default=".",
                    help="Project root directory (default: current dir)")
    ap.add_argument("--species-csv", type=str, default=None,
                    help="Species CSV path (default: <root>/species_list.csv)")
    args = ap.parse_args()

    ROOT       = args.root.expanduser().resolve()
    GENOME_CACHE = ROOT / "data" / "genomes"
    PROM_DIR   = ROOT / "data" / "promoters"
    species_csv = pathlib.Path(args.species_csv) if args.species_csv else ROOT / "species_list.csv"
    datasets_bin = ROOT / "data" / "datasets"

    for d in [GENOME_CACHE, PROM_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(filename=str(ROOT / "promoter_dl.log"),
                        level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")
    console.print(f"[bold]Promoter extraction started[/]  root = {ROOT}")

    ensure_datasets_cli(datasets_bin)

    if not species_csv.exists():
        sys.exit(f"Missing {species_csv} — run the shortlist pipeline first.")
    df = pd.read_csv(species_csv)
    console.print(f"Species to process: [green]{len(df)}[/]")

    for _, row in tqdm(df.iterrows(), total=len(df), unit="species"):
        acc = row["assembly_accession"]
        npy_out = PROM_DIR / f"{acc}_promoters.npy"
        if npy_out.exists():
            console.print(f"[yellow]Skip[/] {acc} (already extracted)")
            continue

        zip_path = GENOME_CACHE / f"{acc}.zip"
        tmp_dir = pathlib.Path(tempfile.mkdtemp(dir=str(GENOME_CACHE)))
        try:
            if not download_assembly(datasets_bin, acc, zip_path):
                logging.error("Download failed %s", acc)
                continue
            shutil.unpack_archive(zip_path, tmp_dir)
            kept, total = extract_promoters(acc, tmp_dir, PROM_DIR)
            console.print(f"[green]✓[/] {acc}: kept {kept}/{total} promoters")
            logging.info("DONE %s  kept=%d total=%d", acc, kept, total)
        except Exception as e:
            console.print(f"[red]ERROR[/] {acc}: {e}")
            logging.exception("FAILED %s", acc)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            zip_path.unlink(missing_ok=True)

    console.print("[bold green]All assemblies processed.[/]")


if __name__ == "__main__":
    main()
