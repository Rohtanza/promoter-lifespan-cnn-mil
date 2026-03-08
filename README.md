# Promoter-Only Mammalian Lifespan: A CNN–MIL Exploratory Study

> **Paper:** "Promoter-Only DNA Signals Are Insufficient to Explain Mammalian
> Lifespan: An Exploratory CNN–MIL Study"
> — Accepted at **ICIT 2026**

This repository contains the complete pipeline for reproducing the results of
the paper, which investigates whether 1 kb promoter sequences alone can predict
species-level maximum lifespan across 118 mammalian species.

## Key Finding

Promoter-only DNA signals (CpG O:E, GC content, 4-mer frequencies) are
**insufficient** to explain mammalian lifespan variation. Both traditional
baselines (Ridge, Gradient Boosting) and a CNN-based Multiple Instance Learning
model fail to outperform a naïve mean predictor, yielding negative R² values.

---

## Repository Structure

```
promoter-lifespan-cnn-mil/
├── config.py                          # Central configuration (paths, hyperparams, seed)
├── species_list.csv                   # 118 mammalian species with assemblies + lifespans
├── requirements.txt                   # Python dependencies
│
├── data/
│   ├── raw/                           # Static input data
│   │   ├── ncbi_dataset.tsv           #   NCBI RefSeq mammalian assembly table
│   │   └── anage_data.txt             #   AnAge lifespan database
│   ├── download/                      # Data acquisition scripts
│   │   ├── step1_build_shortlist.py   #   NCBI × AnAge intersection
│   │   ├── step2_prepare_downloads.py #   Filter & pick best assembly/species
│   │   └── step2_fetch_genomes.sh     #   Download genomes via NCBI CLI
│   └── extract/
│       ├── extract_promoters.py       # Extract 1 kb promoters → one-hot .npy
│       ├── merge_promoters.py         # Filter + concatenate per-species .npy
│       └── build_labels.py            # Map assembly → lifespan labels
│
├── features/
│   └── feature_extraction.py          # CpG O:E, GC%, 4-mer computation
│
├── baselines/
│   └── baselines.py                   # Ridge + GBR with 5-fold CV + ablations
│
├── mil/
│   ├── model.py                       # PromEncoder + AttnPooling + MILRegressor
│   ├── dataset.py                     # Data ingestion, splits, SpeciesBags
│   └── train.py                       # Training loop with early stopping
│
├── analysis/
│   ├── evaluate.py                    # Bootstrap CIs + acceptance gate
│   ├── ablations.py                   # Pooling ablation + bag-size sensitivity
│   └── attention_export.py            # Top-N attention promoter export
│
└── figures/
    └── plot_figures.py                # All publication-grade figure generation
```

## Setup

```bash
# Clone the repository
git clone https://github.com/Rohtanza/promoter-lifespan-cnn-mil.git
cd promoter-lifespan-cnn-mil

# Create virtual environment
python -m venv .venv
source .venv/bin/activate    # Linux/macOS
# .venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## Reproducing the Results

### Step 1: Build Species Shortlist

The canonical species list (`species_list.csv`) is already provided. To
regenerate it from scratch:

```bash
cd data/download
python step1_build_shortlist.py \
    --ncbi ../raw/ncbi_dataset.tsv \
    --anage ../raw/anage_data.txt \
    --out species_shortlist.csv

python step2_prepare_downloads.py \
    --input species_shortlist.csv \
    --oneasm ../../species_list.csv
```

### Step 2: Download Genomes & Extract Promoters

>  This step downloads ~200 GB of genome data and takes several hours.

```bash
# From project root:
python data/extract/extract_promoters.py --root .
```

This creates per-species `.npy` files in `data/promoters/`.

### Step 3: Merge Promoters & Build Labels

Filter out low-quality promoters, concatenate all per-species arrays into a
single file, and generate lifespan labels:

```bash
# Filter (>50% Ns) + concatenate → all_promoters.npy + promoter_index.tsv
python data/extract/merge_promoters.py \
    --promoter-dir data/promoters \
    --out-dir data/processed/promoters

# Build per-promoter labels.npy + species-level labels.csv
python data/extract/build_labels.py \
    --index data/processed/promoters/promoter_index.tsv \
    --species-csv species_list.csv \
    --out-dir data/processed
```

Outputs:
- `data/processed/promoters/all_promoters.npy` — shape `[N, 4, 1000]`
- `data/processed/promoters/promoter_index.tsv` — row ranges per assembly
- `data/processed/labels.npy` — per-promoter lifespan vector
- `data/processed/labels.csv` — species-level lifespan table

### Step 4: Run the Pipeline

```python
# In Python / Jupyter:
from config import seed_everything, CFG
seed_everything()

# Feature extraction
from features.feature_extraction import build_or_load_cache, species_feature_matrix

# Baselines
from baselines.baselines import run_baselines

# MIL model
from mil.model import MILRegressor
from mil.dataset import ingest, make_splits, SpeciesBags
from mil.train import train_mil

# Evaluation
from analysis.evaluate import eval_dl, metric_bootstrap, acceptance_gate
```

## Data Sources

| Dataset | Source | License |
|---------|--------|---------|
| Genome assemblies | [NCBI RefSeq](https://www.ncbi.nlm.nih.gov/datasets/) | Public domain |
| Lifespan data | [AnAge Database](https://genomics.senescence.info/species/) | Academic use |

## Citation

```bibtex
@inproceedings{rehan2026promoter,
  author    = {Muhammad Rehan},
  title     = {Promoter-Only {DNA} Signals Are Insufficient to Explain
               Mammalian Lifespan: An Exploratory {CNN}--{MIL} Study},
  booktitle = {2026 International Conference on IT and Industrial
               Technologies (ICIT)},
  year      = {2026},
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
