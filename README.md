# SheepID

Reproducible analysis and figure-generation code for the manuscript:

> **Breed identification and genomic differentiation in domestic sheep using whole-genome resequencing**
> *(Submitted to Journal of Animal Science and Biotechnology)*

Repository: <https://github.com/ylca0624/SheepID>

---

## Study Overview

This repository provides the full bioinformatics, statistical modeling, selection-scan, haplotype-network, local-ancestry, and publication-figure pipeline used to analyze whole-genome resequencing data from **1,289 domestic sheep (*Ovis aries*) representing 44 breeds** across three breeding systems (24 local, 4 Chinese cultivated, and 16 specialized commercial breeds) on the **`Oar_rambouillet_v1.0`** (`GCF_002742125.1`) reference assembly:

- **Autosomal SNP sets:** 42,198,930 baseline quality-controlled autosomal biallelic SNPs (`--geno 0.02 --maf 0.001`) and 1,873,465 linkage disequilibrium (LD)-pruned SNPs (`--maf 0.03 --indep-pairwise 50 10 0.2`).
- **Breed-identification benchmark:** Zero-leakage within-fold filtering, LD pruning, and factorial evaluation of 150 pipelines (`6 marker-selection methods x 5 classifiers x 5 SNP panel sizes: 1K, 5K, 10K, 20K, 50K`) under stratified 5-fold cross-validation with inner 3-fold tuning maximizing macro-F1.
- **Model attribution & biological enrichment:** Exact analytical linear SHAP on the frozen 50,000-SNP `OvR-AFContrast` L2-regularized logistic model (`C = 0.1`), 16 prioritized candidate regions (`±1 Mb, r^2 >= 0.50` LD clumping), 1,000x MAF-matched permutation enrichment across RefSeq Release 103, SheepQTLdb (Ensembl Release 114), and SheepGTEx v0, and breed-level marker concentration (`N50`).
- **Selection, phased haplotypes, and local ancestry:** 50 kb / 20 kb sliding-window nucleotide diversity (`pi`), Tajima's `D`, and Hudson `FST`, whole-autosome phasing with **Beagle v5.5**, genome-wide standardized XP-EHH and EHH with **selscan v3.1.0**, phased 25-SNP core haplotype minimum spanning trees, fine-scale LD coding/eQTL annotation, and 1-Mb unbiased `f2` local ancestry estimation in DairyMeade sheep.

---

## Directory Layout and Correspondence to Manuscript Sections & Figures

```text
SheepID/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
└── scripts/
    ├── 01_qc_structure_roh/              # Methods 2.1–2.2 | Fig. 1, Fig. 7A, Fig. S1–S4
    ├── 02_classification_benchmark/      # Methods 2.3 & 2.6 | Fig. 2, Fig. 3, Fig. S5A
    ├── 03_shap_enrichment/               # Methods 2.4 & 2.6 | Fig. 4A–C, Fig. 4E, Fig. S5B
    ├── 04_selection_haplotype_ancestry/  # Methods 2.5 & 2.6 | Fig. 4D, Fig. 5–7, Fig. S6–S8
    └── 05_figures/                       # Publication figures | Fig. 1–7 & Fig. S1–S8 (600 DPI)
```

| Directory / Script | Manuscript Section | Corresponding Figures / Tables |
| --- | --- | --- |
| `scripts/01_qc_structure_roh/01_qc_pca_fst_admixture.sh` | Methods 2.1–2.2 | Fig. 1, Fig. S2–S4; Tables S1–S3 |
| `scripts/01_qc_structure_roh/02_call_roh_26chr.sh` | Methods 2.2 | Fig. 7A; Tables S1–S2 |
| `scripts/01_qc_structure_roh/03_build_nj_tree.R` | Methods 2.2 | Fig. S2 |
| `scripts/01_qc_structure_roh/04_compute_diversity_and_ibs_nn.py` | Methods 2.2 & 2.6 | Fig. S1C–D; Tables S1–S2 |
| `scripts/01_qc_structure_roh/05_summarize_roh_inbreeding.py` | Methods 2.2 & 2.6 | Fig. 7A; Tables S1–S2 |
| `scripts/02_classification_benchmark/genotype_io.py` | Methods 2.3 | Shared PLINK BED reader & preprocessing |
| `scripts/02_classification_benchmark/marker_scoring.py` | Methods 2.3 | Six marker-selection methods |
| `scripts/02_classification_benchmark/classifier_models.py` | Methods 2.3 | Five classifiers & inner 3-fold tuning |
| `scripts/02_classification_benchmark/01_make_stratified_folds.py` | Methods 2.3 | Stratified 5-fold CV splits (seed 20260715) |
| `scripts/02_classification_benchmark/02_within_fold_filter_and_score.py` | Methods 2.3 | Within-fold QC, LD pruning & ranking |
| `scripts/02_classification_benchmark/03_run_150_pipeline_benchmark.py` | Methods 2.3 | Fig. 2, Fig. 3; Tables S4–S7 |
| `scripts/02_classification_benchmark/04_qap_confusion_fst_test.py` | Methods 2.6 | Fig. 3C, Fig. S5A; Table S3 |
| `scripts/03_shap_enrichment/01_compute_linear_shap_and_n50.py` | Methods 2.4 & 2.6 | Fig. 4A–B, Fig. 4E, Fig. S5B; Tables S2, S8, S11 |
| `scripts/03_shap_enrichment/02_refseq_enrichment_and_liftover.py` | Methods 2.4 | Fig. 4C; Tables S8–S9 |
| `scripts/03_shap_enrichment/03_extract_ld_proxies_26chr.sh` | Methods 2.4 | Table S9 (LD-proxy SheepGTEx enrichment) |
| `scripts/03_shap_enrichment/04_qtldb_and_gtex_enrichment.py` | Methods 2.4 | Fig. 4C; Table S9 |
| `scripts/04_selection_haplotype_ancestry/01_sliding_window_selection_and_roh_islands.py` | Methods 2.5 & 2.6 | Fig. 4D, Fig. 5–7; Table S10 |
| `scripts/04_selection_haplotype_ancestry/02_phase_whole_autosomes_beagle.sh` | Methods 2.5 | Whole-autosome Beagle v5.5 phasing |
| `scripts/04_selection_haplotype_ancestry/03_run_selscan_xpehh_and_ehh.sh` | Methods 2.5 | Fig. 5–7, Fig. S6, Fig. S8; Table S10 |
| `scripts/04_selection_haplotype_ancestry/04_summarize_ehh_and_hap25_networks.py` | Methods 2.5 | Fig. 5C–E, Fig. 6B, Fig. 7B/D, Fig. S7–S8; Table S13 |
| `scripts/04_selection_haplotype_ancestry/05_fine_ld_coding_and_gtex_annotation.py` | Methods 2.5 | Fig. 5–7; Table S12 |
| `scripts/04_selection_haplotype_ancestry/06_dairymeade_unbiased_f2_ancestry.py` | Methods 2.5 | Fig. 7C; Table S14 |
| `scripts/05_figures/common.py` | Figure utilities | Shared palettes, group labels (G1–G12), 600 DPI export |
| `scripts/05_figures/fig01_pca.py` – `fig07_commercial_and_composite.py` | Results 3.1–3.7 | Main Figures 1–7 (PDF, 600 DPI PNG & TIFF) |
| `scripts/05_figures/figs01_reference_diversity.py` – `figs08_ehh_and_networks.py` | Additional file 1 | Supplementary Figures S1–S8 (PDF, 600 DPI PNG & TIFF) |

---

## Software and Environment Versions

### Bioinformatics and Statistical Tools

| Tool | Exact Version | Primary Role |
| --- | --- | --- |
| `GATK` | `4.3.0.0` | Upstream `VariantFiltration` and `SelectVariants` |
| `bcftools` / `htslib` | `1.22` | VCF merging, subsetting, indexing, and full-site `FORMAT/DP` decoding |
| `PLINK 2` | `2.0.0-a.6.9LM (29 Jan 2025)` | VCF extraction, baseline & within-fold QC, LD pruning, exact PCA, Hudson `FST` |
| `PLINK 1.9` | `1.9.0-b.8 (22 Oct 2024)` | Explicit `--sheep` `1 - IBS` distance matrix, ROH calling, fine-scale LD (`r^2`) |
| `ADMIXTURE` | `1.3.0` | Ancestry clustering (`K = 2-12`, 5-fold CV) |
| `Beagle` | `5.5` (`beagle.27Feb25.75f.jar`, OpenJDK `1.8.0_472`) | Whole-autosome statistical phasing (`chr1-26`, `seed = 20261206`, `1 cM = 1 Mb`) |
| `selscan` | `3.1.0` | Whole-autosome `--xpehh`, `norm --bp-win --winsize 50000`, and `--ehh` |
| `UCSC liftOver` | `linux.x86_64` | Coordinate mapping (`Oar_rambouillet_v1.0` to `ARS-UI_Ramb_v2.0`) |
| `R` / `ape` | `4.5.0` / `5.8.1` | Unrooted neighbor-joining tree construction |

### Python Environment

Core Python analysis was executed under **Python 3.10.20** (see `requirements.txt`):

```bash
pip install -r requirements.txt
```

---

## Path Conventions and Usage

All scripts avoid hardcoded local paths and read paths from CLI arguments or environment variables with clean relative defaults:

- `DATA_DIR`: Input data directory (default: `./data` or `./data/figure_inputs`)
- `TABLE_DIR`: Supplementary table directory for figure scripts (default: `./data/tables`)
- `OUT_DIR`: Output directory (default: `./outputs/figures` or module-specific `./outputs/...`)
- `WORK_DIR` / `MODEL_DIR` / `BFILE` / `PHASED_DIR`: Pipeline working directories for intermediate bioinformatics outputs
- `FIG_DPI`: Raster figure export resolution (default: `600`)

Example figure regeneration:

```bash
DATA_DIR=./data/figure_inputs TABLE_DIR=./data/tables OUT_DIR=./outputs/figures FIG_DPI=600 \
  python3 scripts/05_figures/fig01_pca.py
```

---

## Public Data Sources

No raw sequencing data or genotype matrices are stored in this repository. All analyzed datasets are publicly accessible:

1. **Whole-genome resequencing reads (1,289 sheep, 44 breeds):** NCBI Sequence Read Archive (individual run and BioProject accessions are listed in `Additional file 2: Table S1` of the manuscript).
2. **Reference assemblies and annotations:**
   - Primary assembly: `Oar_rambouillet_v1.0` (NCBI RefSeq `GCF_002742125.1`, Annotation Release 103).
   - Coordinate-lifted assembly: `ARS-UI_Ramb_v2.0` (NCBI RefSeq `GCF_016772045.1`), mapped via UCSC chain `GCF_002742125.1ToGCF_016772045.1.over.chain.gz`.
3. **Functional databases:**
   - SheepQTLdb annotations via Ensembl Release 114 (`ovis_aries_rambouillet_variation_114_2`).
   - Multi-tissue significant and independent `cis-eQTL` / `cis-sQTL` summary statistics from SheepGTEx v0 (<https://sheepgtex.farmgtex.org/>).

---

## License and Citation

This code is released under the **MIT License** (see `LICENSE`). If you use this pipeline or code in your research, please cite the accompanying manuscript:

> Breed identification and genomic differentiation in domestic sheep using whole-genome resequencing. *Journal of Animal Science and Biotechnology* (submitted, 2026).
