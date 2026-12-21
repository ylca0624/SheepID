#!/usr/bin/env bash
# Autosomal SNP quality control, LD pruning, exact PCA, 1-IBS distance,
# pairwise Hudson FST, and ADMIXTURE (K = 2-12) for 1,289 sheep across 44 breeds.
#
# Required tools:
#   PLINK 2 (v2.0.0-a.6.9LM), PLINK 1.9 (v1.9.0-b.8), ADMIXTURE (v1.3.0)
set -euo pipefail

PLINK2="${PLINK2:-plink2}"
PLINK19="${PLINK19:-plink}"
ADMIXTURE="${ADMIXTURE:-admixture}"
THREADS="${THREADS:-32}"

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./outputs/01_qc_structure_roh}"
RAW_VCF="${RAW_VCF:-${DATA_DIR}/raw_gatk_pass.vcf.gz}"
KEEP_SAMPLES="${KEEP_SAMPLES:-${DATA_DIR}/keep_1289_fid_iid.txt}"
BREED_CLUSTERS="${BREED_CLUSTERS:-${DATA_DIR}/plink_within_44breed.txt}"

mkdir -p "${OUT_DIR}"/{01_qc,02_pca,03_ibs_nj,04_fst,05_admixture}

# 1. Extract biallelic ACGT autosomal SNPs (chr1-26) for 1,289 reference sheep
"${PLINK2}" --vcf "${RAW_VCF}"   --keep "${KEEP_SAMPLES}"   --chr-set 26 --allow-extra-chr --autosome   --snps-only just-acgt --max-alleles 2 --double-id   --set-all-var-ids '@:#:$r:$a' --new-id-max-allele-len 100 missing   --make-pgen vzs --threads "${THREADS}"   --out "${OUT_DIR}/01_qc/sheep1289_chr1_26_raw"

# 2. Baseline QC autosomal SNP set (42,198,930 SNPs)
"${PLINK2}" --pfile "${OUT_DIR}/01_qc/sheep1289_chr1_26_raw" vzs   --chr-set 26 --allow-extra-chr   --geno 0.02 --maf 0.001 --rm-dup force-first   --make-bed --threads "${THREADS}"   --out "${OUT_DIR}/01_qc/sheep1289_baseline"

# 3. LD-pruned structure SNP set (MAF >= 3%, r^2 <= 0.2 -> 1,873,465 SNPs)
"${PLINK2}" --bfile "${OUT_DIR}/01_qc/sheep1289_baseline"   --chr-set 26 --allow-extra-chr   --geno 0.02 --maf 0.03 --make-bed --threads "${THREADS}"   --out "${OUT_DIR}/01_qc/sheep1289_structure_preld"

"${PLINK2}" --bfile "${OUT_DIR}/01_qc/sheep1289_structure_preld"   --chr-set 26 --allow-extra-chr   --indep-pairwise 50 10 0.2 --threads "${THREADS}"   --out "${OUT_DIR}/01_qc/sheep1289_structure_ld"

"${PLINK2}" --bfile "${OUT_DIR}/01_qc/sheep1289_structure_preld"   --chr-set 26 --allow-extra-chr   --extract "${OUT_DIR}/01_qc/sheep1289_structure_ld.prune.in"   --make-bed --threads "${THREADS}"   --out "${OUT_DIR}/01_qc/sheep1289_structure"

# 4. Exact full-eigenvalue PCA (N - 1 = 1,288 PCs)
"${PLINK2}" --bfile "${OUT_DIR}/01_qc/sheep1289_structure"   --sheep --pca 1288 --threads "${THREADS}"   --out "${OUT_DIR}/02_pca/pca_global_allpcs"

# 5. Explicit 26-autosome pairwise 1 - IBS distance matrix for NJ tree
"${PLINK19}" --bfile "${OUT_DIR}/01_qc/sheep1289_structure"   --sheep --distance square 1-ibs flat-missing   --memory 32000 --threads "${THREADS}"   --out "${OUT_DIR}/03_ibs_nj/sheep1289_26chr_1minusIBS"

# 6. Pairwise genome-wide Hudson FST across 44 breeds (946 breed pairs)
"${PLINK2}" --bfile "${OUT_DIR}/01_qc/sheep1289_structure"   --sheep --within "${BREED_CLUSTERS}" POPULATION44   --fst POPULATION44 method=hudson blocksize=10000 cols=nobs   --threads "${THREADS}"   --out "${OUT_DIR}/04_fst/hudson_fst_44breed"

# 7. ADMIXTURE K = 2-12 with 5-fold CV and deterministic seeds
cd "${OUT_DIR}/05_admixture"
for K in $(seq 2 12); do
  SEED=$((20260827 + K))
  "${ADMIXTURE}" --cv=5 -j"${THREADS}" --seed="${SEED}"     "${OUT_DIR}/01_qc/sheep1289_structure.bed" "${K}"     > "admixture_K${K}.log" 2>&1
done
