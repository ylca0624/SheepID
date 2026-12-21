#!/usr/bin/env bash
# Per-autosome runs of homozygosity (ROH) calling in PLINK 1.9 across all 26 autosomes
# using the 42,198,930-SNP baseline quality-controlled dataset.
set -euo pipefail

PLINK19="${PLINK19:-plink}"
BFILE="${BFILE:-./outputs/01_qc_structure_roh/01_qc/sheep1289_baseline}"
OUT_DIR="${OUT_DIR:-./outputs/01_qc_structure_roh/06_roh_26chr}"
THREADS_PER_CHR="${THREADS_PER_CHR:-2}"
MEM_PER_CHR="${MEM_PER_CHR:-8000}"

mkdir -p "${OUT_DIR}"

for chr in $(seq 1 26); do
  "${PLINK19}" --sheep --bfile "${BFILE}" --chr "${chr}"     --homozyg     --homozyg-kb 500     --homozyg-snp 50     --homozyg-density 50     --homozyg-gap 1000     --homozyg-window-snp 50     --homozyg-window-het 1     --homozyg-window-missing 5     --homozyg-window-threshold 0.05     --memory "${MEM_PER_CHR}" --threads "${THREADS_PER_CHR}"     --out "${OUT_DIR}/chr${chr}" > "${OUT_DIR}/chr${chr}.stdout.log" 2>&1 &
done
wait
echo "Completed per-autosome ROH calling for chr1-chr26."
