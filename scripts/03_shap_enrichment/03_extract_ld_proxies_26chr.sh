#!/usr/bin/env bash
# Extract genome-wide LD proxy variants (within +/-100 kb, r^2 >= 0.60) for the 50,000-SNP panel
# across all 26 autosomes in PLINK 1.9 for SheepGTEx LD-proxy enrichment analysis.
set -euo pipefail

PLINK19="${PLINK19:-plink}"
BFILE="${BFILE:-./outputs/01_qc_structure_roh/01_qc/sheep1289_baseline}"
SNPLIST="${SNPLIST:-./outputs/02_classification_benchmark/final_50k_logistic/final_panel.snplist}"
OUT_DIR="${OUT_DIR:-./outputs/03_shap_enrichment/work/ld_proxies}"
THREADS_PER_CHR="${THREADS_PER_CHR:-2}"
MEM_PER_CHR="${MEM_PER_CHR:-8000}"

mkdir -p "${OUT_DIR}"

for chr in $(seq 1 26); do
  "${PLINK19}" --sheep --bfile "${BFILE}" --chr "${chr}"     --r2 gz --ld-snp-list "${SNPLIST}"     --ld-window-kb 100 --ld-window 99999 --ld-window-r2 0.6     --memory "${MEM_PER_CHR}" --threads "${THREADS_PER_CHR}"     --out "${OUT_DIR}/chr${chr}_ld" > "${OUT_DIR}/chr${chr}.stdout.log" 2>&1 &
done
wait
echo "Completed 26-autosome LD proxy extraction."
