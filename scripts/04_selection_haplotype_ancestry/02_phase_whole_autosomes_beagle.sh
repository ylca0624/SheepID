#!/usr/bin/env bash
# Whole-autosome genotype phasing of all 42,198,930 baseline QC SNPs (chr1-chr26)
# across 1,289 sheep using Beagle v5.5 (default 1 cM = 1 Mb, seed = 20261206).
set -euo pipefail

PLINK2="${PLINK2:-plink2}"
BCFTOOLS="${BCFTOOLS:-bcftools}"
JAVA="${JAVA:-java}"
BEAGLE_JAR="${BEAGLE_JAR:-beagle.27Feb25.75f.jar}"

BFILE="${BFILE:-./outputs/01_qc_structure_roh/01_qc/sheep1289_baseline}"
OUT_DIR="${OUT_DIR:-./outputs/04_selection_haplotype_ancestry/phased_vcf_chr1_26}"
TMP_DIR="${TMP_DIR:-./outputs/04_selection_haplotype_ancestry/tmp_unphased}"
THREADS="${THREADS:-16}"
JAVA_HEAP="${JAVA_HEAP:-32g}"
SEED="${SEED:-20261206}"

mkdir -p "${OUT_DIR}" "${TMP_DIR}"

for chr in $(seq 1 26); do
  echo "[chr${chr}] Exporting unphased VCF from baseline PLINK BED..."
  "${PLINK2}" --bfile "${BFILE}" --chr-set 26 --chr "${chr}"     --export vcf bgz id-paste=iid --threads "${THREADS}"     --out "${TMP_DIR}/chr${chr}_unphased"

  echo "[chr${chr}] Phasing with Beagle v5.5 (seed=${SEED}, 1 cM = 1 Mb)..."
  "${JAVA}" -Xmx"${JAVA_HEAP}" -Djava.io.tmpdir="${TMP_DIR}" -jar "${BEAGLE_JAR}"     gt="${TMP_DIR}/chr${chr}_unphased.vcf.gz"     out="${OUT_DIR}/chr${chr}_phased"     nthreads="${THREADS}" seed="${SEED}"

  "${BCFTOOLS}" index -t -f "${OUT_DIR}/chr${chr}_phased.vcf.gz"
  rm -f "${TMP_DIR}/chr${chr}_unphased.vcf.gz" "${TMP_DIR}/chr${chr}_unphased.log"
done
echo "Completed whole-autosome Beagle v5.5 phasing for chr1-chr26."
