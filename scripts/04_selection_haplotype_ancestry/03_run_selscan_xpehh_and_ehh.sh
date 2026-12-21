#!/usr/bin/env bash
# Whole-autosome XP-EHH, genome-wide standardization (including 50 kb official windows),
# and locus-specific EHH decay curves using selscan v3.1.0 on Beagle v5.5 phased genotypes.
#
# Usage:
#   PHASED_DIR=... GROUP_DIR=... OUT_DIR=... bash 03_run_selscan_xpehh_and_ehh.sh
#
# Expected group sample-list files inside GROUP_DIR (one IID per line):
#   <contrast>_target.samples  and  <contrast>_ref.samples
set -euo pipefail

BCFTOOLS="${BCFTOOLS:-bcftools}"
SELSCAN="${SELSCAN:-selscan}"
THREADS="${THREADS:-8}"

PHASED_DIR="${PHASED_DIR:-./outputs/04_selection_haplotype_ancestry/phased_vcf_chr1_26}"
GROUP_DIR="${GROUP_DIR:-./data/selscan_contrasts}"
OUT_DIR="${OUT_DIR:-./outputs/04_selection_haplotype_ancestry/selscan_v3}"
TMP_DIR="${TMP_DIR:-${OUT_DIR}/tmp_split}"

mkdir -p "${OUT_DIR}"/{xpehh,ehh} "${TMP_DIR}"

# 13 population contrasts evaluated genome-wide across all 26 autosomes
CONTRASTS=(
  "01_FatRumped4_vs_MongolianFatTailed8"
  "02_Kazakh_vs_MongolianFatTailed8"
  "03_Tan_vs_Other7MongolianFatTailed"
  "04_Dman_vs_Sardi"
  "05_Dman_vs_Timahdite"
  "06_Timahdite_vs_Sardi"
  "07_Timahdite_vs_Dman"
  "08_Dman_vs_Lacaune"
  "09_EastFriesian_vs_Other43"
  "10_EastFriesian_vs_DairyMeade"
  "11_SAMM_vs_Other43"
  "12_SAMM_vs_Chahar"
  "13_Chahar_vs_Other43"
)

for grp in "${CONTRASTS[@]}"; do
  T_LIST="${GROUP_DIR}/${grp}_target.samples"
  R_LIST="${GROUP_DIR}/${grp}_ref.samples"
  if [[ ! -f "${T_LIST}" || ! -f "${R_LIST}" ]]; then
    echo "[SKIP] Missing sample lists for ${grp}"
    continue
  fi

  G_OUT="${OUT_DIR}/xpehh/${grp}"
  mkdir -p "${G_OUT}"
  cat "${T_LIST}" "${R_LIST}" > "${TMP_DIR}/${grp}_both.samples"

  NORM_INPUTS=()
  for chr in $(seq 1 26); do
    IN_VCF="${PHASED_DIR}/chr${chr}_phased.vcf.gz"
    BOTH_VCF="${TMP_DIR}/${grp}_chr${chr}_both.vcf.gz"
    POP1_VCF="${TMP_DIR}/${grp}_chr${chr}_target.vcf.gz"
    POP2_VCF="${TMP_DIR}/${grp}_chr${chr}_ref.vcf.gz"

    # Remove contrast-specific monomorphic sites on the combined pool, then split 1:1
    "${BCFTOOLS}" view -S "${TMP_DIR}/${grp}_both.samples" --min-ac 1:minor -Oz -o "${BOTH_VCF}" "${IN_VCF}"
    "${BCFTOOLS}" view -S "${T_LIST}" -Oz -o "${POP1_VCF}" "${BOTH_VCF}"
    "${BCFTOOLS}" view -S "${R_LIST}" -Oz -o "${POP2_VCF}" "${BOTH_VCF}"

    "${SELSCAN}" --xpehh       --vcf "${POP1_VCF}"       --vcf-ref "${POP2_VCF}"       --pmap --threads "${THREADS}"       --out "${G_OUT}/chr${chr}"

    NORM_INPUTS+=("${G_OUT}/chr${chr}.xpehh.out")
    rm -f "${BOTH_VCF}" "${POP1_VCF}" "${POP2_VCF}"
  done

  # Genome-wide standardization across all 26 autosomes + official 50 kb windows
  "${SELSCAN}" norm --xpehh --files "${NORM_INPUTS[@]}" --bp-win --winsize 50000
  gzip -f "${G_OUT}"/chr*.xpehh.out.norm
  rm -f "${G_OUT}"/chr*.xpehh.out "${TMP_DIR}/${grp}_both.samples"
done

# Example locus-specific EHH decay run (+/-300 kb, retaining low-frequency core alleles):
# "${SELSCAN}" --ehh --locus <LEAD_SNP_ID> --vcf <POP_VCF> --pmap #   --ehh-win 300000 --keep-low-freq --threads "${THREADS}" --out "${OUT_DIR}/ehh/<LOCUS_PREFIX>"
echo "Completed selscan v3.1.0 whole-autosome XP-EHH workflow."
