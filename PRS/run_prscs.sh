#!/bin/bash

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/Results"
PY=python3
PRSCS="$ROOT/PRScs/PRScs.py"
P=${1:-4}; shift
TRAITS=("$@")
[ ${#TRAITS[@]} -eq 0 ] && TRAITS=(LDLC TG HDLC TC BMI Waist HbA1c FastingGlucose SBP DBP ALT AST Creatinine FEV1FVC)

export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$W/prscs_out/TWB" "$W/prscs_log"

job() {
  t=$1; c=$2
  out="$W/prscs_out/TWB/$t"
  f="${out}_pst_eff_a1_b0.5_phiauto_chr${c}.txt"
  [ -s "$f" ] && return 0
  n=$(awk -v t="$t" '$1==t{print $5}' "$W/prscs_in/n_gwas.tsv")
  s=$(date +%s)
  "$PY" "$PRSCS" --ref_dir="$ROOT/Data/ldblk_1kg_eas" --bim_prefix="$W/prscs_in/target_hm3" \
    --sst_file="$W/prscs_in/TWB_${t}.txt" --n_gwas="$n" --chrom="$c" --seed=42 \
    --out_dir="$out" > "$W/prscs_log/${t}_chr${c}.log" 2>&1
  if [ -s "$f" ]; then st=OK; else st=FAIL; fi
  echo -e "$(date '+%m-%d %H:%M')\t$t\tchr$c\t$st\t$(( $(date +%s)-s ))s" >> "$W/prscs_log/_progress.tsv"
}
export -f job; export ROOT W PY PRSCS

for t in "${TRAITS[@]}"; do for c in $(seq 1 22); do echo "$t $c"; done; done | xargs -P "$P" -L 1 bash -c 'job "$@"' _
echo "$(date '+%m-%d %H:%M') all runs finished (${TRAITS[*]})" >> "$W/prscs_log/_progress.tsv"
