#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/Results/prs_scoring"
B="$ROOT/Data/genotype"
PRUNE="$ROOT/Data/genotype_pruned.prune.in"
PHENO="$ROOT/Data/phenotype.txt"
PLINK2=plink2
PLINK1=plink
T=16; MEM=64000
KING_CUT=0.0884
TRAITS="BMI Waist FastingGlucose HbA1c LDLC HDLC TC TG ALT AST SBP DBP Creatinine FEV1FVC"

cd "$D"
mkdir -p keep king scores ct tmp

awk 'NR>1{print $1"\t"$2}' "$PHENO" > keep/samples.txt
echo "keep: $(wc -l < keep/samples.txt)"

$PLINK2 --bfile "$B" --keep keep/samples.txt --extract "$PRUNE" --exclude inputs/dup_ids.txt \
  --make-king-table --king-table-filter 0.0442 --threads $T --memory $MEM --out king/pairs
awk 'NR>1{k=$NF; c=(k>=0.354)?"dup_MZ":(k>=0.177)?"1st":(k>=0.0884)?"2nd":"3rd"; n[c]++} END{for(c in n) print c, n[c]}' \
  king/pairs.kin0

$PLINK2 --bfile "$B" --keep keep/samples.txt --extract "$PRUNE" --exclude inputs/dup_ids.txt \
  --king-cutoff "$KING_CUT" --threads $T --memory $MEM --out king/unrelated
echo "unrelated: $(($(wc -l < king/unrelated.king.cutoff.in.id)-1)), removed: $(($(wc -l < king/unrelated.king.cutoff.out.id)-1))"

$PLINK2 --bfile "$B" --keep keep/samples.txt --exclude inputs/dup_ids.txt --maf 0.01 \
  --write-snplist --threads $T --memory $MEM --out keep/maf01

for t in $TRAITS; do
  $PLINK2 --bfile "$B" --keep keep/samples.txt --score inputs/prscs_$t.txt.gz 1 2 3 header cols=+scoresums \
    --threads $T --memory $MEM --out scores/prscs_$t

  zcat inputs/ct_$t.txt.gz > tmp/ct_$t.txt
  $PLINK1 --bfile "$B" --keep king/unrelated.king.cutoff.in.id --extract keep/maf01.snplist \
    --clump tmp/ct_$t.txt --clump-snp-field ID --clump-field P \
    --clump-p1 5e-8 --clump-p2 5e-8 --clump-r2 0.1 --clump-kb 250 \
    --threads $T --memory $MEM --out ct/$t || true
  if [ -s ct/$t.clumped ]; then
    awk 'NR>1 && $3!=""{print $3}' ct/$t.clumped > ct/$t.snps
    $PLINK2 --bfile "$B" --keep keep/samples.txt --extract ct/$t.snps --score tmp/ct_$t.txt 1 2 3 header cols=+scoresums \
      --threads $T --memory $MEM --out scores/ct_$t
    echo "$t: C+T $(wc -l < ct/$t.snps) variants"
  else
    echo "$t: no variant at p < 5e-8"
  fi
  rm -f tmp/ct_$t.txt
done

