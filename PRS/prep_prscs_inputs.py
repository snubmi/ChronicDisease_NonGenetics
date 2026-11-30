import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'Results')
OUT = os.path.join(WORK, 'prscs_in')
TWB = os.path.join(ROOT, 'Data', 'TWB_GCP000702')
BIM = os.path.join(ROOT, 'Data', 'genotype_rsid.bim')
HM3 = os.path.join(ROOT, 'Data', 'ldblk_1kg_eas', 'snpinfo_1kg_hm3')

TRAITS = {
    'BMI': 'GCST90278622', 'Waist': 'GCST90278648', 'FastingGlucose': 'GCST90278628',
    'HbA1c': 'GCST90278632', 'LDLC': 'GCST90278638', 'HDLC': 'GCST90278635',
    'TC': 'GCST90278644', 'TG': 'GCST90278645', 'ALT': 'GCST90278617',
    'AST': 'GCST90278618', 'SBP': 'GCST90278642', 'DBP': 'GCST90278625',
    'Creatinine': 'GCST90278624', 'FEV1FVC': 'GCST90278627',
}

os.makedirs(OUT, exist_ok=True)
hm3 = pd.read_csv(HM3, sep='\t', dtype=str)
hm3_set = set(hm3.SNP)

bim = pd.read_csv(BIM, sep='\t', header=None, names=['chr', 'snp', 'cm', 'pos', 'a1', 'a2'], dtype=str)
bim = bim[bim.snp.str.startswith('rs')]
bim = bim[~bim.snp.duplicated(keep=False)]
m = bim.merge(hm3[['SNP', 'A1', 'A2']], left_on='snp', right_on='SNP')
ok = ((m.a1 == m.A1) & (m.a2 == m.A2)) | ((m.a1 == m.A2) & (m.a2 == m.A1))
tgt = m.loc[ok, ['chr', 'snp', 'cm', 'pos', 'a1', 'a2']]
tgt.to_csv(os.path.join(OUT, 'target_hm3.bim'), sep='\t', header=False, index=False, lineterminator='\n')
print(f'target bim: {len(tgt):,} variants (HapMap3 EAS {len(hm3):,})', flush=True)

rows = []
for t, g in TRAITS.items():
    s = pd.read_csv(os.path.join(TWB, f'{g}.h.tsv.gz'), sep='\t',
                    usecols=['rsid', 'effect_allele', 'other_allele', 'beta', 'standard_error', 'n'],
                    dtype={'rsid': str, 'effect_allele': str, 'other_allele': str})
    n0 = len(s)
    s = s[s.rsid.isin(hm3_set)].dropna(subset=['beta', 'standard_error'])
    s = s[s.standard_error > 0]
    s = s[~s.rsid.duplicated(keep=False)]
    n_gwas = int(s.n.median())
    s[['rsid', 'effect_allele', 'other_allele', 'beta', 'standard_error']].rename(
        columns={'rsid': 'SNP', 'effect_allele': 'A1', 'other_allele': 'A2', 'beta': 'BETA', 'standard_error': 'SE'}
    ).to_csv(os.path.join(OUT, f'TWB_{t}.txt'), sep='\t', index=False, lineterminator='\n')
    rows.append((t, g, n0, len(s), n_gwas))
    print(f'{t}: {n0:,} rows -> {len(s):,} HapMap3, n_gwas={n_gwas:,}', flush=True)

pd.DataFrame(rows, columns=['trait', 'gcst', 'rows_all', 'rows_hm3', 'n_gwas']).to_csv(
    os.path.join(OUT, 'n_gwas.tsv'), sep='\t', index=False, lineterminator='\n')
