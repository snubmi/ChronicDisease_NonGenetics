import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'Results')
OUT = os.path.join(WORK, 'prs_scoring', 'inputs')
TWB = os.path.join(ROOT, 'Data', 'TWB_GCP000702')
GENO = os.path.join(ROOT, 'Data', 'genotype')
PST = os.path.join(WORK, 'prscs_out', 'TWB')

TRAITS = {
    'BMI': 'GCST90278622', 'Waist': 'GCST90278648', 'FastingGlucose': 'GCST90278628',
    'HbA1c': 'GCST90278632', 'LDLC': 'GCST90278638', 'HDLC': 'GCST90278635',
    'TC': 'GCST90278644', 'TG': 'GCST90278645', 'ALT': 'GCST90278617',
    'AST': 'GCST90278618', 'SBP': 'GCST90278642', 'DBP': 'GCST90278625',
    'Creatinine': 'GCST90278624', 'FEV1FVC': 'GCST90278627',
}
AMBIG = {('A', 'T'), ('T', 'A'), ('C', 'G'), ('G', 'C')}

os.makedirs(OUT, exist_ok=True)
cols = ['chr', 'snp', 'cm', 'pos', 'a1', 'a2']
rs = pd.read_csv(GENO + '_rsid.bim', sep='\t', header=None, names=cols, dtype=str)
st = pd.read_csv(GENO + '.bim', sep='\t', header=None, names=cols, dtype=str)
assert len(rs) == len(st) and (rs.chr.values == st.chr.values).all() and (rs.pos.values == st.pos.values).all()

dup = st.snp[st.snp.duplicated(keep=False)]
dup.drop_duplicates().to_csv(os.path.join(OUT, 'dup_ids.txt'), index=False, header=False, lineterminator='\n')
print(f'bim duplicated IDs: {dup.nunique():,} (excluded)', flush=True)
rs2id = pd.Series(st.snp.values, index=rs.snp.values)
rs2id = rs2id[~rs2id.index.duplicated(keep=False) & ~rs2id.isin(set(dup))]
bim = st[~st.snp.isin(set(dup))].assign(pos=lambda d: d.pos.astype(int))
bim = bim[[(a, b) not in AMBIG for a, b in zip(bim.a1, bim.a2)]]

rows = []
for t, g in TRAITS.items():
    w = pd.concat([pd.read_csv(os.path.join(PST, f'{t}_pst_eff_a1_b0.5_phiauto_chr{c}.txt'), sep='\t', header=None,
                               names=['chr', 'snp', 'pos', 'A1', 'A2', 'BETA'], dtype={'snp': str, 'A1': str, 'A2': str})
                   for c in range(1, 23)])
    n_w = len(w)
    w['ID'] = w.snp.map(rs2id)
    assert w.ID.notna().all(), f'{t}: unmapped rsIDs {w.ID.isna().sum()}'
    w[['ID', 'A1', 'BETA']].to_csv(os.path.join(OUT, f'prscs_{t}.txt.gz'), sep='\t', index=False, lineterminator='\n')

    s = pd.read_csv(os.path.join(TWB, f'{g}.h.tsv.gz'), sep='\t',
                    usecols=['chromosome', 'base_pair_location', 'effect_allele', 'other_allele', 'beta', 'p_value'],
                    dtype={'chromosome': str, 'effect_allele': str, 'other_allele': str})
    n_s = len(s)
    s = s.dropna(subset=['base_pair_location', 'beta', 'p_value'])
    s = s.assign(pos=s.base_pair_location.astype(int))
    m = s.merge(bim[['chr', 'pos', 'snp', 'a1', 'a2']], left_on=['chromosome', 'pos'], right_on=['chr', 'pos'])
    m = m[((m.effect_allele == m.a1) & (m.other_allele == m.a2)) | ((m.effect_allele == m.a2) & (m.other_allele == m.a1))]
    m = m[~m.snp.duplicated(keep=False)]
    m[['snp', 'effect_allele', 'beta', 'p_value']].rename(
        columns={'snp': 'ID', 'effect_allele': 'A1', 'beta': 'BETA', 'p_value': 'P'}
    ).to_csv(os.path.join(OUT, f'ct_{t}.txt.gz'), sep='\t', index=False, lineterminator='\n')
    rows.append((t, n_w, n_s, len(m), int((m.p_value < 5e-8).sum())))
    print(f'{t}: PRS-CS {n_w:,} | TWB {n_s:,} -> matched {len(m):,} (p<5e-8 {rows[-1][-1]:,})', flush=True)

pd.DataFrame(rows, columns=['trait', 'prscs_variants', 'twb_rows', 'ct_matched', 'ct_p5e8']).to_csv(
    os.path.join(OUT, 'match_summary.tsv'), sep='\t', index=False, lineterminator='\n')
