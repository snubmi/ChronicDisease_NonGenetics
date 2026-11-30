import os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "prs14_models"); os.makedirs(OUT, exist_ok=True)

COMP = {"Obesity": ["BMI"], "Abdominal_Obesity": ["Waist"], "Diabetes": ["HbA1c", "FastingGlucose"],
        "Dyslipidemia": ["LDLC", "HDLC", "TC"], "Hypertriglyceridemia": ["TG"], "Liver_Dysfunction": ["ALT", "AST"],
        "Hypertension": ["SBP", "DBP"], "CKD": ["Creatinine"], "COPD": ["FEV1FVC"]}
TRAITS = sorted({t for v in COMP.values() for t in v})
PCS = [f"PC{i}" for i in range(1, 11)]
BONF = 0.05 / (len(COMP) * len(TRAITS))

ph = pd.read_csv(os.path.join(IN, "phenotype.txt"), sep="\t", dtype={"IID": str})
ph = ph.set_index("IID").apply(pd.to_numeric, errors="coerce").replace(-9, np.nan)
cov = pd.read_csv(os.path.join(IN, "covariates.txt"), sep="\t", dtype={"IID": str}).set_index("IID")
df = ph.join(cov[PCS])
for t in TRAITS:
    s = pd.read_csv(os.path.join(PRS, f"prscs_{t}.sscore"), sep="\t", dtype={"IID": str}).set_index("IID")["SCORE1_SUM"]
    df[t] = (s - s.mean()) / s.std()


def logit_or(d, y, cols):
    X = d[cols].values.astype(float)
    yy = np.asarray(y, dtype=float)
    mu, sd = X.mean(0), X.std(0)
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    bz = np.zeros(Z.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-(Z @ bz)))
        step = np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]), Z.T @ (yy - p))
        bz = bz + step
        if np.abs(step).max() < 1e-12:
            break
    beta = np.concatenate([[bz[0] - np.sum(bz[1:] * mu / sd)], bz[1:] / sd])
    Xc = np.hstack([np.ones((len(X), 1)), X])
    p = 1 / (1 + np.exp(-(Xc @ beta)))
    assert np.abs(Z.T @ (yy - p)).max() < 1e-8, "logistic fit did not converge"
    covm = np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None]))
    b, se = beta[-1], np.sqrt(covm[-1, -1])
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), 2 * stats.norm.sf(abs(b / se))


base = ["Age", "Sex"] + PCS
rows = []
for dis, comps in COMP.items():
    d = df[df[dis].isin([0, 1])]
    y = d[dis].astype(int).values
    for t in TRAITS:
        o, lo, hi, p = logit_or(d, y, base + [t])
        rows.append(dict(disease=dis, prs=t, own=t in comps, n=len(y), cases=int(y.sum()), or_per_sd=o, lo=lo, hi=hi,
                         p=p, bonf=p < BONF))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "cross_or.csv"), index=False, lineterminator="\n")

ref = pd.read_csv(os.path.join(ROOT, "Results", "prs_models", "or_per_sd.csv")).query("method == 'prscs'")
chk = t[t.own].merge(ref, on=["disease", "prs"], suffixes=("", "_ref"))
print(f"check vs prs_descriptive.py: {len(chk)} own cells, max |OR diff| {np.abs(chk.or_per_sd - chk.or_per_sd_ref).max():.2e}")
print(f"Bonferroni {BONF:.2e}: {int(t.bonf.sum())}/126 cells (own {int(t[t.own].bonf.sum())}/{int(t.own.sum())}, "
      f"other {int(t[~t.own].bonf.sum())}/{int((~t.own).sum())})")
print(t.pivot(index="disease", columns="prs", values="or_per_sd").reindex(list(COMP)).round(2).to_string())
