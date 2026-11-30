import os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "prs_models"); os.makedirs(OUT, exist_ok=True)

COMP = {"Obesity": ["BMI"], "Abdominal_Obesity": ["Waist"], "Diabetes": ["HbA1c", "FastingGlucose"],
        "Dyslipidemia": ["LDLC", "HDLC", "TC"], "Hypertriglyceridemia": ["TG"], "Liver_Dysfunction": ["ALT", "AST"],
        "Hypertension": ["SBP", "DBP"], "CKD": ["Creatinine"], "COPD": ["FEV1FVC"]}
MEAS = {"BMI": "BMI", "Waist": "Waist", "FastingGlucose": "FBS", "HbA1c": "HBa1c", "LDLC": "LDL", "HDLC": "HDL",
        "TC": "Total_Cholesterol", "TG": "Neutral_Fat", "ALT": "ALT", "AST": "AST", "SBP": "Systolic_BP",
        "DBP": "Diastolic_BP", "Creatinine": "Creatinine", "FEV1FVC": "FEV1_FVC"}
PCS = [f"PC{i}" for i in range(1, 11)]

ph = pd.read_csv(os.path.join(IN, "phenotype.txt"), sep="\t", dtype={"IID": str})
ph = ph.set_index("IID").apply(pd.to_numeric, errors="coerce").replace(-9, np.nan)
cov = pd.read_csv(os.path.join(IN, "covariates.txt"), sep="\t", dtype={"IID": str}).set_index("IID")
df = ph.join(cov[PCS])
for m in ("prscs", "ct"):
    for t in MEAS:
        s = pd.read_csv(os.path.join(PRS, f"{m}_{t}.sscore"), sep="\t", dtype={"IID": str}).set_index("IID")["SCORE1_SUM"]
        df[f"{m}_{t}"] = (s - s.mean()) / s.std()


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


def r2(X, y):
    X = np.hstack([np.ones((len(X), 1)), X])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - res.var() / y.var()


ors, qs, rs = [], [], []
base = ["Age", "Sex"] + PCS
for dis, comps in COMP.items():
    d = df[df[dis].isin([0, 1])]
    y = d[dis].astype(int).values
    for t in comps:
        for m in ("prscs", "ct"):
            c = f"{m}_{t}"
            o, lo, hi, p = logit_or(d, y, base + [c])
            ors.append(dict(disease=dis, prs=t, method=m, n=len(y), cases=y.sum(), or_per_sd=o, lo=lo, hi=hi, p=p))
            q = pd.qcut(d[c].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            for k, g in d.groupby(q, observed=True)[dis]:
                qs.append(dict(disease=dis, prs=t, method=m, quintile=k, n=len(g), prev=g.mean()))
for t, col in MEAS.items():
    d = df.dropna(subset=[col])
    for m in ("prscs", "ct"):
        r0, r1 = r2(d[base].values, d[col].values), r2(d[base + [f"{m}_{t}"]].values, d[col].values)
        rs.append(dict(trait=t, measure=col, method=m, n=len(d), r2_base=r0, r2_full=r1, incr_r2=r1 - r0))

pd.DataFrame(ors).to_csv(os.path.join(OUT, "or_per_sd.csv"), index=False, lineterminator="\n")
pd.DataFrame(qs).to_csv(os.path.join(OUT, "quintile_prev.csv"), index=False, lineterminator="\n")
pd.DataFrame(rs).to_csv(os.path.join(OUT, "incr_r2.csv"), index=False, lineterminator="\n")
print(pd.DataFrame(ors).round(3).to_string(index=False))
print(pd.DataFrame(rs).round(4).to_string(index=False))
