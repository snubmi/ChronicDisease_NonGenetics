import os
import numpy as np, pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Results", "prs_models")
MAIN = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia",
        "Liver_Dysfunction", "Hypertension"]
PAIRS = [("nongenetic_prs", "nongenetic"), ("age_sex_prs", "age_sex"), ("age_sex_pc", "age_sex"), ("age_sex_prs", "age_sex_pc"), ("nongenetic_prs_ct", "nongenetic"), ("age_sex_prs_ct", "age_sex_pc"), ("nongenetic_prs_all", "nongenetic_all")]

f = pd.read_csv(os.path.join(OUT, "folds.csv"))
for m, src in (("nongenetic", "folds_primary.csv"), ("nongenetic_all", "folds_all.csv")):
    ref = pd.read_csv(os.path.join(ROOT, "Results", "mlp", src)).query("model == 'nongenetic_lightgbm'")
    chk = f.query("model == @m").merge(ref, on=["disease", "fold"], suffixes=("", "_ref"))
    print(f"{m} vs mlp_comparison.py: {len(chk)} folds, max |diff| {np.abs(chk.auroc - chk.auroc_ref).max():.2e}")

agg = f.groupby(["disease", "model"]).agg(auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
                                          auprc=("auprc", "mean"), brier=("brier", "mean")).reset_index()
agg.to_csv(os.path.join(OUT, "summary_by_disease.csv"), index=False, lineterminator="\n")
print(agg.pivot(index="disease", columns="model", values="auroc").reindex(MAIN + ["CKD", "COPD"]).round(3).to_string())

w = f.pivot_table(index=["disease", "fold"], columns="model", values="auroc")
rows = []
for a, b in PAIRS:
    for scope, dz in (("main7", MAIN), ("all9", list(w.index.levels[0]))):
        d = (w[a] - w[b]).loc[dz]
        k, n = int((d > 0).sum()), int((d != 0).sum())
        rows.append(dict(pair=f"{a}-{b}", scope=scope, n=n, n_pos=k, mean_delta=d.mean(), median_delta=d.median(),
                         p_sign=binomtest(k, n, 0.5).pvalue))
    for dis in MAIN + ["CKD", "COPD"]:
        d = (w[a] - w[b]).loc[dis]
        rows.append(dict(pair=f"{a}-{b}", scope=dis, n=5, n_pos=int((d > 0).sum()), mean_delta=d.mean(),
                         median_delta=d.median(), p_sign=np.nan))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False, lineterminator="\n")
print(t[t.scope.isin(["main7", "all9"])].round(4).to_string(index=False))
print(t[~t.scope.isin(["main7", "all9"])].pivot(index="scope", columns="pair", values="mean_delta")
      .reindex(MAIN + ["CKD", "COPD"]).round(3).to_string())
