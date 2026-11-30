import os
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Results", "prs14_models")
MAIN = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia",
        "Liver_Dysfunction", "Hypertension"]
ALL9 = MAIN + ["CKD", "COPD"]
MODELS = ["nongenetic", "nongenetic_prs", "prs14"]
PAIRS = [("nongenetic_prs", "nongenetic"), ("prs14", "nongenetic"), ("prs14", "nongenetic_prs")]

f = pd.read_csv(os.path.join(OUT, "folds.csv"))
pr = pd.read_csv(os.path.join(OUT, "preds.csv"), dtype={"IID": str})
assert sorted(f.disease.unique()) == sorted(ALL9) and len(f) == 9 * 5 * 3

old = pd.read_csv(os.path.join(ROOT, "Results", "prs_models", "folds.csv"))
for m in ("nongenetic", "nongenetic_prs"):
    chk = f.query("model == @m").merge(old.query("model == @m"), on=["disease", "fold"], suffixes=("", "_ref"))
    print(f"[check] {m} AUROC vs prs_models.py: {len(chk)} folds, max |diff| {np.abs(chk.auroc - chk.auroc_ref).max():.2e}")

rows = []
for (dis, k), g in pr.groupby(["disease", "fold"]):
    for m in MODELS:
        thr = f.query("disease == @dis and fold == @k and model == @m").threshold.item()
        yhat = (g[f"p_{m}"].values >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(g.y.values, yhat, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        rows.append(dict(disease=dis, fold=k, model=m, threshold=thr, n_pred_pos=int(tp + fp), tp=int(tp), fp=int(fp),
                         fn=int(fn), tn=int(tn), sensitivity=sens, specificity=spec, precision=prec, f1=f1))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "threshold_folds.csv"), index=False, lineterminator="\n")
print(f"[zero positive predictions] {int((t.n_pred_pos == 0).sum())} of {len(t)} model-folds:",
      t.loc[t.n_pred_pos == 0, ["disease", "fold", "model"]].values.tolist())

agg = t.groupby(["disease", "model"])[["threshold", "sensitivity", "specificity", "precision", "f1"]].mean().reset_index()
agg.to_csv(os.path.join(OUT, "threshold_summary_by_disease.csv"), index=False, lineterminator="\n")
print(agg.pivot(index="disease", columns="model", values="f1").reindex(ALL9).round(3).to_string())


def sign_rows(w, metric):
    out = []
    for a, b in PAIRS:
        for scope, dz in (("main7", MAIN), ("all9", ALL9)):
            d = (w[a] - w[b]).loc[dz]
            k, n = int((d > 0).sum()), int((d != 0).sum())
            out.append(dict(metric=metric, pair=f"{a}-{b}", scope=scope, n=n, n_pos=k, n_neg=n - k,
                            n_zero=int((d == 0).sum()), mean_delta=d.mean(), median_delta=d.median(),
                            p_sign=binomtest(k, n, 0.5).pvalue if n else np.nan))
        for dis in ALL9:
            d = (w[a] - w[b]).loc[dis]
            out.append(dict(metric=metric, pair=f"{a}-{b}", scope=dis, n=int((d != 0).sum()), n_pos=int((d > 0).sum()),
                            n_neg=int((d < 0).sum()), n_zero=int((d == 0).sum()), mean_delta=d.mean(),
                            median_delta=d.median(), p_sign=np.nan))
    return out


e1 = []
for metric in ("auroc", "auprc", "brier"):
    e1 += sign_rows(f.pivot_table(index=["disease", "fold"], columns="model", values=metric), metric)
e1 = pd.DataFrame(e1)
e1.to_csv(os.path.join(OUT, "auroc_paired_tests.csv"), index=False, lineterminator="\n")
print(e1[e1.scope.isin(["main7", "all9"])].round(4).to_string(index=False))
print(e1.query("metric == 'auroc' and scope not in ['main7', 'all9']")
      .pivot(index="scope", columns="pair", values="mean_delta").reindex(ALL9).round(3).to_string())

e3 = []
for metric in ("f1", "sensitivity", "specificity", "precision"):
    e3 += sign_rows(t.pivot_table(index=["disease", "fold"], columns="model", values=metric), metric)
e3 = pd.DataFrame(e3)
e3.to_csv(os.path.join(OUT, "threshold_paired_tests.csv"), index=False, lineterminator="\n")
print(e3[e3.scope.isin(["main7", "all9"])].round(4).to_string(index=False))
print(e3.query("metric == 'f1' and scope not in ['main7', 'all9']")
      .pivot(index="scope", columns="pair", values="mean_delta").reindex(ALL9).round(3).to_string())

imp = pd.read_csv(os.path.join(OUT, "importance.csv"))
s = imp.groupby(["disease", "prs", "own"]).agg(gain_share=("gain_share", "mean"), rank_median=("rank_all", "median"),
                                                n_feat=("n_feat", "first")).reset_index()
s.to_csv(os.path.join(OUT, "importance_summary.csv"), index=False, lineterminator="\n")
top = s.sort_values("gain_share", ascending=False).groupby("disease").head(3)
print(top.sort_values(["disease", "gain_share"], ascending=[True, False]).round(4).to_string(index=False))
