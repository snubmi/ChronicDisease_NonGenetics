import os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "Results", "combined_score")
new = pd.read_csv(os.path.join(OUT, "folds.csv"))
old = pd.read_csv(os.path.join(ROOT, "Results", "prs14_models", "folds.csv"))
coef = pd.read_csv(os.path.join(OUT, "coefs.csv"))
ORDER = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia", "Liver_Dysfunction",
         "Hypertension", "CKD", "COPD"]
MAIN = ORDER[:7]
assert sorted(new.disease.unique()) == sorted(ORDER) and len(new) == 45
assert (new.auroc_nongenetic_check - old[old.model == "nongenetic"].set_index(["disease", "fold"]).auroc
        .reindex(list(zip(new.disease, new.fold))).values).abs().max() < 1e-9

allf = pd.concat([old[["disease", "fold", "model", "auroc", "auprc", "brier"]],
                  new[["disease", "fold", "model", "auroc", "auprc", "brier"]]])
W = {m: allf.pivot_table(index=["disease", "fold"], columns="model", values=m) for m in ("auroc", "auprc", "brier")}
lines = []


def sign(d):
    d = np.asarray(d); nz = d[d != 0]
    pos = int((nz > 0).sum())
    return len(nz), pos, binomtest(pos, len(nz), 0.5).pvalue


rows = []
for m1, m0 in (("combined_score", "nongenetic"), ("combined_score", "nongenetic_prs"), ("combined_score", "prs14"), ("nongenetic_prs", "nongenetic"), ("prs14", "nongenetic"), ("prs14", "nongenetic_prs")):
    for met in ("auroc", "auprc", "brier"):
        d = (W[met][m1] - W[met][m0]).loc[MAIN]
        n, pos, p = sign(d)
        rows.append(dict(comparison=f"{m1} vs {m0}", metric=met, n=n, n_pos=pos, mean_delta=d.mean(), p_sign=p))
pooled = pd.DataFrame(rows)
pooled.to_csv(os.path.join(OUT, "pooled.csv"), index=False, lineterminator="\n")
lines.append("== pooled, 7 diseases x 5 folds (n = folds with a nonzero difference; n_pos = first model higher) ==")
lines.append(pooled.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

A = W["auroc"]
by = pd.DataFrame({
    "nongenetic": A["nongenetic"].groupby("disease").mean(), "nongenetic_prs": A["nongenetic_prs"].groupby("disease").mean(),
    "prs14": A["prs14"].groupby("disease").mean(), "combined_score": A["combined_score"].groupby("disease").mean(),
    "combined_score_sd": A["combined_score"].groupby("disease").std(ddof=1),
    "combined_score_minus_nongenetic": (A["combined_score"] - A["nongenetic"]).groupby("disease").mean(),
    "folds_combined_score_gt_nongenetic": (A["combined_score"] > A["nongenetic"]).groupby("disease").sum(),
    "combined_score_minus_nongenetic_prs": (A["combined_score"] - A["nongenetic_prs"]).groupby("disease").mean(),
    "folds_combined_score_gt_nongenetic_prs": (A["combined_score"] > A["nongenetic_prs"]).groupby("disease").sum(),
    "score_only_auroc": new.groupby("disease").auroc_score_only.mean(),
    "n_nonzero_mean": new.groupby("disease").n_nonzero.mean(),
    "score_rank_median": new.groupby("disease").score_rank.median(),
    "score_gain_share_pct": 100 * new.groupby("disease").score_gain_share.mean(),
}).loc[ORDER]
top = coef.assign(a=coef.coef.abs()).sort_values("a", ascending=False).groupby(["disease", "fold"]).head(1)
by["folds_top_coef_is_component"] = top[top.a > 0].groupby("disease").own.sum().reindex(ORDER).fillna(0).astype(int)
by["folds_all_zero"] = (coef.groupby(["disease", "fold"]).coef.apply(lambda v: (v != 0).sum()) == 0).groupby("disease").sum().reindex(ORDER)
by.to_csv(os.path.join(OUT, "by_disease.csv"), lineterminator="\n")
lines.append("\n== by disease (AUROC means over the five outer folds) ==")
lines.append(by.to_string(float_format=lambda v: f"{v:.4f}"))
lines.append("\n== mean elastic-net coefficient per disease (standardized PRS; * = component trait) ==")
cm = coef.groupby(["disease", "prs"]).agg(coef=("coef", "mean"), own=("own", "first")).reset_index()
for dis in ORDER:
    s = cm[cm.disease == dis].sort_values("coef", key=lambda v: -v.abs())
    lines.append(f"{dis}: " + ", ".join(f"{r.prs}{'*' if r.own else ''} {r.coef:+.3f}" for r in s.itertuples() if abs(r.coef) > 0.005))
txt = "\n".join(lines)
open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8", newline="\n").write(txt + "\n")
print(txt)
