import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Results", "category_shap")
DIS = [("Obesity", "Obesity"), ("Abdominal_Obesity", "Abdominal obesity"), ("Diabetes", "Diabetes"),
       ("Dyslipidemia", "Dyslipidemia"), ("Hypertriglyceridemia", "Hypertriglyceridemia"),
       ("Liver_Dysfunction", "Liver dysfunction"), ("Hypertension", "Hypertension"), ("CKD", "CKD"), ("COPD", "COPD")]
COLS = ["B", "PC", "PA", "M", "S", "K", "P", "H", "SK", "T", "DH", "SL", "A", "D", "F", "W"]

share, share99, kept, cshare, rows_dis = {}, {}, {}, {}, []
for key, name in DIS:
    f = pd.read_csv(os.path.join(IN, "feature_shap_%s.csv" % key))
    s = pd.read_csv(os.path.join(IN, "fold_summary_%s.csv" % key))
    assert f.cat.notna().all() and set(f.cat) <= set(COLS), set(f.cat) - set(COLS)
    assert sorted(f.fold.unique()) == [0, 1, 2, 3, 4] and len(s) == 5
    tot = f.groupby("fold").mean_abs_shap.sum()
    by = f.groupby(["fold", "cat"]).mean_abs_shap.sum().unstack(fill_value=0).reindex(columns=COLS, fill_value=0)
    share[name] = (by.div(tot, axis=0) * 100).mean()
    f99 = f[f.in99]
    by99 = f99.groupby(["fold", "cat"]).mean_abs_shap.sum().unstack(fill_value=0).reindex(columns=COLS, fill_value=0)
    share99[name] = (by99.div(by99.sum(axis=1), axis=0) * 100).mean()
    n_all = f.groupby(["fold", "cat"]).size().unstack(fill_value=0).reindex(columns=COLS, fill_value=0)
    n_99 = f99.groupby(["fold", "cat"]).size().unstack(fill_value=0).reindex(columns=COLS, fill_value=0)
    kept[name] = (n_99 / n_all.replace(0, np.nan) * 100).mean()
    cshare[name] = (n_99.mean() / n_99.mean().sum() * 100)
    rows_dis.append({"disease": name, "n_nongenetic_in99_mean": s.n_nongenetic_in99.mean(),
                     "genetic_mass_pct": (s.genetic_mass / (s.genetic_mass + s.nongenetic_mass) * 100).mean()})

per_disease = pd.DataFrame(rows_dis)
print(per_disease.to_string(index=False))
out = os.path.join(IN, "summary")
os.makedirs(out, exist_ok=True)
per_disease.to_csv(os.path.join(out, "disease_summary.csv"), index=False)
for nm, tab in (("share_all", share), ("share_in99", share99), ("kept_pct", kept), ("count_share_in99", cshare)):
    df = pd.DataFrame(tab).T.reindex([n for _, n in DIS])
    df.to_csv(os.path.join(out, nm + ".csv"), float_format="%.4f")
    print("\n" + nm)
    print(df.round(1).to_string())
    if nm == "share_all":
        print("\nrank (mean over diseases):")
        print(df.mean().sort_values(ascending=False).round(1).to_string())
