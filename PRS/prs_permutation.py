import os, sys, time
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "prs14_models"); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "perm_folds.csv")

COMP = {"Obesity": ["BMI"], "Abdominal_Obesity": ["Waist"], "Diabetes": ["HbA1c", "FastingGlucose"],
        "Dyslipidemia": ["LDLC", "HDLC", "TC"], "Hypertriglyceridemia": ["TG"], "Liver_Dysfunction": ["ALT", "AST"],
        "Hypertension": ["SBP", "DBP"]}
SEEDS = range(1, 21)
LGB_GRID = {"learning_rate": [0.005, 0.01], "n_estimators": [200, 500], "num_leaves": [31, 63]}

ph = pd.read_csv(os.path.join(IN, "phenotype.txt"), sep="\t", dtype=str)
ph["IID"] = ph["IID"].astype(str)
for c in COMP:
    ph[c] = pd.to_numeric(ph[c], errors="coerce")
ph = ph.set_index("IID")
ng = pd.read_csv(os.path.join(IN, "nongenetic.csv"))
ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS = [c for c in ng.columns if c != "Korea4K_ID"]
EXCL = pd.read_csv(os.path.join(ROOT, "Results", "nested_cv", "nongenetic_noselfreport.csv")).set_index("disease")["excluded_primary"]
TRAITS = sorted({t for v in COMP.values() for t in v})
prs = pd.DataFrame({t: pd.read_csv(os.path.join(PRS, f"prscs_{t}.sscore"), sep="\t", dtype={"IID": str})
                    .set_index("IID")["SCORE1_SUM"] for t in TRAITS})

data = {}
for dis in COMP:
    iids = np.array([i for i in ph.index[ph[dis].isin([0, 1])] if i in ng.index])
    ex = set(str(EXCL[dis]).split(";")); assert ex <= set(NGCOLS)
    prim = [c for c in NGCOLS if c not in ex]
    data[dis] = (ph.loc[iids, dis].astype(int).values,
                 ng.loc[iids, prim].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(float),
                 prs.loc[iids, COMP[dis]].values)


def lgbm(X, y):
    gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                      LGB_GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=NT)
    gs.fit(X, y)
    return gs.best_estimator_


done = set(map(tuple, pd.read_csv(RES)[["rep", "disease"]].drop_duplicates().values)) if os.path.exists(RES) else set()
t_all = time.time()
for seed in SEEDS:
    for dis, (y, ng_p, g) in data.items():
        if (seed, dis) in done:
            continue
        perm = np.random.default_rng(seed).permutation(len(y))
        X = np.hstack([ng_p, g[perm]])
        rows = []
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
            p = lgbm(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            rows.append(dict(rep=seed, disease=dis, fold=k, auroc=roc_auc_score(y[te], p)))
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False, lineterminator="\n")
    print(f"[rep {seed}] done; elapsed {(time.time()-t_all)/60:.1f} min", flush=True)

f = pd.read_csv(RES)
c = pd.read_csv(os.path.join(ROOT, "Results", "prs_models", "folds.csv")).query("disease in @COMP")
cw = c.pivot_table(index=["disease", "fold"], columns="model", values="auroc")
obs = (cw["nongenetic_prs"] - cw["nongenetic"]).mean()
m = f.merge(cw["nongenetic"].rename("nongenetic").reset_index(), on=["disease", "fold"])
m["delta"] = m.auroc - m.nongenetic
per = m.groupby("rep").agg(n=("delta", "size"), mean_delta=("delta", "mean"), n_pos=("delta", lambda d: int((d > 0).sum())))
per = per.reset_index()
per.to_csv(os.path.join(OUT, "perm_summary.csv"), index=False, lineterminator="\n")
full = per[per.n == 35]
print(per.round(4).to_string(index=False))
print(f"observed main7 mean nongenetic_prs-nongenetic {obs:+.4f}; permuted reps complete {len(full)}/20, "
      f"mean {full.mean_delta.mean():+.4f}, max {full.mean_delta.max():+.4f}, "
      f"exceeds max: {bool(len(full) == 20 and obs > full.mean_delta.max())}")
print(m.groupby("disease").delta.mean().round(4).to_string())
