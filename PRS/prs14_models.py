import os, sys, time
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
from lightgbm import LGBMClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "prs14_models"); os.makedirs(OUT, exist_ok=True)
RES, PRED, IMP = (os.path.join(OUT, f) for f in ("folds.csv", "preds.csv", "importance.csv"))

COMP = {"Obesity": ["BMI"], "Abdominal_Obesity": ["Waist"], "Diabetes": ["HbA1c", "FastingGlucose"],
        "Dyslipidemia": ["LDLC", "HDLC", "TC"], "Hypertriglyceridemia": ["TG"], "Liver_Dysfunction": ["ALT", "AST"],
        "Hypertension": ["SBP", "DBP"], "CKD": ["Creatinine"], "COPD": ["FEV1FVC"]}
TRAITS = sorted({t for v in COMP.values() for t in v})
assert len(TRAITS) == 14
DISEASES = sys.argv[2:] or list(COMP)
LGB_GRID = {"learning_rate": [0.005, 0.01], "n_estimators": [200, 500], "num_leaves": [31, 63]}

ph = pd.read_csv(os.path.join(IN, "phenotype.txt"), sep="\t", dtype=str)
ph["IID"] = ph["IID"].astype(str)
for c in list(COMP):
    ph[c] = pd.to_numeric(ph[c], errors="coerce")
ph = ph.set_index("IID")
ng = pd.read_csv(os.path.join(IN, "nongenetic.csv"))
ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS = [c for c in ng.columns if c != "Korea4K_ID"]
EXCL = pd.read_csv(os.path.join(ROOT, "Results", "nested_cv", "nongenetic_noselfreport.csv")).set_index("disease")["excluded_primary"]

prs = pd.DataFrame({t: pd.read_csv(os.path.join(PRS, f"prscs_{t}.sscore"), sep="\t", dtype={"IID": str})
                    .set_index("IID")["SCORE1_SUM"] for t in TRAITS})
assert prs.notna().all().all() and len(prs) == 2317
print(f"[setup] non-genetic {len(NGCOLS)}, prs {prs.shape}, threads {NT}", flush=True)


def youden_threshold(y_true, prob):
    best_t, best_j = 0.5, -1.0
    for t in np.linspace(0, 1, 100):
        tn, fp, fn, tp = confusion_matrix(y_true, (prob >= t).astype(int), labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        if tpr + spec - 1 > best_j:
            best_j, best_t = tpr + spec - 1, t
    return best_t


def lgbm(X, y):
    gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                      LGB_GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=NT)
    gs.fit(X, y)
    return gs.best_estimator_, str(gs.best_params_)


done = set(pd.read_csv(RES)["disease"]) if os.path.exists(RES) else set()
t_all = time.time()
for dis in DISEASES:
    if dis in done:
        print(f"[skip] {dis}", flush=True); continue
    iids = np.array([i for i in ph.index[ph[dis].isin([0, 1])] if i in ng.index])
    y = ph.loc[iids, dis].astype(int).values
    ex = set(str(EXCL[dis]).split(";")); assert ex <= set(NGCOLS)
    prim = [c for c in NGCOLS if c not in ex]
    ng_p = ng.loc[iids, prim].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(float)
    g_own = prs.loc[iids, COMP[dis]].values
    g_all = prs.loc[iids, TRAITS].values
    sets = {"nongenetic": ng_p, "nongenetic_prs": np.hstack([ng_p, g_own]), "prs14": np.hstack([ng_p, g_all])}
    print(f"\n===== {dis}: N={len(y)}, cases={y.sum()}, own prs={COMP[dis]} =====", flush=True)
    rows, preds, imps = [], [], []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        t0 = time.time()
        pf = pd.DataFrame(dict(disease=dis, fold=k, IID=iids[te], y=y[te]))
        for name, X in sets.items():
            mdl, par = lgbm(X[tr], y[tr])
            thr = youden_threshold(y[tr], mdl.predict_proba(X[tr])[:, 1])
            p = mdl.predict_proba(X[te])[:, 1]
            pf[f"p_{name}"] = p
            rows.append(dict(disease=dis, fold=k, model=name, n_feat=X.shape[1], auroc=roc_auc_score(y[te], p),
                             auprc=average_precision_score(y[te], p), brier=brier_score_loss(y[te], p),
                             threshold=thr, params=par))
            if name == "prs14":
                gain = mdl.booster_.feature_importance("gain")
                tot = gain.sum()
                order = (-gain).argsort().argsort() + 1
                for j, t in enumerate(TRAITS):
                    c = len(prim) + j
                    imps.append(dict(disease=dis, fold=k, prs=t, own=t in COMP[dis], gain=gain[c],
                                     gain_share=gain[c] / tot if tot else np.nan, rank_all=int(order[c]),
                                     n_feat=X.shape[1]))
        preds.append(pf)
        au = {r["model"]: (r["auroc"], r["threshold"]) for r in rows if r["fold"] == k}
        print(f"  fold {k}: " + "  ".join(f"{m} {a:.3f} (thr {t:.2f})" for m, (a, t) in au.items())
              + f"  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False, lineterminator="\n")
    pd.concat(preds).to_csv(PRED, mode="a", header=not os.path.exists(PRED), index=False, lineterminator="\n")
    pd.DataFrame(imps).to_csv(IMP, mode="a", header=not os.path.exists(IMP), index=False, lineterminator="\n")
    print(f"  saved; elapsed {(time.time()-t_all)/60:.1f} min", flush=True)
print("\nDONE", flush=True)
