import os, sys, time
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "control_analyses"); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "folds.csv")

COMP = {"Obesity": ["BMI"], "Abdominal_Obesity": ["Waist"], "Diabetes": ["HbA1c", "FastingGlucose"],
        "Dyslipidemia": ["LDLC", "HDLC", "TC"], "Hypertriglyceridemia": ["TG"], "Liver_Dysfunction": ["ALT", "AST"],
        "Hypertension": ["SBP", "DBP"], "CKD": ["Creatinine"], "COPD": ["FEV1FVC"]}
TRAITS = sorted({t for v in COMP.values() for t in v})
SEEDS = [42, 1, 2, 3, 4]
PC_SEED = 42
LGB_GRID = {"learning_rate": [0.005, 0.01], "n_estimators": [200, 500], "num_leaves": [31, 63]}
PCS = [f"PC{i}" for i in range(1, 11)]

ph = pd.read_csv(os.path.join(IN, "phenotype.txt"), sep="\t", dtype=str)
ph["IID"] = ph["IID"].astype(str)
for c in list(COMP) + ["Age", "Sex"]:
    ph[c] = pd.to_numeric(ph[c], errors="coerce")
ph = ph.set_index("IID")
cov = pd.read_csv(os.path.join(IN, "covariates.txt"), sep="\t", dtype={"IID": str}).set_index("IID")
ng = pd.read_csv(os.path.join(IN, "nongenetic.csv"))
ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS = [c for c in ng.columns if c != "Korea4K_ID"]
EXCL = pd.read_csv(os.path.join(ROOT, "Results", "nested_cv", "nongenetic_noselfreport.csv")).set_index("disease")["excluded_primary"]

prs = {}
for t in TRAITS:
    s = pd.read_csv(os.path.join(PRS, f"prscs_{t}.sscore"), sep="\t", dtype={"IID": str}).set_index("IID")
    prs[f"prscs_{t}"] = s["SCORE1_SUM"]
prs = pd.DataFrame(prs)
assert prs.notna().all().all() and len(prs) == 2317
print(f"[setup] pheno {len(ph)}, covar {len(cov)}, non-genetic {len(NGCOLS)}, prs {prs.shape}, threads {NT}", flush=True)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def lgbm(X, y):
    gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                      LGB_GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=NT)
    gs.fit(X, y)
    return gs.best_estimator_, str(gs.best_params_)


def metrics(y, p):
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p))


done = set()
if os.path.exists(RES):
    d0 = pd.read_csv(RES)
    done = set(zip(d0["seed"], d0["disease"]))
t_all = time.time()
for seed in SEEDS:
    for dis in COMP:
        if (seed, dis) in done:
            print(f"[skip] seed {seed} {dis}", flush=True); continue
        y_all = ph[dis]
        iids = np.array([i for i in ph.index[y_all.isin([0, 1])] if i in ng.index])
        y = ph.loc[iids, dis].astype(int).values
        ex = set(str(EXCL[dis]).split(";")); assert ex <= set(NGCOLS)
        prim = [c for c in NGCOLS if c not in ex]
        base = ph.loc[iids, ["Age", "Sex"]].values.astype(float)
        pc = cov.loc[iids, PCS].values.astype(float)
        g_cs = prs.loc[iids, [f"prscs_{t}" for t in COMP[dis]]].values
        ng_p = ng.loc[iids, prim].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(float)
        sets = {
            "age_sex": ("logit", base), "age_sex_pc": ("logit", np.hstack([base, pc])),
            "age_sex_prs": ("logit", np.hstack([base, g_cs, pc])), "prs_only": ("logit", g_cs),
            "nongenetic": ("lgbm", ng_p), "nongenetic_prs": ("lgbm", np.hstack([ng_p, g_cs])),
        }
        if seed == PC_SEED:
            sets["nongenetic_pc"] = ("lgbm", np.hstack([ng_p, pc]))
            sets["nongenetic_prs_pc"] = ("lgbm", np.hstack([ng_p, g_cs, pc]))
        print(f"\n===== seed {seed} {dis}: N={len(y)}, cases={y.sum()}, prs={COMP[dis]}, primary features={len(prim)} =====",
              flush=True)
        rows = []
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
            t0 = time.time()
            for name, (kind, X) in sets.items():
                if kind == "logit":
                    mdl, par = logit().fit(X[tr], y[tr]), ""
                else:
                    mdl, par = lgbm(X[tr], y[tr])
                p = mdl.predict_proba(X[te])[:, 1]
                rows.append(dict(seed=seed, disease=dis, fold=k, model=name, n_feat=X.shape[1], **metrics(y[te], p),
                                 params=par))
            print(f"  fold {k} done ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False, lineterminator="\n")
        print(f"  saved; elapsed {(time.time()-t_all)/60:.1f} min", flush=True)
print("\nDONE", flush=True)
