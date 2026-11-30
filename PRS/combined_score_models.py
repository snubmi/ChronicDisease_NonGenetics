import os, sys, time, warnings
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
PRS = os.path.join(ROOT, "Results", "prs_scoring", "scores")
OUT = os.path.join(ROOT, "Results", "combined_score"); os.makedirs(OUT, exist_ok=True)
RES, COEF = os.path.join(OUT, "folds.csv"), os.path.join(OUT, "coefs.csv")
REF = pd.read_csv(os.path.join(ROOT, "Results", "prs14_models", "folds.csv"))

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


def lgbm(X, y):
    gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                      LGB_GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=NT)
    gs.fit(X, y)
    return gs.best_estimator_, str(gs.best_params_)


def enet(Z, y):
    m = LogisticRegressionCV(Cs=10, solver="saga", l1_ratios=(0.5,), scoring="neg_log_loss",
                             cv=StratifiedKFold(4, shuffle=True, random_state=0), max_iter=5000, random_state=0,
                             use_legacy_attributes=True, n_jobs=NT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(Z, y)
    return m


def combined_score(G_tr, y_tr, G_te):
    mu, sd = G_tr.mean(0), G_tr.std(0)
    Ztr, Zte = (G_tr - mu) / sd, (G_te - mu) / sd
    full = enet(Ztr, y_tr)
    s_te = full.decision_function(Zte)
    s_tr = np.full(len(y_tr), np.nan)
    for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(Ztr, y_tr):
        mu2, sd2 = G_tr[a].mean(0), G_tr[a].std(0)
        s_tr[b] = enet((G_tr[a] - mu2) / sd2, y_tr[a]).decision_function((G_tr[b] - mu2) / sd2)
    assert not np.isnan(s_tr).any()
    return s_tr, s_te, full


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
    g_all = prs.loc[iids, TRAITS].values
    print(f"\n===== {dis}: N={len(y)}, cases={y.sum()}, own prs={COMP[dis]} =====", flush=True)
    rows, coefs = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        t0 = time.time()
        mdl, par = lgbm(ng_p[tr], y[tr])
        p = mdl.predict_proba(ng_p[te])[:, 1]
        a_c = roc_auc_score(y[te], p)
        ref = REF[(REF.disease == dis) & (REF.fold == k) & (REF.model == "nongenetic")]["auroc"].values
        assert len(ref) == 1 and abs(ref[0] - a_c) < 1e-9, (dis, k, a_c, ref)
        s_tr, s_te, full = combined_score(g_all[tr], y[tr], g_all[te])
        Xtr, Xte = np.hstack([ng_p[tr], s_tr[:, None]]), np.hstack([ng_p[te], s_te[:, None]])
        mdl, par = lgbm(Xtr, y[tr])
        p = mdl.predict_proba(Xte)[:, 1]
        gain = mdl.booster_.feature_importance("gain")
        rank = int(((-gain).argsort().argsort() + 1)[-1])
        b = full.coef_.ravel()
        rows.append(dict(disease=dis, fold=k, model="combined_score", n_feat=Xtr.shape[1], auroc=roc_auc_score(y[te], p),
                         auprc=average_precision_score(y[te], p), brier=brier_score_loss(y[te], p),
                         auroc_nongenetic_check=a_c, auroc_score_only=roc_auc_score(y[te], s_te), enet_C=float(full.C_[0]),
                         n_nonzero=int((b != 0).sum()), score_rank=rank,
                         score_gain_share=float(gain[-1] / gain.sum()) if gain.sum() else np.nan, params=par))
        for t, v in zip(TRAITS, b):
            coefs.append(dict(disease=dis, fold=k, prs=t, own=t in COMP[dis], coef=float(v)))
        print(f"  fold {k}: nongenetic {a_c:.3f} (same as prs14_models.py)  combined_score {rows[-1]['auroc']:.3f}  score-only "
              f"{rows[-1]['auroc_score_only']:.3f}  nonzero {rows[-1]['n_nonzero']}/14  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RES, mode="a", header=not os.path.exists(RES), index=False, lineterminator="\n")
    pd.DataFrame(coefs).to_csv(COEF, mode="a", header=not os.path.exists(COEF), index=False, lineterminator="\n")
    print(f"  saved; elapsed {(time.time()-t_all)/60:.1f} min", flush=True)
print("\nDONE", flush=True)
