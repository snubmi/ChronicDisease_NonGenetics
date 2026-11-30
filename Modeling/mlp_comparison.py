import os, sys, time, itertools
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier
torch.set_num_threads(NT)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "Data")
OUT = os.path.join(ROOT, "Results", "mlp"); os.makedirs(OUT, exist_ok=True)
PHENO = os.path.join(IN, "phenotype.txt")
NONGEN = os.path.join(IN, "nongenetic.csv")
FEATSET = os.environ.get("FEATSET", "primary")
assert FEATSET in ("primary", "all"), FEATSET
RES = os.path.join(OUT, f"folds_{FEATSET}.csv")
PRED = os.path.join(OUT, f"preds_{FEATSET}.csv")
EXCL = pd.read_csv(os.path.join(ROOT, "Results", "nested_cv", "nongenetic_noselfreport.csv")).set_index("disease")["excluded_primary"]

ALL = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia",
       "Liver_Dysfunction", "Hypertension", "CKD", "COPD"]
DISEASES = sys.argv[2:] or ALL
LGB_GRID = {"learning_rate": [0.005, 0.01], "n_estimators": [200, 500], "num_leaves": [31, 63]}
MLP_GRID = [dict(layers=l, width=w, dropout=d) for l, w, d in itertools.product([2, 3], [128, 256], [0.1, 0.3])]
SEEDS = [0, 1, 2]

ph = pd.read_csv(PHENO, sep="\t", dtype=str)
for d in ALL: ph[d] = pd.to_numeric(ph[d], errors="coerce")
ph["IID"] = ph["IID"].astype(str)
ng = pd.read_csv(NONGEN); ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS = [c for c in ng.columns if c != "Korea4K_ID"]
print(f"[setup] non-genetic features: {len(NGCOLS)}; pheno rows: {len(ph)}; threads {NT}", flush=True)

def make_net(p, k):
    layers, d_in = [], k
    for _ in range(p["layers"]):
        layers += [nn.Linear(d_in, p["width"]), nn.ReLU(), nn.Dropout(p["dropout"])]
        d_in = p["width"]
    layers.append(nn.Linear(d_in, 1))
    return nn.Sequential(*layers)

def fit_predict(Xtr, ytr, Xte, p, seed, max_epoch=200, patience=20):
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=seed)
    mu = Xa.mean(0); sd = Xa.std(0); sd[sd == 0] = 1
    f = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    ta, tv, tt = f(Xa), f(Xv), f(Xte)
    ya_t = torch.tensor(ya, dtype=torch.float32)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = make_net(p, Xtr.shape[1])
    pw = torch.tensor((len(ya) - ya.sum()) / max(ya.sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait = -1, None, 0
    for ep in range(max_epoch):
        net.train()
        for idx in torch.randperm(len(ta), generator=g).split(128):
            opt.zero_grad(); loss_fn(net(ta[idx]).squeeze(1), ya_t[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): pv = net(tv).squeeze(1).numpy()
        au = roc_auc_score(yv, pv) if 0 < yv.sum() < len(yv) else 0.5
        if au > best + 1e-4: best, wait, best_state = au, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(tt).squeeze(1)).numpy()

def mlp_select(Xtr, ytr):
    inner = StratifiedKFold(4, shuffle=True, random_state=0)
    scores = []
    for p in MLP_GRID:
        s = [roc_auc_score(ytr[b], fit_predict(Xtr[a], ytr[a], Xtr[b], p, seed=0)) for a, b in inner.split(Xtr, ytr)]
        scores.append(np.mean(s))
    return MLP_GRID[int(np.argmax(scores))], max(scores)

def metrics(y, p, w):
    pa = p / (p + w * (1 - p))
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), brier_adj=brier_score_loss(y, pa), prev=y.mean())

done = set(pd.read_csv(RES)["disease"]) if os.path.exists(RES) else set()
t_all = time.time()
for dis in DISEASES:
    if dis in done: print(f"[skip] {dis} already done", flush=True); continue
    sub = ph[["IID", dis]].dropna(); sub = sub[sub[dis].isin([0, 1])]
    sub = sub[sub["IID"].isin(ng.index)]
    iids = sub["IID"].values; y = sub[dis].astype(int).values
    cols = NGCOLS
    if FEATSET == "primary":
        ex = set(str(EXCL[dis]).split(";"))
        assert ex <= set(NGCOLS), ex - set(NGCOLS)
        cols = [c for c in NGCOLS if c not in ex]
    X = ng.loc[iids, cols].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float64)
    print(f"\n===== {dis}: N={len(y)}, cases={int(y.sum())}, features={len(cols)} =====", flush=True)
    rows, preds = [], []
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        t0 = time.time()
        w = (len(tr) - y[tr].sum()) / y[tr].sum()
        gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                          LGB_GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0),
                          scoring="roc_auc", n_jobs=NT)
        gs.fit(X[tr], y[tr])
        pc = gs.best_estimator_.predict_proba(X[te])[:, 1]
        rows.append(dict(disease=dis, fold=k, model="nongenetic_lightgbm", **metrics(y[te], pc, w),
                         params=str(gs.best_params_), inner_auroc=gs.best_score_))
        p, sc = mlp_select(X[tr], y[tr])
        pe = np.mean([fit_predict(X[tr], y[tr], X[te], p, seed=s) for s in SEEDS], axis=0)
        rows.append(dict(disease=dis, fold=k, model="nongenetic_mlp", **metrics(y[te], pe, w),
                         params=str(p), inner_auroc=sc))
        preds.append(pd.DataFrame(dict(disease=dis, fold=k, IID=iids[te], y=y[te], p_nongenetic_lightgbm=pc, p_nongenetic_mlp=pe, w=w)))
        print(f"  fold {k}: LightGBM {rows[-2]['auroc']:.3f}  MLP {rows[-1]['auroc']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES, mode="a", header=not os.path.exists(RES), index=False, lineterminator="\n")
    pd.concat(preds).to_csv(PRED, mode="a", header=not os.path.exists(PRED), index=False, lineterminator="\n")
    print(f"  saved; elapsed {(time.time()-t_all)/60:.1f} min", flush=True)
print("\nDONE", flush=True)
