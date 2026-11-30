import os, subprocess, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, confusion_matrix
from lightgbm import LGBMClassifier
import shap

PLINK = "plink2"
BFILE = "Data/genotype"
PHENO = "Data/phenotype.txt"
COVAR = "Data/covariates.txt"
NONGEN = "Data/nongenetic.csv"

DISEASES = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia",
            "Liver_Dysfunction", "Hypertension", "CKD", "COPD"]
PC = ",".join(f"PC{i}" for i in range(1, 11))
covname = lambda d: (f"Age,Age_sq,{PC}" if d == "Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID = {"learning_rate": [0.005, 0.01], "n_estimators": [200, 500], "num_leaves": [31, 63]}
PRIMARY = {
    "Obesity": ["Cat_D2_23"],
    "Abdominal_Obesity": ["Cat_D2_23"],
    "Diabetes": ["Cat_D2_5", "Cat_D2_6", "Cat_D5_2", "Cat_D14"],
    "Dyslipidemia": ["Cat_D2_12", "Cat_D14"],
    "Hypertriglyceridemia": ["Cat_D2_13", "Cat_D2_12", "Cat_D14"],
    "Liver_Dysfunction": ["Cat_D9_22", "Cat_D9_23", "Cat_D9_25", "Cat_D9_24"],
    "Hypertension": ["Cat_D6_1", "Cat_D5_3", "Cat_D14"],
    "CKD": ["Cat_D10_4", "Cat_D10_3"],
    "COPD": ["Cat_D7_14", "Cat_D7_12"],
}

CATS = ["PC","PA","SK","DH","SL","B","M","S","K","P","H","T","A","D","F","W"]
COLS = ["B","PC","PA","M","S","K","P","H","SK","T","DH","SL","A","D","F","W"]


def cat_of(f):
    import re
    s = re.sub(r"^(Int|Cat|Con)_", "", str(f))
    for c in CATS:
        if re.match(rf"^{c}(\d|$|\.|_)", s):
            return c
    return None


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="Results/category_shap")
ap.add_argument("--diseases", nargs="+", default=DISEASES)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
TMP = os.path.join(OUT, "tmp")
os.makedirs(TMP, exist_ok=True)


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True)


def youden(y, p):
    bt, bj = 0.5, -1
    for t in np.linspace(0, 1, 100):
        tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if tp + fn else 0
        sp = tn / (tn + fp) if tn + fp else 0
        if tpr + sp - 1 > bj:
            bj, bt = tpr + sp - 1, t
    return bt


def gwas_top(dis, train_iids, tag):
    keep = f"{TMP}/{tag}.keep"
    pd.DataFrame({"FID": train_iids, "IID": train_iids}).to_csv(keep, sep="\t", index=False, header=False)
    out = f"{TMP}/{tag}.g"
    sh(f"{PLINK} --bfile {BFILE} --keep {keep} --pheno {PHENO} --pheno-name {dis} --covar {COVAR} "
       f"--covar-name {covname(dis)} --covar-variance-standardize --glm hide-covar sex --ci 0.95 "
       f"--require-pheno --1 --memory 16000 --threads {args.threads} --out {out}")
    gf = f"{out}.{dis}.glm.logistic.hybrid"
    if not os.path.exists(gf):
        return []
    sm = f"{out}.s"
    sh(f"awk -F'\\t' '$11==\"ADD\"{{print $3\"\\t\"$15\"\\t\"$16\"\\t\"$18}}' {gf} > {sm}")
    s = pd.read_csv(sm, sep="\t", names=["ID", "L95", "U95", "P"])
    for c in ["L95", "U95", "P"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s = s.dropna()
    s = s[(s["L95"] - 1) * (s["U95"] - 1) > 0]
    top = s.sort_values("P").head(1000)["ID"].tolist()
    for f in (gf, sm, f"{out}.log", keep):
        try:
            os.remove(f)
        except OSError:
            pass
    return top


def allele_counts(ids, iids, tag):
    idf = f"{TMP}/{tag}.i"
    open(idf, "w").write("\n".join(ids))
    keep = f"{TMP}/{tag}.gk"
    pd.DataFrame({"FID": iids, "IID": iids}).to_csv(keep, sep="\t", index=False, header=False)
    out = f"{TMP}/{tag}.r"
    sh(f"{PLINK} --bfile {BFILE} --extract {idf} --keep {keep} --export A --memory 16000 --threads {args.threads} --out {out}")
    raw = f"{out}.raw"
    if not os.path.exists(raw):
        return None
    G = pd.read_csv(raw, sep="\t")
    G["IID"] = G["IID"].astype(str)
    feat = [c for c in G.columns if c not in ("FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE")]
    C = G.set_index("IID")[feat]
    for f in (raw, f"{out}.log", idf, keep):
        try:
            os.remove(f)
        except OSError:
            pass
    return C


def code(C, how):
    if how == "major_presence":
        return (C.fillna(0) > 0).astype(int)
    alt = 2 - C
    if how == "minor_presence":
        return (alt.fillna(0) > 0).astype(int)
    if how == "minor_count":
        return alt.fillna(0).astype(int)
    raise ValueError(how)


ph = pd.read_csv(PHENO, sep="\t", dtype=str)
for d in DISEASES:
    ph[d] = pd.to_numeric(ph[d], errors="coerce")
ph["IID"] = ph["IID"].astype(str)
ng = pd.read_csv(NONGEN)
ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS_ALL = [c for c in ng.columns if c != "Korea4K_ID"]


t0 = time.time()
for dis in args.diseases:
    assert dis in DISEASES, dis
    feat_rows, fold_rows = [], []
    NGCOLS = [c for c in NGCOLS_ALL if c not in set(PRIMARY[dis])]
    sub = ph[["IID", dis]].dropna()
    sub = sub[sub[dis].isin([0, 1])]
    sub = sub[sub["IID"].isin(ng.index)]
    iids = sub["IID"].values
    y = sub[dis].astype(int).values
    Xng = ng.loc[iids, NGCOLS].apply(pd.to_numeric, errors="coerce").fillna(0)
    cats = [cat_of(c) for c in NGCOLS]
    print(f"\n===== {dis}: N={len(y)}, cases={int(y.sum())}, nongenetic={len(NGCOLS)}, uncategorized={sum(c is None for c in cats)} =====", flush=True)
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        tag = f"{dis}_cs_f{k}"
        tt = time.time()
        tr_i, te_i = iids[tr], iids[te]
        variants = gwas_top(dis, tr_i, tag)
        C = allele_counts(variants, np.concatenate([tr_i, te_i]), tag) if variants else None
        if C is None:
            print(f"  fold {k}: no genotype matrix", flush=True)
            continue
        Gm = code(C, "major_presence")
        Xtr = np.hstack([Xng.loc[tr_i].values, Gm.loc[tr_i].values])
        Xte = np.hstack([Xng.loc[te_i].values, Gm.loc[te_i].values])
        gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                          GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=4)
        gs.fit(Xtr, y[tr])
        model = gs.best_estimator_
        pte = model.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(y[te], pte)
        sv = shap.TreeExplainer(model).shap_values(Xte)
        if isinstance(sv, list):
            sv = sv[1]
        msh = np.abs(sv).mean(axis=0)
        n_ng = len(NGCOLS)
        snp = np.arange(len(msh)) >= n_ng
        order = np.argsort(-msh, kind="stable")
        cum = np.cumsum(msh[order]) / msh.sum()
        in99 = np.zeros(len(msh), bool)
        in99[order[cum <= 0.99]] = True
        for j in range(n_ng):
            feat_rows.append({"disease": dis, "fold": k, "feature": NGCOLS[j], "cat": cats[j],
                              "mean_abs_shap": msh[j], "in99": bool(in99[j])})
        fold_rows.append({"disease": dis, "fold": k, "auroc": auc, "n_variants": int(snp.sum()),
                          "genetic_mass": float(msh[snp].sum()), "nongenetic_mass": float(msh[~snp].sum()),
                          "n_nongenetic_in99": int((in99 & ~snp).sum()), "n_variants_in99": int((in99 & snp).sum())})
        pd.DataFrame(feat_rows).to_csv(f"{OUT}/feature_shap_{dis}.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(f"{OUT}/fold_summary_{dis}.csv", index=False)
        print(f"  fold {k}: AUROC={auc:.3f} ({time.time() - tt:.0f}s; elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)

print(f"\nDone ({(time.time() - t0) / 60:.1f} min)", flush=True)
