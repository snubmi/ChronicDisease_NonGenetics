import os, subprocess, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from lightgbm import LGBMClassifier
import shap

PLINK = "plink2"
BFILE = "Data/genotype"
PHENO = "Data/phenotype.txt"
COVAR = "Data/covariates.txt"
NONGEN = "Data/nongenetic.csv"

DISEASES = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia",
            "Liver_Dysfunction", "Hypertension", "CKD", "COPD"]
CODINGS = ["major_presence", "minor_presence", "minor_count"]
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

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="Results/genotype_coding")
ap.add_argument("--diseases", nargs="+", default=DISEASES)
ap.add_argument("--threads", type=int, default=8)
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


def fit_eval(Xtr, ytr, Xte, yte, n_ng=None):
    gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                      GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring="roc_auc", n_jobs=4)
    gs.fit(Xtr, ytr)
    model = gs.best_estimator_
    thr = youden(ytr, model.predict_proba(Xtr)[:, 1])
    pte = model.predict_proba(Xte)[:, 1]
    res = {"auroc": roc_auc_score(yte, pte), "f1": f1_score(yte, (pte >= thr).astype(int)),
           "genetic_shap_pct": np.nan, "genetic_shap_pct_all": np.nan, "n_variants_top500": np.nan, "n_variants_in99": np.nan,
           "n_nongenetic_in99": np.nan}
    if n_ng is not None:
        sv = shap.TreeExplainer(model).shap_values(Xte)
        if isinstance(sv, list):
            sv = sv[1]
        df = pd.DataFrame({"msh": np.abs(sv).mean(axis=0)})
        df["snp"] = np.arange(len(df)) >= n_ng
        t500 = df.nlargest(500, "msh")
        res["genetic_shap_pct"] = 100 * t500.loc[t500.snp, "msh"].sum() / t500["msh"].sum()
        res["genetic_shap_pct_all"] = 100 * df.loc[df.snp, "msh"].sum() / df["msh"].sum()
        res["n_variants_top500"] = int(t500.snp.sum())
        ds = df.sort_values("msh", ascending=False)
        keep = ds[(ds["msh"].cumsum() / ds["msh"].sum()) <= 0.99]
        res["n_variants_in99"] = int(keep.snp.sum())
        res["n_nongenetic_in99"] = int((~keep.snp).sum())
    return res


t0 = time.time()
for dis in args.diseases:
    assert dis in DISEASES, dis
    outcsv = f"{OUT}/genotype_coding_{dis}.csv"
    rows = []
    NGCOLS = [c for c in NGCOLS_ALL if c not in set(PRIMARY[dis])]
    sub = ph[["IID", dis]].dropna()
    sub = sub[sub[dis].isin([0, 1])]
    sub = sub[sub["IID"].isin(ng.index)]
    iids = sub["IID"].values
    y = sub[dis].astype(int).values
    Xng = ng.loc[iids, NGCOLS].apply(pd.to_numeric, errors="coerce").fillna(0)
    print(f"\n===== {dis}: N={len(y)}, cases={int(y.sum())}, nongenetic={len(NGCOLS)} =====", flush=True)
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        tag = f"{dis}_cc_f{k}"
        tt = time.time()
        tr_i, te_i = iids[tr], iids[te]
        variants = gwas_top(dis, tr_i, tag)
        C = allele_counts(variants, np.concatenate([tr_i, te_i]), tag) if variants else None
        if C is None:
            print(f"  fold {k}: no genotype matrix", flush=True)
            continue
        gcols = list(C.columns)
        for coding in CODINGS:
            Gm = code(C, coding)
            Gtr, Gte = Gm.loc[tr_i].values, Gm.loc[te_i].values
            const = int((Gm.loc[tr_i].nunique() <= 1).sum())
            minfrac = float(np.minimum(Gm.loc[tr_i].eq(0).mean(), 1 - Gm.loc[tr_i].eq(0).mean()).median())
            r = fit_eval(Gtr, y[tr], Gte, y[te])
            rows.append({"disease": dis, "fold": k, "coding": coding, "model": "genetic", "n_variants": len(gcols),
                         "n_constant_train": const, "median_minor_class_frac": round(minfrac, 4), **r})
            r = fit_eval(np.hstack([Xng.loc[tr_i].values, Gtr]), y[tr], np.hstack([Xng.loc[te_i].values, Gte]), y[te],
                         n_ng=len(NGCOLS))
            rows.append({"disease": dis, "fold": k, "coding": coding, "model": "integrated", "n_variants": len(gcols),
                         "n_constant_train": const, "median_minor_class_frac": round(minfrac, 4), **r})
        pd.DataFrame(rows).to_csv(outcsv, index=False)
        print(f"  fold {k} done ({time.time() - tt:.0f}s, {len(gcols)} variants; elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)

print(f"\nDone ({(time.time() - t0) / 60:.1f} min)", flush=True)
