import os, subprocess, time
import numpy as np, pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from lightgbm import LGBMClassifier

PLINK  = "plink2"
BFILE  = "Data/genotype"
PHENO  = "Data/phenotype.txt"
COVAR  = "Data/covariates.txt"
COVNAME= "Age,Age_sq,BMI,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10"
WORK   = "Results/nested_cv"
NTRIAL = 10
DISEASE= "CKD"
os.makedirs(WORK, exist_ok=True)

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

ph = pd.read_csv(PHENO, sep="\t", dtype={"FID":str,"IID":str})
ph = ph[["FID","IID",DISEASE]].copy()
ph[DISEASE] = pd.to_numeric(ph[DISEASE], errors="coerce")
mask = ph[DISEASE].isin([0,1])
d = ph[mask].reset_index(drop=True)
n, ncase = len(d), int((d[DISEASE]==1).sum())
print(f"[setup] {DISEASE}: N={n}, cases={ncase}, controls={n-ncase}", flush=True)

results = []
for t in range(NTRIAL):
    t0 = time.time()
    rng = np.random.default_rng(t)
    yshuf = rng.permutation(d[DISEASE].values.astype(int))

    pfile = f"{WORK}/perm_{t}.pheno"
    pd.DataFrame({"FID":d.FID,"IID":d.IID,DISEASE:yshuf}).to_csv(pfile, sep="\t", index=False)

    out = f"{WORK}/gwas_{t}"
    cmd = (f"{PLINK} --bfile {BFILE} --pheno {pfile} --pheno-name {DISEASE} "
           f"--covar {COVAR} --covar-name {COVNAME} --covar-variance-standardize "
           f"--glm hide-covar sex --ci 0.95 --require-pheno --1 "
           f"--memory 16000 --threads 8 --out {out}")
    r = sh(cmd)
    gfile = f"{out}.{DISEASE}.glm.logistic.hybrid"
    if not os.path.exists(gfile):
        print(f"[trial {t}] GWAS failed:\n{r.stderr[-800:]}", flush=True); continue

    g = pd.read_csv(gfile, sep="\t")
    g = g[g["TEST"]=="ADD"]
    for c in ["L95","U95","P"]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.dropna(subset=["L95","U95","P"])
    g = g[(g["L95"]-1)*(g["U95"]-1) > 0]
    top = g.sort_values("P").head(1000)["ID"].tolist()
    idfile = f"{WORK}/top_{t}.txt"; open(idfile,"w").write("\n".join(top))

    kfile = f"{WORK}/keep_{t}.txt"; d[["FID","IID"]].to_csv(kfile, sep="\t", index=False, header=False)
    raw = f"{WORK}/geno_{t}"
    r2 = sh(f"{PLINK} --bfile {BFILE} --extract {idfile} --keep {kfile} "
            f"--export A --memory 16000 --threads 8 --out {raw}")
    rawfile = f"{raw}.raw"
    if not os.path.exists(rawfile):
        print(f"[trial {t}] extract failed:\n{r2.stderr[-600:]}", flush=True); continue
    G = pd.read_csv(rawfile, sep="\t", dtype={"IID": str})
    Gm = G.merge(d[["IID",DISEASE]].assign(_ys=yshuf), on="IID", how="inner")
    feat = [c for c in G.columns if c not in ("FID","IID","PAT","MAT","SEX","PHENOTYPE")]
    X = (Gm[feat].fillna(0).values > 0).astype(int)
    y = Gm["_ys"].values.astype(int)

    lgbm = LGBMClassifier(is_unbalance=True, random_state=0, n_estimators=200,
                          learning_rate=0.01, num_leaves=31, verbose=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    auroc = cross_val_score(lgbm, X, y, cv=cv, scoring="roc_auc", n_jobs=5).mean()
    dt = time.time()-t0
    results.append(auroc)
    print(f"[trial {t}] nvar={len(feat)} shuffled-label CV AUROC = {auroc:.3f}  ({dt:.0f}s)", flush=True)

res = np.array(results)
print("\nCKD label permutation", flush=True)
print(f"trials: {[f'{a:.3f}' for a in res]}", flush=True)
if len(res):
    print(f"mean AUROC = {res.mean():.3f}   95% CI [{np.percentile(res,2.5):.3f}, {np.percentile(res,97.5):.3f}]", flush=True)
pd.DataFrame({"trial":range(len(res)),"auroc_shuffled":res}).to_csv(f"{WORK}/permutation_ckd_results.csv", index=False)
print(f"saved: {WORK}/permutation_ckd_results.csv", flush=True)
