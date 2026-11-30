import os, subprocess, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from lightgbm import LGBMClassifier

PLINK = "plink2"
BFILE = "Data/genotype"
PHENO = "Data/phenotype.txt"
COVAR = "Data/covariates.txt"
NONGEN= "Data/nongenetic.csv"
WORK  = "Results/nested_cv"
os.makedirs(WORK, exist_ok=True)

DISEASES = ["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia",
            "Liver_Dysfunction","Hypertension","CKD","COPD"]
PC = ",".join(f"PC{i}" for i in range(1,11))
def covname(dis):
    return (f"Age,Age_sq,{PC}" if dis=="Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID = {"learning_rate":[0.005,0.01], "n_estimators":[200,500], "num_leaves":[31,63]}

def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True)

def youden_threshold(y, p):
    best_t, best_j = 0.5, -1
    for t in np.linspace(0,1,100):
        yp = (p>=t).astype(int)
        tn,fp,fn,tp = confusion_matrix(y, yp, labels=[0,1]).ravel()
        tpr = tp/(tp+fn) if (tp+fn)>0 else 0
        spec= tn/(tn+fp) if (tn+fp)>0 else 0
        j = tpr+spec-1
        if j>best_j: best_j, best_t = j, t
    return best_t

ph = pd.read_csv(PHENO, sep="\t", dtype=str)
for d in DISEASES: ph[d] = pd.to_numeric(ph[d], errors="coerce")
ph["IID"] = ph["IID"].astype(str)
ng = pd.read_csv(NONGEN); ng["Korea4K_ID"] = ng["Korea4K_ID"].astype(str)
ng = ng.set_index("Korea4K_ID")
NGCOLS = [c for c in ng.columns if c!="Korea4K_ID"]
print(f"[setup] non-genetic features: {len(NGCOLS)}; pheno rows: {len(ph)}", flush=True)

def gwas_select(dis, train_iids, tag):
    keep = f"{WORK}/{tag}.keep"
    pd.DataFrame({"FID":train_iids,"IID":train_iids}).to_csv(keep, sep="\t", index=False, header=False)
    out = f"{WORK}/{tag}.gwas"
    cmd = (f"{PLINK} --bfile {BFILE} --keep {keep} --pheno {PHENO} --pheno-name {dis} "
           f"--covar {COVAR} --covar-name {covname(dis)} --covar-variance-standardize "
           f"--glm hide-covar sex --ci 0.95 --require-pheno --1 --memory 16000 --threads 8 --out {out}")
    r = sh(cmd)
    gf = f"{out}.{dis}.glm.logistic.hybrid"
    if not os.path.exists(gf):
        print(f"  [!] GWAS failed {tag}: {r.stderr[-300:]}", flush=True); return []
    small = f"{out}.sel.tsv"
    sh(f"awk -F'\\t' '$11==\"ADD\"{{print $3\"\\t\"$15\"\\t\"$16\"\\t\"$18}}' {gf} > {small}")
    s = pd.read_csv(small, sep="\t", names=["ID","L95","U95","P"])
    for c in ["L95","U95","P"]: s[c]=pd.to_numeric(s[c],errors="coerce")
    s = s.dropna()
    s = s[(s["L95"]-1)*(s["U95"]-1) > 0]
    top = s.sort_values("P").head(1000)["ID"].tolist()
    for f in (gf, small, f"{out}.log"):
        try: os.remove(f)
        except: pass
    return top

def geno_matrix(variant_ids, iids, tag):
    idf = f"{WORK}/{tag}.ids"; open(idf,"w").write("\n".join(variant_ids))
    keep= f"{WORK}/{tag}.gkeep"; pd.DataFrame({"FID":iids,"IID":iids}).to_csv(keep,sep="\t",index=False,header=False)
    out = f"{WORK}/{tag}.geno"
    sh(f"{PLINK} --bfile {BFILE} --extract {idf} --keep {keep} --export A --memory 16000 --threads 8 --out {out}")
    raw = f"{out}.raw"
    if not os.path.exists(raw): return None
    G = pd.read_csv(raw, sep="\t")
    G["IID"] = G["IID"].astype(str)
    feat = [c for c in G.columns if c not in ("FID","IID","PAT","MAT","SEX","PHENOTYPE")]
    M = G.set_index("IID")[feat].fillna(0)
    M = (M>0).astype(int)
    for f in (raw, f"{out}.log", idf, keep):
        try: os.remove(f)
        except: pass
    return M

rows = []
outpath = f"{WORK}/nested_cv_results.csv"
t_start = time.time()
for dis in DISEASES:
    sub = ph[["IID",dis]].dropna()
    sub = sub[sub[dis].isin([0,1])]
    sub = sub[sub["IID"].isin(ng.index)]
    iids = sub["IID"].values
    y = sub[dis].astype(int).values
    Xng_all = ng.loc[iids, NGCOLS].apply(pd.to_numeric, errors="coerce").fillna(0).values
    ncase = int(y.sum())
    print(f"\n===== {dis}: N={len(y)}, cases={ncase} =====", flush=True)
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    fold_metrics = {m:{"auroc":[],"f1":[]} for m in ("nongenetic","genetic","integrated")}
    for k,(tr,te) in enumerate(outer.split(np.zeros(len(y)), y)):
        tag=f"{dis}_f{k}"; t0=time.time()
        tr_iids, te_iids = iids[tr], iids[te]
        variants = gwas_select(dis, tr_iids, tag)
        geno = geno_matrix(variants, np.concatenate([tr_iids,te_iids]), tag) if variants else None
        for mode in ("nongenetic","genetic","integrated"):
            if mode=="nongenetic":
                Xtr, Xte = Xng_all[tr], Xng_all[te]
            elif mode=="genetic":
                if geno is None: continue
                Xtr = geno.loc[tr_iids].values; Xte = geno.loc[te_iids].values
            else:
                if geno is None: continue
                Xtr = np.hstack([Xng_all[tr], geno.loc[tr_iids].values])
                Xte = np.hstack([Xng_all[te], geno.loc[te_iids].values])
            ytr, yte = y[tr], y[te]
            gs = GridSearchCV(LGBMClassifier(is_unbalance=True, random_state=0, verbose=-1, n_jobs=1),
                              GRID, cv=StratifiedKFold(4, shuffle=True, random_state=0),
                              scoring="roc_auc", n_jobs=4)
            gs.fit(Xtr, ytr)
            p_tr = gs.best_estimator_.predict_proba(Xtr)[:,1]
            thr  = youden_threshold(ytr, p_tr)
            p_te = gs.best_estimator_.predict_proba(Xte)[:,1]
            au = roc_auc_score(yte, p_te)
            f1 = f1_score(yte, (p_te>=thr).astype(int))
            fold_metrics[mode]["auroc"].append(au)
            fold_metrics[mode]["f1"].append(f1)
        print(f"  fold {k} done ({time.time()-t0:.0f}s, {len(variants)} variants)", flush=True)
    for mode in ("nongenetic","genetic","integrated"):
        a=np.array(fold_metrics[mode]["auroc"]); f=np.array(fold_metrics[mode]["f1"])
        if len(a)==0: continue
        rows.append({"disease":dis,"mode":mode,
                     "auroc_mean":round(a.mean(),3),"auroc_std":round(a.std(),3),
                     "f1_mean":round(f.mean(),3),"f1_std":round(f.std(),3),
                     "auroc_folds":";".join(f"{x:.3f}" for x in a),
                     "f1_folds":";".join(f"{x:.3f}" for x in f)})
        print(f"  [{dis}/{mode}] AUROC {a.mean():.3f}±{a.std():.3f} | F1 {f.mean():.3f}±{f.std():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(outpath, index=False)
    print(f"  (saved partial -> {outpath}; elapsed {(time.time()-t_start)/60:.1f} min)", flush=True)

print("\nDone", flush=True)
print(f"total {(time.time()-t_start)/60:.1f} min; results -> {outpath}", flush=True)
