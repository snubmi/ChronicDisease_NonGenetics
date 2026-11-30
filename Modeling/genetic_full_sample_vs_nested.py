import os, subprocess, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

PLINK="plink2"
BFILE="Data/genotype"
PHENO="Data/phenotype.txt"
COVAR="Data/covariates.txt"
WORK="Results/nested_cv"
os.makedirs(WORK, exist_ok=True)
DISEASES=["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia",
          "Liver_Dysfunction","Hypertension","CKD","COPD"]
RARE=["CKD","COPD"]
PC=",".join(f"PC{i}" for i in range(1,11))
covname=lambda d:(f"Age,Age_sq,{PC}" if d=="Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID={"learning_rate":[0.005,0.01],"n_estimators":[200,500],"num_leaves":[31,63]}
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)

ph=pd.read_csv(PHENO,sep="\t",dtype=str)
for d in DISEASES: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str)

def gwas_top_full(dis,iids,tag):
    keep=f"{WORK}/{tag}.keep"; pd.DataFrame({"FID":iids,"IID":iids}).to_csv(keep,sep="\t",index=False,header=False)
    out=f"{WORK}/{tag}.g"
    sh(f"{PLINK} --bfile {BFILE} --keep {keep} --pheno {PHENO} --pheno-name {dis} --covar {COVAR} "
       f"--covar-name {covname(dis)} --covar-variance-standardize --glm hide-covar sex --ci 0.95 "
       f"--require-pheno --1 --memory 16000 --threads 8 --out {out}")
    gf=f"{out}.{dis}.glm.logistic.hybrid"
    if not os.path.exists(gf): return []
    sm=f"{out}.s"; sh(f"awk -F'\\t' '$11==\"ADD\"{{print $3\"\\t\"$15\"\\t\"$16\"\\t\"$18}}' {gf} > {sm}")
    s=pd.read_csv(sm,sep="\t",names=["ID","L95","U95","P"])
    for c in ["L95","U95","P"]: s[c]=pd.to_numeric(s[c],errors="coerce")
    s=s.dropna(); s=s[(s["L95"]-1)*(s["U95"]-1)>0]
    top=s.sort_values("P").head(1000)["ID"].tolist()
    for f in (gf,sm,f"{out}.log",keep):
        try: os.remove(f)
        except: pass
    return top

def geno(ids,iids,tag):
    idf=f"{WORK}/{tag}.i"; open(idf,"w").write("\n".join(ids))
    keep=f"{WORK}/{tag}.gk"; pd.DataFrame({"FID":iids,"IID":iids}).to_csv(keep,sep="\t",index=False,header=False)
    out=f"{WORK}/{tag}.r"; sh(f"{PLINK} --bfile {BFILE} --extract {idf} --keep {keep} --export A --memory 16000 --threads 8 --out {out}")
    raw=f"{out}.raw"
    if not os.path.exists(raw): return None
    G=pd.read_csv(raw,sep="\t"); G["IID"]=G["IID"].astype(str)
    feat=[c for c in G.columns if c not in ("FID","IID","PAT","MAT","SEX","PHENOTYPE")]
    M=(G.set_index("IID")[feat].fillna(0)>0).astype(int)
    for f in (raw,f"{out}.log",idf,keep):
        try: os.remove(f)
        except: pass
    return M

def cv_auroc(M,iids,y,seed):
    outer=StratifiedKFold(5,shuffle=True,random_state=seed); au=[]
    X=M.loc[iids].values
    for tr,te in outer.split(X,y):
        gs=GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),
                        GRID,cv=StratifiedKFold(4,shuffle=True,random_state=0),scoring="roc_auc",n_jobs=4)
        gs.fit(X[tr],y[tr]); au.append(roc_auc_score(y[te],gs.best_estimator_.predict_proba(X[te])[:,1]))
    return np.mean(au)

nested=pd.read_csv(f"{WORK}/nested_cv_results.csv")
nested_auroc={r["disease"]:r["auroc_mean"] for _,r in nested[nested["mode"]=="genetic"].iterrows()}

rows=[]; t0=time.time()
for dis in DISEASES:
    sub=ph[["IID",dis]].dropna(); sub=sub[sub[dis].isin([0,1])]
    iids=sub["IID"].values; y=sub[dis].astype(int).values
    variants=gwas_top_full(dis,iids,f"{dis}_full")
    M=geno(variants,iids,f"{dis}_full") if variants else None
    if M is None:
        print(f"[{dis}] no variants",flush=True); continue
    seeds=[42,1,2,3,4] if dis in RARE else [42]
    aus=[cv_auroc(M,iids,y,s) for s in seeds]
    A=np.mean(aus)
    info=f"seed42" if dis not in RARE else f"mean of seeds{seeds}: {'/'.join(f'{a:.3f}' for a in aus)} (range {min(aus):.3f}-{max(aus):.3f})"
    rows.append({"phenotype":dis,"auroc_fullsample_selection":round(A,3),
                 "auroc_foldinternal":round(nested_auroc.get(dis,np.nan),3),"seed_info":info})
    print(f"[{dis}] full_sample={A:.3f}  nested={nested_auroc.get(dis,np.nan):.3f}  ({(time.time()-t0)/60:.1f}m)",flush=True)
    pd.DataFrame(rows).to_csv(f"{WORK}/genetic_full_sample_vs_nested.csv",index=False)
print("\nDone", flush=True)
