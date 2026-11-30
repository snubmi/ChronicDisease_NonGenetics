import os, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from lightgbm import LGBMClassifier

PHENO="Data/phenotype.txt"
RAW  ="Data/nongenetic_encoded.csv"
WORK ="Results/nested_cv"
os.makedirs(WORK, exist_ok=True)
DISEASES=["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia",
          "Liver_Dysfunction","Hypertension","CKD","COPD"]
RARE=["CKD","COPD"]
GRID={"learning_rate":[0.005,0.01],"n_estimators":[200,500],"num_leaves":[31,63]}
PCA_GROUPS={"Cat_H6":2,"Cat_A6":2,"Cat_F1":2,"Cat_F2":2,"Cat_F3":4,"Cat_F4":2,
            "Cat_F5":3,"Cat_F6":3,"Cat_F7":2,"Cat_F8":3}

ph=pd.read_csv(PHENO,sep="\t",dtype=str)
for d in DISEASES: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str)
raw=pd.read_csv(RAW); raw["Korea4K_ID"]=raw["Korea4K_ID"].astype(str); raw=raw.set_index("Korea4K_ID")
RAWCOLS=[c for c in raw.columns]
def grp(c):
    for p in PCA_GROUPS:
        if c==p or c.startswith(p+"_") or c.startswith(p+"."): return p
    return None
GROUP_COLS={p:[c for c in RAWCOLS if grp(c)==p] for p in PCA_GROUPS}
PASS_COLS=[c for c in RAWCOLS if grp(c) is None]

def youden(y,p):
    bt,bj=0.5,-1
    for t in np.linspace(0,1,100):
        tn,fp,fn,tp=confusion_matrix(y,(p>=t).astype(int),labels=[0,1]).ravel()
        tpr=tp/(tp+fn) if tp+fn else 0; sp=tn/(tn+fp) if tn+fp else 0
        if tpr+sp-1>bj: bj,bt=tpr+sp-1,t
    return bt

def build(Xtr_raw, Xte_raw):
    imp=SimpleImputer(strategy="median")
    tr=pd.DataFrame(imp.fit_transform(Xtr_raw), columns=RAWCOLS, index=Xtr_raw.index)
    te=pd.DataFrame(imp.transform(Xte_raw), columns=RAWCOLS, index=Xte_raw.index)
    parts_tr=[tr[PASS_COLS].values]; parts_te=[te[PASS_COLS].values]
    for p,nc in PCA_GROUPS.items():
        cols=GROUP_COLS[p]
        pca=PCA(n_components=min(nc,len(cols)),random_state=0).fit(tr[cols].values)
        parts_tr.append(pca.transform(tr[cols].values)); parts_te.append(pca.transform(te[cols].values))
    return np.hstack(parts_tr), np.hstack(parts_te)

def one_cv(dis, seed):
    sub=ph[["IID",dis]].dropna(); sub=sub[sub[dis].isin([0,1])]; sub=sub[sub["IID"].isin(raw.index)]
    iids=sub["IID"].values; y=sub[dis].astype(int).values
    Xr=raw.loc[iids, RAWCOLS].apply(pd.to_numeric,errors="coerce")
    outer=StratifiedKFold(5,shuffle=True,random_state=seed); au=[];f1=[]
    for tr,te in outer.split(np.zeros(len(y)),y):
        Xtr,Xte=build(Xr.iloc[tr], Xr.iloc[te])
        gs=GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),
                        GRID,cv=StratifiedKFold(4,shuffle=True,random_state=0),scoring="roc_auc",n_jobs=4)
        gs.fit(Xtr,y[tr]); m=gs.best_estimator_
        ptr=m.predict_proba(Xtr)[:,1]; thr=youden(y[tr],ptr); pte=m.predict_proba(Xte)[:,1]
        au.append(roc_auc_score(y[te],pte)); f1.append(f1_score(y[te],(pte>=thr).astype(int)))
    return np.array(au),np.array(f1)

t0=time.time()
rows=[]
for d in DISEASES:
    au,f1=one_cv(d,42)
    rows.append({"disease":d,"auroc_mean":round(au.mean(),3),"auroc_std":round(au.std(),3),
                 "f1_mean":round(f1.mean(),3)})
    print(f"[{d}] nongenetic AUROC {au.mean():.3f}±{au.std():.3f}  ({(time.time()-t0)/60:.1f}min)",flush=True)
    pd.DataFrame(rows).to_csv(f"{WORK}/nongenetic_fold_preprocessing.csv",index=False)
rr=[]
for d in RARE:
    aus=[]
    for s in [42,1,2,3,4]:
        au,f1=one_cv(d,s); aus.append(au.mean())
        print(f"[repeat {d} seed{s}] AUROC {au.mean():.3f}",flush=True)
    aus=np.array(aus)
    rr.append({"disease":d,"n_repeats":len(aus),"auroc_mean":round(aus.mean(),3),
               "auroc_sd_across_repeats":round(aus.std(),3),
               "auroc_by_seed":";".join(f"{x:.3f}" for x in aus)})
    pd.DataFrame(rr).to_csv(f"{WORK}/repeated_cv_rare.csv",index=False)
print(f"\nDone ({(time.time() - t0) / 60:.1f} min)", flush=True)
