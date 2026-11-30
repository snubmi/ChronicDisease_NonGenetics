import os, time, re
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from lightgbm import LGBMClassifier

PHENO="Data/phenotype.txt"
NONGEN="Data/nongenetic.csv"
WORK ="Results/nested_cv"
os.makedirs(WORK, exist_ok=True)
DISEASES=["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia",
          "Liver_Dysfunction","Hypertension","CKD","COPD"]
GRID={"learning_rate":[0.005,0.01],"n_estimators":[200,500],"num_leaves":[31,63]}
CATS=["PC","PA","SK","DH","SL","B","M","S","K","P","H","T","A","D","F","W"]
def cat_of(f):
    s=re.sub(r"^(Int|Cat|Con)_","",str(f))
    for c in CATS:
        if re.match(rf"^{c}(\d|$|\.|_)",s): return c
    return "?"
PRIMARY={
 "Obesity":["Cat_D2_23"],
 "Abdominal_Obesity":["Cat_D2_23"],
 "Diabetes":["Cat_D2_5","Cat_D2_6","Cat_D5_2","Cat_D14"],
 "Dyslipidemia":["Cat_D2_12","Cat_D14"],
 "Hypertriglyceridemia":["Cat_D2_13","Cat_D2_12","Cat_D14"],
 "Liver_Dysfunction":["Cat_D9_22","Cat_D9_23","Cat_D9_25","Cat_D9_24"],
 "Hypertension":["Cat_D6_1","Cat_D5_3","Cat_D14"],
 "CKD":["Cat_D10_4","Cat_D10_3"],
 "COPD":["Cat_D7_14","Cat_D7_12"],
}

ph=pd.read_csv(PHENO,sep="\t",dtype=str)
for d in DISEASES: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str)
ng=pd.read_csv(NONGEN); ng["Korea4K_ID"]=ng["Korea4K_ID"].astype(str); ng=ng.set_index("Korea4K_ID")
NGCOLS=[c for c in ng.columns if c!="Korea4K_ID"]
DCOLS=[c for c in NGCOLS if cat_of(c)=="D"]
print(f"non-genetic features={len(NGCOLS)}, disease-history(D)={len(DCOLS)}",flush=True)

def youden(y,p):
    bt,bj=0.5,-1
    for t in np.linspace(0,1,100):
        tn,fp,fn,tp=confusion_matrix(y,(p>=t).astype(int),labels=[0,1]).ravel()
        tpr=tp/(tp+fn) if tp+fn else 0; sp=tn/(tn+fp) if tn+fp else 0
        if tpr+sp-1>bj: bj,bt=tpr+sp-1,t
    return bt
def cv(X,y):
    outer=StratifiedKFold(5,shuffle=True,random_state=42); au=[];f1=[]
    Xv=X.values
    for tr,te in outer.split(Xv,y):
        gs=GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),
                        GRID,cv=StratifiedKFold(4,shuffle=True,random_state=0),scoring="roc_auc",n_jobs=4)
        gs.fit(Xv[tr],y[tr]); m=gs.best_estimator_
        ptr=m.predict_proba(Xv[tr])[:,1]; thr=youden(y[tr],ptr); pte=m.predict_proba(Xv[te])[:,1]
        au.append(roc_auc_score(y[te],pte)); f1.append(f1_score(y[te],(pte>=thr).astype(int)))
    return np.mean(au),np.std(au),np.mean(f1)
def uni_max(X,y):
    best=0.5
    for c in X.columns:
        x=X[c].values
        if np.nanstd(x)==0: continue
        a=roc_auc_score(y,x); best=max(best,a,1-a)
    return round(best,3)

rows=[]; t0=time.time()
for d in DISEASES:
    sub=ph[["IID",d]].dropna(); sub=sub[sub[d].isin([0,1])]; sub=sub[sub["IID"].isin(ng.index)]
    iids=sub["IID"].values; y=sub[d].astype(int).values
    X=ng.loc[iids,NGCOLS].apply(pd.to_numeric,errors="coerce").fillna(0)
    exP=[c for c in PRIMARY[d] if c in NGCOLS]
    colsP=[c for c in NGCOLS if c not in set(exP)]
    colsB=[c for c in NGCOLS if cat_of(c)!="D"]
    aB0=cv(X,y)
    aP =cv(X[colsP],y)
    aS =cv(X[colsB],y)
    umP=uni_max(X[colsP],y); umS=uni_max(X[colsB],y)
    rows.append({"disease":d,
                 "auc_baseline":round(aB0[0],3),
                 "n_excl_primary":len(exP),"auc_primary":round(aP[0],3),"std_primary":round(aP[1],3),
                 "f1_primary":round(aP[2],3),"unimax_primary":umP,
                 "n_excl_sensitivity":len(colsB and [c for c in NGCOLS if cat_of(c)=='D']),
                 "auc_sensitivity_noD":round(aS[0],3),"std_sensitivity":round(aS[1],3),"unimax_sensitivity":umS,
                 "drop_primary":round(aB0[0]-aP[0],3),"drop_sensitivity":round(aB0[0]-aS[0],3),
                 "excluded_primary":";".join(exP)})
    print(f"[{d}] base {aB0[0]:.3f} | primary(-{len(exP)}) {aP[0]:.3f} (umax {umP}) | noD(-{len(DCOLS)}) {aS[0]:.3f} (umax {umS})  ({(time.time()-t0)/60:.1f}m)",flush=True)
    pd.DataFrame(rows).to_csv(f"{WORK}/nongenetic_noselfreport.csv",index=False)
print(f"\nDone ({(time.time() - t0) / 60:.1f} min)", flush=True)
