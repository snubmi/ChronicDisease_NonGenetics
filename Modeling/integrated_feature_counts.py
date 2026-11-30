import os, subprocess, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from lightgbm import LGBMClassifier
import shap, re
PLINK="plink2"
BFILE="Data/genotype"
PHENO="Data/phenotype.txt"
COVAR="Data/covariates.txt"
NONGEN="Data/nongenetic.csv"
W="Results/nested_cv"
os.makedirs(W, exist_ok=True)
DIS=["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia","Liver_Dysfunction","Hypertension","CKD","COPD"]
PC=",".join(f"PC{i}" for i in range(1,11)); covname=lambda d:(f"Age,Age_sq,{PC}" if d=="Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID={"learning_rate":[0.005,0.01],"n_estimators":[200,500],"num_leaves":[31,63]}
CATS=["PC","PA","SK","DH","SL","B","M","S","K","P","H","T","A","D","F","W"]
COLS=["B","PC","PA","M","S","K","P","H","SK","T","DH","SL","A","D","F","W"]
PRIMARY={"Obesity":["Cat_D2_23"],"Abdominal_Obesity":["Cat_D2_23"],"Diabetes":["Cat_D2_5","Cat_D2_6","Cat_D5_2","Cat_D14"],"Dyslipidemia":["Cat_D2_12","Cat_D14"],"Hypertriglyceridemia":["Cat_D2_13","Cat_D2_12","Cat_D14"],"Liver_Dysfunction":["Cat_D9_22","Cat_D9_23","Cat_D9_25","Cat_D9_24"],"Hypertension":["Cat_D6_1","Cat_D5_3","Cat_D14"],"CKD":["Cat_D10_4","Cat_D10_3"],"COPD":["Cat_D7_14","Cat_D7_12"]}
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def is_snp(f): f=str(f); return ("_" in f) and f.split("_")[0].isdigit()
def cat_of(f):
    s=re.sub(r"^(Int|Cat|Con)_","",str(f))
    for c in CATS:
        if re.match(rf"^{c}(\d|$|\.|_)",s): return c
    return None
ph=pd.read_csv(PHENO,sep="\t",dtype=str)
for d in DIS: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str)
ng=pd.read_csv(NONGEN); ng["Korea4K_ID"]=ng["Korea4K_ID"].astype(str); ng=ng.set_index("Korea4K_ID")
NGALL=[c for c in ng.columns if c!="Korea4K_ID"]
def gwas_top(dis,tr,tag):
    keep=f"{W}/{tag}.k"; pd.DataFrame({"FID":tr,"IID":tr}).to_csv(keep,sep="\t",index=False,header=False); out=f"{W}/{tag}.g"
    sh(f"{PLINK} --bfile {BFILE} --keep {keep} --pheno {PHENO} --pheno-name {dis} --covar {COVAR} --covar-name {covname(dis)} --covar-variance-standardize --glm hide-covar sex --ci 0.95 --require-pheno --1 --memory 16000 --threads 8 --out {out}")
    gf=f"{out}.{dis}.glm.logistic.hybrid"
    if not os.path.exists(gf): return []
    sm=f"{out}.s"; sh(f"awk -F'\t' '$11==\"ADD\"{{print $3\"\t\"$15\"\t\"$16\"\t\"$18}}' {gf} > {sm}")
    s=pd.read_csv(sm,sep="\t",names=["ID","L","U","P"])
    for c in ["L","U","P"]: s[c]=pd.to_numeric(s[c],errors="coerce")
    s=s.dropna(); s=s[(s["L"]-1)*(s["U"]-1)>0]; top=s.sort_values("P").head(1000)["ID"].tolist()
    for f in (gf,sm,f"{out}.log",keep):
        try: os.remove(f)
        except: pass
    return top
def geno(ids,iids,tag):
    idf=f"{W}/{tag}.i"; open(idf,"w").write("\n".join(ids)); keep=f"{W}/{tag}.gk"; pd.DataFrame({"FID":iids,"IID":iids}).to_csv(keep,sep="\t",index=False,header=False); out=f"{W}/{tag}.r"
    sh(f"{PLINK} --bfile {BFILE} --extract {idf} --keep {keep} --export A --memory 16000 --threads 8 --out {out}")
    raw=f"{out}.raw"
    if not os.path.exists(raw): return None
    G=pd.read_csv(raw,sep="\t"); G["IID"]=G["IID"].astype(str)
    feat=[c for c in G.columns if c not in ("FID","IID","PAT","MAT","SEX","PHENOTYPE")]
    M=(G.set_index("IID")[feat].fillna(0)>0).astype(int)
    for f in (raw,f"{out}.log",idf,keep):
        try: os.remove(f)
        except: pass
    return M
rows=[]; t0=time.time()
for dis in DIS:
    NG=[c for c in NGALL if c not in set(PRIMARY[dis])]
    sub=ph[["IID",dis]].dropna(); sub=sub[sub[dis].isin([0,1])]; sub=sub[sub["IID"].isin(ng.index)]
    iids=sub["IID"].values; y=sub[dis].astype(int).values
    Xng=ng.loc[iids,NG].apply(pd.to_numeric,errors="coerce").fillna(0)
    outer=StratifiedKFold(5,shuffle=True,random_state=42); fold_counts=[]
    for k,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y)):
        tag=f"{dis}_fc_f{k}"; ti,ei=iids[tr],iids[te]
        v=gwas_top(dis,ti,tag); Gm=geno(v,np.concatenate([ti,ei]),tag) if v else None
        if Gm is None: continue
        gc=list(Gm.columns); feats=NG+gc
        Xtr=np.hstack([Xng.loc[ti].values,Gm.loc[ti].values]); Xte=np.hstack([Xng.loc[ei].values,Gm.loc[ei].values])
        gs=GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),GRID,cv=StratifiedKFold(4,shuffle=True,random_state=0),scoring="roc_auc",n_jobs=4)
        gs.fit(Xtr,y[tr]); m=gs.best_estimator_
        sv=shap.TreeExplainer(m).shap_values(Xte)
        if isinstance(sv,list): sv=sv[1]
        df=pd.DataFrame({"feature":feats,"msh":np.abs(sv).mean(axis=0)}); df["snp"]=df["feature"].apply(is_snp)
        ds=df.sort_values("msh",ascending=False).copy(); ds["cum"]=ds["msh"].cumsum()/ds["msh"].sum()
        keep=ds[ds["cum"]<=0.99]; nn=keep[~keep.snp].copy(); nn["cat"]=nn["feature"].apply(cat_of)
        c=nn.groupby("cat").size(); fold_counts.append({k2:int(c.get(k2,0)) for k2 in COLS})
        print(f"[{dis} f{k}] nn99={sum(fold_counts[-1].values())} ({(time.time()-t0)/60:.1f}m)",flush=True)
    if fold_counts:
        avg={k2:np.mean([f[k2] for f in fold_counts]) for k2 in COLS}; Sum=sum(avg.values())
        rows.append({"disease":dis,"Sum":round(Sum),**{k2:round(avg[k2]) for k2 in COLS}})
        pd.DataFrame(rows)[["disease","Sum"]+COLS].to_csv(f"{W}/feature_counts_integrated.csv",index=False)
        print(f"  [{dis}] Sum={Sum:.0f} D={avg['D']:.0f}",flush=True)
print("\nDone", flush=True)
