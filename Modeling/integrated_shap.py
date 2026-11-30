import os, subprocess, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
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
NONGEN= "Data/nongenetic.csv"
WORK  = "Results/nested_cv"
os.makedirs(WORK, exist_ok=True)

DISEASES = ["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia",
            "Liver_Dysfunction","Hypertension","CKD","COPD"]
PC = ",".join(f"PC{i}" for i in range(1,11))
covname = lambda d: (f"Age,Age_sq,{PC}" if d=="Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID = {"learning_rate":[0.005,0.01], "n_estimators":[200,500], "num_leaves":[31,63]}
CATS = ["PC","PA","SK","DH","SL","B","M","S","K","P","H","T","A","D","F","W"]
COLS = ["B","PC","PA","M","S","K","P","H","SK","T","DH","SL","A","D","F","W"]
PRIMARY = {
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

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def is_snp(f):
    f=str(f); return ("_" in f) and f.split("_")[0].isdigit()
def cat_of(f):
    import re; s=re.sub(r"^(Int|Cat|Con)_","",str(f))
    for c in CATS:
        if re.match(rf"^{c}(\d|$|\.|_)", s): return c
    return None
def youden(y,p):
    bt,bj=0.5,-1
    for t in np.linspace(0,1,100):
        tn,fp,fn,tp=confusion_matrix(y,(p>=t).astype(int),labels=[0,1]).ravel()
        tpr=tp/(tp+fn) if tp+fn else 0; sp=tn/(tn+fp) if tn+fp else 0
        if tpr+sp-1>bj: bj,bt=tpr+sp-1,t
    return bt

ph = pd.read_csv(PHENO, sep="\t", dtype=str)
for d in DISEASES: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str)
ng = pd.read_csv(NONGEN); ng["Korea4K_ID"]=ng["Korea4K_ID"].astype(str); ng=ng.set_index("Korea4K_ID")
NGCOLS_ALL=[c for c in ng.columns if c!="Korea4K_ID"]

def gwas_top(dis, train_iids, tag):
    keep=f"{WORK}/{tag}.keep"; pd.DataFrame({"FID":train_iids,"IID":train_iids}).to_csv(keep,sep="\t",index=False,header=False)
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

def geno(ids, iids, tag):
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

auc_rows=[]; genetic_rows=[]; category_rows=[]
t0=time.time()
for dis in DISEASES:
    NGCOLS=[c for c in NGCOLS_ALL if c not in set(PRIMARY[dis])]
    sub=ph[["IID",dis]].dropna(); sub=sub[sub[dis].isin([0,1])]; sub=sub[sub["IID"].isin(ng.index)]
    iids=sub["IID"].values; y=sub[dis].astype(int).values
    Xng=ng.loc[iids,NGCOLS].apply(pd.to_numeric,errors="coerce").fillna(0)
    print(f"\n===== {dis}: N={len(y)}, cases={int(y.sum())}, nongenetic={len(NGCOLS)} (excl {PRIMARY[dis]}) =====", flush=True)
    outer=StratifiedKFold(5, shuffle=True, random_state=42)
    gen_props=[]; cat_fold=[]; aucs=[]; f1s=[]
    for k,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y)):
        tag=f"{dis}_ns_f{k}"; tt=time.time()
        tr_i,te_i=iids[tr],iids[te]
        variants=gwas_top(dis,tr_i,tag)
        Gm=geno(variants, np.concatenate([tr_i,te_i]), tag) if variants else None
        if Gm is None: continue
        gcols=list(Gm.columns)
        Xtr=np.hstack([Xng.loc[tr_i].values, Gm.loc[tr_i].values])
        Xte=np.hstack([Xng.loc[te_i].values, Gm.loc[te_i].values])
        feats=NGCOLS+gcols
        gs=GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),
                        GRID, cv=StratifiedKFold(4,shuffle=True,random_state=0), scoring="roc_auc", n_jobs=4)
        gs.fit(Xtr, y[tr]); model=gs.best_estimator_
        ptr=model.predict_proba(Xtr)[:,1]; thr=youden(y[tr],ptr); pte=model.predict_proba(Xte)[:,1]
        aucs.append(roc_auc_score(y[te],pte)); f1s.append(f1_score(y[te],(pte>=thr).astype(int)))
        expl=shap.TreeExplainer(model); sv=expl.shap_values(Xte)
        if isinstance(sv, list): sv=sv[1]
        msh=np.abs(sv).mean(axis=0)
        df=pd.DataFrame({"feature":feats,"msh":msh}); df["snp"]=df["feature"].apply(is_snp)
        t500=df.nlargest(500,"msh"); gp=100*t500.loc[t500.snp,"msh"].sum()/t500["msh"].sum(); gen_props.append(gp)
        ds=df.sort_values("msh",ascending=False).copy(); ds["cum"]=ds["msh"].cumsum()/ds["msh"].sum()
        keep=ds[ds["cum"]<=0.99]; nn=keep[~keep.snp].copy()
        nn["cat"]=nn["feature"].apply(cat_of); cnt=nn.groupby("cat").size(); tot=cnt.sum()
        cat_fold.append({c:100*cnt.get(c,0)/tot for c in COLS} if tot>0 else {c:0 for c in COLS})
        print(f"  fold {k}: AUROC={aucs[-1]:.3f} genetic_SHAP%={gp:.1f} ({time.time()-tt:.0f}s)", flush=True)
    if aucs:
        auc_rows.append({"disease":dis,"model":"integrated_noselfreport","auroc_mean":round(np.mean(aucs),3),
                         "auroc_std":round(np.std(aucs),3),"f1_mean":round(np.mean(f1s),3),
                         "auroc_folds":";".join(f"{x:.3f}" for x in aucs)})
        gm=np.mean(gen_props)
        genetic_rows.append({"disease":dis,"genetic_shap_pct":round(gm,1),"nongenetic_shap_pct":round(100-gm,1),
                          "genetic_folds":";".join(f"{x:.1f}" for x in gen_props)})
        cavg={c:round(np.mean([f[c] for f in cat_fold]),1) for c in COLS}
        category_rows.append({"disease":dis, **cavg})
        print(f"  [{dis}] integrated AUROC {np.mean(aucs):.3f} | genetic SHAP {gm:.1f}%", flush=True)
    pd.DataFrame(auc_rows).to_csv(f"{WORK}/integrated_noselfreport_auroc.csv", index=False)
    pd.DataFrame(genetic_rows).to_csv(f"{WORK}/shap_genetic_share_noselfreport.csv", index=False)
    pd.DataFrame(category_rows).to_csv(f"{WORK}/shap_category_share_noselfreport.csv", index=False)
    print(f"  (saved; elapsed {(time.time()-t0)/60:.1f} min)", flush=True)
print("\nDone", flush=True)
