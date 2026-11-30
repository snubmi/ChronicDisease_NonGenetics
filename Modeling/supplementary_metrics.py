import os, subprocess, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon

PLINK="plink2"
BFILE="Data/genotype"
PHENO="Data/phenotype.txt"
COVAR="Data/covariates.txt"
NONGEN="Data/nongenetic.csv"
W="Results/nested_cv"
os.makedirs(W, exist_ok=True)
DIS=["Obesity","Abdominal_Obesity","Diabetes","Dyslipidemia","Hypertriglyceridemia","Liver_Dysfunction","Hypertension","CKD","COPD"]
CURVE=["Obesity","Diabetes","CKD"]
PC=",".join(f"PC{i}" for i in range(1,11)); covname=lambda d:(f"Age,Age_sq,{PC}" if d=="Obesity" else f"Age,Age_sq,BMI,{PC}")
GRID={"learning_rate":[0.005,0.01],"n_estimators":[200,500],"num_leaves":[31,63]}
PRIMARY={"Obesity":["Cat_D2_23"],"Abdominal_Obesity":["Cat_D2_23"],"Diabetes":["Cat_D2_5","Cat_D2_6","Cat_D5_2","Cat_D14"],"Dyslipidemia":["Cat_D2_12","Cat_D14"],"Hypertriglyceridemia":["Cat_D2_13","Cat_D2_12","Cat_D14"],"Liver_Dysfunction":["Cat_D9_22","Cat_D9_23","Cat_D9_25","Cat_D9_24"],"Hypertension":["Cat_D6_1","Cat_D5_3","Cat_D14"],"CKD":["Cat_D10_4","Cat_D10_3"],"COPD":["Cat_D7_14","Cat_D7_12"]}
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def is_snp(f): f=str(f); return ("_" in f) and f.split("_")[0].isdigit()

ph=pd.read_csv(PHENO,sep="\t",dtype=str)
for d in DIS: ph[d]=pd.to_numeric(ph[d],errors="coerce")
ph["IID"]=ph["IID"].astype(str); ph["Age"]=pd.to_numeric(ph["Age"],errors="coerce"); ph["Sex"]=pd.to_numeric(ph["Sex"],errors="coerce")
AGESEX=ph.set_index("IID")[["Age","Sex"]]
ng=pd.read_csv(NONGEN); ng["Korea4K_ID"]=ng["Korea4K_ID"].astype(str); ng=ng.set_index("Korea4K_ID")
NGALL=[c for c in ng.columns if c!="Korea4K_ID"]

def gwas_top(dis,tr,tag):
    keep=f"{W}/{tag}.k"; pd.DataFrame({"FID":tr,"IID":tr}).to_csv(keep,sep="\t",index=False,header=False); out=f"{W}/{tag}.g"
    sh(f"{PLINK} --bfile {BFILE} --keep {keep} --pheno {PHENO} --pheno-name {dis} --covar {COVAR} --covar-name {covname(dis)} --covar-variance-standardize --glm hide-covar sex --ci 0.95 --require-pheno --1 --memory 16000 --threads 8 --out {out}")
    gf=f"{out}.{dis}.glm.logistic.hybrid"
    if not os.path.exists(gf): return []
    sm=f"{out}.s"; sh(f"awk -F'\\t' '$11==\"ADD\"{{print $3\"\\t\"$15\"\\t\"$16\"\\t\"$18}}' {gf} > {sm}")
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
def lgbm(): return GridSearchCV(LGBMClassifier(is_unbalance=True,random_state=0,verbose=-1,n_jobs=1),GRID,cv=StratifiedKFold(4,shuffle=True,random_state=0),scoring="roc_auc",n_jobs=4)

auprc=[]; brier=[]; curve=[]; comp=[]; base=[]; t0=time.time()
for dis in DIS:
    NG=[c for c in NGALL if c not in set(PRIMARY[dis])]
    sub=ph[["IID",dis]].dropna(); sub=sub[sub[dis].isin([0,1])]; sub=sub[sub["IID"].isin(ng.index)]
    iids=sub["IID"].values; y=sub[dis].astype(int).values; prev=round(100*y.mean(),1)
    Xng=ng.loc[iids,NG].apply(pd.to_numeric,errors="coerce").fillna(0)
    AS=AGESEX.loc[iids,["Age","Sex"]].apply(pd.to_numeric,errors="coerce").fillna(AGESEX[["Age","Sex"]].median())
    outer=StratifiedKFold(5,shuffle=True,random_state=42)
    P={m:[] for m in ["nong","gen","int","agesex","nglogit"]}; Y=[]
    perfold_auc={m:[] for m in ["nong","gen","int"]}
    for k,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y)):
        tag=f"{dis}_sp_f{k}"; ti,ei=iids[tr],iids[te]; yte=y[te]
        v=gwas_top(dis,ti,tag); Gm=geno(v,np.concatenate([ti,ei]),tag) if v else None
        if Gm is None: continue
        Xng_tr,Xng_te=Xng.iloc[tr].values,Xng.iloc[te].values
        Xg_tr,Xg_te=Gm.loc[ti].values,Gm.loc[ei].values
        Xi_tr,Xi_te=np.hstack([Xng_tr,Xg_tr]),np.hstack([Xng_te,Xg_te])
        m1=lgbm(); m1.fit(Xng_tr,y[tr]); p_nong=m1.best_estimator_.predict_proba(Xng_te)[:,1]
        m2=lgbm(); m2.fit(Xg_tr,y[tr]);  p_gen =m2.best_estimator_.predict_proba(Xg_te)[:,1]
        m3=lgbm(); m3.fit(Xi_tr,y[tr]);  p_int =m3.best_estimator_.predict_proba(Xi_te)[:,1]
        bs=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced")).fit(AS.iloc[tr].values,y[tr])
        p_as=bs.predict_proba(AS.iloc[te].values)[:,1]
        nl=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight="balanced")).fit(Xng_tr,y[tr])
        p_nl=nl.predict_proba(Xng_te)[:,1]
        for m,p in [("nong",p_nong),("gen",p_gen),("int",p_int),("agesex",p_as),("nglogit",p_nl)]: P[m].append((yte,p))
        for m,p in [("nong",p_nong),("gen",p_gen),("int",p_int)]: perfold_auc[m].append(roc_auc_score(yte,p))
        print(f"[{dis} f{k}] nong AUROC {perfold_auc['nong'][-1]:.3f} ({(time.time()-t0)/60:.1f}m)",flush=True)
    if not P["nong"]: continue
    name={"nong":"non-genetic","gen":"genetic","int":"integrated"}
    for m in ["nong","gen","int"]:
        aps=[average_precision_score(yy,pp) for yy,pp in P[m]]; brs=[brier_score_loss(yy,pp) for yy,pp in P[m]]
        auprc.append({"disease":dis,"model":name[m],"auprc_mean":round(np.mean(aps),3),"auprc_std":round(np.std(aps),3),"prevalence":prev})
        brier.append({"disease":dis,"model":name[m],"brier":round(np.mean(brs),4)})
    for a,b,lab in [("nong","int","nongenetic_vs_integrated"),("nong","gen","nongenetic_vs_genetic"),("int","gen","integrated_vs_genetic")]:
        da=np.array(perfold_auc[a]); db=np.array(perfold_auc[b]); diff=da-db
        try: p=wilcoxon(da,db).pvalue
        except Exception: p=float("nan")
        comp.append({"disease":dis,"comparison":lab,"mean_auroc_diff":round(diff.mean(),3),"p_value":round(float(p),4) if p==p else "","method":"wilcoxon_paired_folds_n5"})
    def au(m): return np.mean([roc_auc_score(yy,pp) for yy,pp in P[m]])
    base.append({"disease":dis,"agesex_logit_auroc":round(au("agesex"),3),"nongenetic_logit_auroc":round(au("nglogit"),3),"nongenetic_lgbm_auroc":round(au("nong"),3)})
    if dis in CURVE:
        for m in ["int","nong"]:
            yy=np.concatenate([a for a,_ in P[m]]); pp=np.concatenate([b for _,b in P[m]])
            try:
                bins=pd.qcut(pp,5,labels=False,duplicates="drop")
                for bi in np.unique(bins):
                    sel=bins==bi; curve.append({"disease":dis,"model":name[m],"bin":int(bi),"pred_mean":round(pp[sel].mean(),3),"obs_rate":round(yy[sel].mean(),3),"n":int(sel.sum())})
            except Exception: pass
    pd.DataFrame(auprc).to_csv(f"{W}/supp_auprc.csv",index=False)
    pd.DataFrame(brier).to_csv(f"{W}/supp_calibration.csv",index=False)
    pd.DataFrame(comp).to_csv(f"{W}/supp_model_comparison.csv",index=False)
    pd.DataFrame(base).to_csv(f"{W}/supp_baseline.csv",index=False)
    pd.DataFrame(curve).to_csv(f"{W}/supp_calibration_curve.csv",index=False)
    print(f"  [{dis}] done. AUPRC(nong)={auprc[-3]['auprc_mean']} baseline agesex={base[-1]['agesex_logit_auroc']} nglgbm={base[-1]['nongenetic_lgbm_auroc']}",flush=True)
print(f"\nDone ({(time.time() - t0) / 60:.1f} min)", flush=True)
