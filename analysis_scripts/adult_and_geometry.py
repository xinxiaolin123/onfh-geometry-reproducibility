"""Reproduce clinical results; run the prespecified adult-only sensitivity."""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from openpyxl import load_workbook

Q=Path(sys.argv[4])
Q.mkdir(parents=True,exist_ok=True)
MASTER=Path(sys.argv[1])
import clinical_methods as f
assert f.digest(MASTER)==f.DIGEST
raw=pd.read_excel(MASTER,dtype={"PID":str})
map_=pd.read_csv(Path(sys.argv[2]))
x=raw.merge(map_,on="study_episode_id",suffixes=("","_map"),validate="one_to_one")
assert len(x)==696 and x.PID.nunique()==695 and x.ONFH.eq(x.ONFH_map).all()
assert x.groupby("PID").centre_id.nunique().max()==1
x=x.sort_values("study_episode_id").reset_index(drop=True)
keys={s.split(" ",1)[0]:s for s in raw if " " in s}
x["age"]=pd.to_numeric(x[keys["E"]].astype(str).str.extract(r"^\s*(\d{1,3})\s*[Yy]\s*$",expand=False))
assert x.age.notna().all() and x.loc[x.age.lt(18),"PID"].nunique()==14
for name,key in {"male":"F","smoking":"J","alcohol":"K","diabetes":"L","hypertension":"M","glucocorticoid":"N","garden":"Q","pauwels":"R","angle":"X"}.items():
    col=x[keys[key]]
    x[name]=col.map({"男":1,"女":0}) if name=="male" else f.norm(col)
x["displaced"]=x.garden.map({1:0,2:0,3:1,4:1})
x["pauwels_III"]=x.pauwels.map({1:0,2:0,3:1})
for key in ("AI","AJ","AK","AL"):
    x[key]=f.norm(x[keys[key]])
for a,b in zip(("AI","AK","AL"),f.BLOCK):
    x[b]=x[a]/x.AJ
assert x[f.BLOCK].notna().all().all()
x["Adult"]=x.age.ge(18)
counts=x.groupby(["centre_id","Adult"]).agg(Hips=("ONFH","size"),Patients=("PID","nunique"),Events=("ONFH","sum")).reset_index()
counts.to_csv(Q/"Age_strata.csv",index=False)
candidate=[*f.CLINICAL,"hypertension","glucocorticoid",*f.BLOCK]
x.groupby("centre_id")[candidate].agg(lambda c:c.isna().sum()).to_csv(Q/"Missingness.csv")
internal=x[x.centre_id.eq("INTERNAL")]
adult=internal[internal.Adult].copy()
other=x[x.centre_id.eq("EXTERNAL_A")&x.Adult].copy()
f.save=lambda table, _: table.to_csv(Q/"Adult_clinical_Firth.csv",index=False)
f.clinical(adult,"Internal adults")
geo=[]
for term in f.BLOCK:
    for label, adj in [("Crude",[]),("Adjusted",["age","male","displaced"])]:
        q=internal[["ONFH","patient_cluster",term,*adj]].dropna().copy()
        q[term]*=10
        geo.append([term,label,"per 0.10",", ".join(adj),len(q),int(q.ONFH.sum()),*f.firth(q,[term,*adj])])
pd.DataFrame(geo,columns=["Exposure","Model","Unit","Adjustment","Hips","Events","OR","Lower","Upper"]).to_csv(Q/"Geometry_association_sensitivity.csv",index=False)
x[f.BLOCK].corr().to_csv(Q/"Geometry_correlation.csv")
old=pd.read_csv(Path(sys.argv[3]),usecols=["Seed","Fold","Episode"]).rename(columns={"Episode":"study_episode_id"})
pred=[]
fits=[]
for seed, assignment in old.groupby("Seed"):
    a=adult.merge(assignment,on="study_episode_id",validate="one_to_one")
    assert len(a)==len(adult) and a.groupby("patient_cluster").Fold.nunique().max()==1
    for fold in sorted(a.Fold.unique()):
        tr=a[a.Fold.ne(fold)]
        te=a[a.Fold.eq(fold)]
        for name, cols in f.SPECS.items():
            inner=StratifiedGroupKFold(4,shuffle=True,random_state=int(seed+fold))
            grid=GridSearchCV(f.estimator(cols),{"logisticregression__C":f.GRID},cv=inner,scoring="neg_log_loss",error_score="raise")
            grid.fit(tr,tr.ONFH,groups=tr.patient_cluster)
            pred.append(te[["study_episode_id","patient_cluster","ONFH"]].assign(Model=name,Score=grid.predict_proba(te)[:,1]))
            fits.append([seed,fold,name,len(tr),int(tr.ONFH.sum()),len(te),int(te.ONFH.sum()),grid.best_params_["logisticregression__C"],int(grid.best_estimator_.named_steps["logisticregression"].n_iter_[0])])
oof=pd.concat(pred)
assert oof.groupby(["Model","study_episode_id"]).size().eq(5).all()
mean=oof.groupby(["Model","study_episode_id","patient_cluster","ONFH"],as_index=False).Score.mean()
out=f.profile({k:g.sort_values("study_episode_id") for k,g in mean.groupby("Model")},"Internal adults, adult-only refits",2000)
ex={}
for name,cols in f.SPECS.items():
    inner=StratifiedGroupKFold(4,shuffle=True,random_state=8199)
    grid=GridSearchCV(f.estimator(cols),{"logisticregression__C":f.GRID},cv=inner,scoring="neg_log_loss",error_score="raise")
    grid.fit(adult,adult.ONFH,groups=adult.patient_cluster)
    ex[name]=other[["study_episode_id","patient_cluster","ONFH"]].assign(Score=grid.predict_proba(other[cols])[:,1])
out=pd.concat([out,f.profile(ex,"Source A adults, adult-only fits",5000)])
out.to_csv(Q/"Adult_model_sensitivity.csv",index=False)
pd.DataFrame(fits,columns=["Seed","Fold","Model","Train hips","Train events","Assessment hips","Assessment events","C","Iterations"]).to_csv(Q/"Adult_fold_QC.csv",index=False)
with (Q/"Adult_diagnostics.json").open("w",encoding="utf-8") as fp:
    json.dump({"max_fold_iterations":max(row[-1] for row in fits),"max_correlation_between_geometry_ratios":float(x[f.BLOCK].corr().abs().mask(np.eye(3,dtype=bool)).max().max())},fp)
print(counts.to_string(index=False))
print(out[out.Metric.eq("AUROC")].to_string(index=False))
