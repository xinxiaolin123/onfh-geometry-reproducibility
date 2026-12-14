"""Recompute frozen B1/BG metrics, paired intervals, Firth associations and OOB summaries."""
from pathlib import Path
import argparse
import pandas as pd
import clinical_methods as f

def main(master, mapping, scores, draws, output):
    assert f.digest(master) == f.DIGEST
    output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(master,dtype={"PID":str})
    m=pd.read_csv(mapping)
    data=raw.merge(m,on="study_episode_id",suffixes=("","_map"),validate="one_to_one")
    assert len(data)==696 and data.PID.nunique()==695 and data.ONFH.eq(data.ONFH_map).all()
    assert data.groupby("PID").centre_id.nunique().max()==1
    columns={s.split(" ",1)[0]:s for s in raw if " " in s}
    data["age"]=pd.to_numeric(data[columns["E"]].astype(str).str.extract(r"^\s*(\d{1,3})\s*[Yy]\s*$",expand=False))
    for name,key in {"male":"F","smoking":"J","alcohol":"K","diabetes":"L","hypertension":"M","glucocorticoid":"N","garden":"Q","pauwels":"R","angle":"X"}.items():
        values=data[columns[key]]
        data[name]=values.map({"男":1,"女":0}) if name=="male" else f.norm(values)
    data["displaced"]=data.garden.map({1:0,2:0,3:1,4:1})
    data["pauwels_III"]=data.pauwels.map({1:0,2:0,3:1})
    f.save=lambda table, _: table.to_csv(output/"Internal_clinical_associations.csv",index=False)
    f.clinical(data[data.centre_id.eq("INTERNAL")],"Internal")
    for source,filename,label,reps in [
        ("INTERNAL","Internal_mean_OOF.csv","Internal OOF mean",2000),
        ("EXTERNAL_A","Source_A_predictions.csv","Historical source A",5000),
    ]:
        saved=pd.read_csv(scores/filename)
        group=data.loc[data.centre_id.eq(source),["study_episode_id","patient_cluster","ONFH"]]
        validated={}
        for name in f.SPECS:
            z=saved[saved.Model.eq(name)].merge(group,on="study_episode_id",suffixes=("_fit",""),validate="one_to_one")
            assert len(z)==len(group) and z.patient_cluster_fit.eq(z.patient_cluster).all()
            if "ONFH_fit" in z: assert z.ONFH_fit.eq(z.ONFH).all()
            validated[name]=z
        f.profile(validated,label,reps).to_csv(output/f"Score_profile_{source}.csv",index=False)
    oob=pd.read_csv(draws)
    assert len(oob)==600 and oob.Status.eq("OK").all()
    oob[["Delta AUROC","Delta AP","Delta Log loss","Delta Brier"]].quantile([.025,.5,.975]).to_csv(output/"OOB_quantiles.csv")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("master","mapping","scores","draws","output"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
