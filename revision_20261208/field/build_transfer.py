"""Make the standalone numerical audit from the locally verified stores. Run from revision_20261208."""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import field as f
O=H/"transfer"
O.mkdir(exist_ok=True)
COR=H/"corrected"
SEEDS=f.SEEDS
NAMES=["parent"]+[f"{g}_{s}" for s in SEEDS for g in ("north","south")]
KEYS=["record_id","event_id","sequence_group","station_id"]
def write(d,name):
    d.to_csv(O/name,index=False,encoding="utf8",float_format="%.16g",
             compression={"method":"gzip","mtime":0,"compresslevel":6} if name.endswith(".gz") else None)
def maps(d,cohort):
    return {k:{v:f"{cohort}{letter}{i:05d}" for i,v in enumerate(sorted(d[k].unique()),1)}
            for k,letter in zip(KEYS,"REQS")}
def relabel(d,ids):
    for k in KEYS:
        d[k]=d[k].map(ids[k])
        assert d[k].notna().all()
    return d
def build():
    ce=pd.read_csv(f.INDEX)
    mm=pd.read_csv(f.MEMBER)
    cehashed=ce[KEYS+["region","split","station_holdout"]].copy()
    for k in KEYS:
        cehashed[k]=cehashed[k].map(f.keyhash)
    cmap=maps(cehashed,"C")
    cehashed["region"]=cehashed.region.str[-5:]
    c=relabel(cehashed,cmap)
    write(c,"ceed_split.csv")
    members=[]
    for seed in SEEDS:
        for side in (f.N,f.S):
            sub=mm[(mm.model_seed==seed)&(mm.region==side)].merge(ce,on=["record_id","region"],validate="one_to_one")
            tag=f"{side[-5:]}_{seed}"
            raw=f.REG/f"units/model_{seed}"/side/"adaptation.npz"
            with np.load(COR/f"{tag}.npz") as now,np.load(raw) as prev:
                np.testing.assert_array_equal(now["record_hash"],sub.record_id.map(f.keyhash))
                members.append(pd.DataFrame(dict(seed=seed,side=side[-5:],position=np.arange(len(sub)),
                    record_id=sub.record_id.map(f.keyhash).map(cmap["record_id"]),
                    old_pick=sub.p_sample.to_numpy()-prev["training_starts"],new_pick=now["p_samples"])))
    write(pd.concat(members),"ceed_members.csv.gz")
    ceold=pd.read_csv(H/"ceed_inference.csv")
    ext=f.instance()
    emap=maps(ext,"I")
    def numeric(d,group,scheme,corrected=False):
        subset=d[KEYS].copy()
        if group=="ceed":
            subset["test"]=d.region.str[-5:]
            subset["p_position"]=d.pick
            subset["high_confidence"]=-1
        else:
            subset["test"]="italy"
            subset["p_position"]=d.crop_p_sample
            subset["high_confidence"]=(d.p_uncertainty_s<=.1).astype(int)
        subset["scheme"]=scheme
        for name in NAMES:
            if corrected:
                with np.load(COR/(name+".npz")) as a:
                    loss=a[group+"_loss"]
                    err=a[group+"_error"]
                    if name=="parent":
                        np.testing.assert_array_equal(d.record_id if group=="ceed" else d.record_id.map(f.keyhash),a[group+"_record_hash"])
            else:
                loss=d["L_"+name].to_numpy(dtype=float)
                err=np.rint(d["E_"+name].to_numpy()*100).astype(int)
            subset["loss_"+name]=loss.astype(float)
            subset["error_samples_"+name]=err
        return relabel(subset,cmap if group=="ceed" else emap)
    a=ceold[ceold.scheme=="archived"]
    b=ceold[ceold.scheme=="record_jitter"]
    data=pd.concat([numeric(a,"ceed","archived"),numeric(b,"ceed","record_jitter"),
                    numeric(b,"ceed","corrected",True),numeric(ext,"instance","archived"),
                    numeric(ext,"instance","corrected",True)],ignore_index=True)
    write(data,"record_metrics.csv.gz")
    all_events=[]
    summaries=[]
    cols=["loss_"+name for name in NAMES]
    for (mode,test),d in data.groupby(["scheme","test"]):
        each=d.groupby(["event_id","sequence_group"])[cols].mean().reset_index()
        each["test"]=test
        each["scheme"]=mode
        each["records"]=d.groupby("event_id").size().reindex(each.event_id).to_numpy()
        each["north"]=each.filter(regex="^loss_north_").mean(axis=1)
        each["south"]=each.filter(regex="^loss_south_").mean(axis=1)
        all_events.append(each[["scheme","test","event_id","sequence_group","records","north","south"]+cols])
        for side in NAMES:
            key="loss_"+side
            summaries.append(dict(test=test,scheme=mode,model=side,records=len(d),events=len(each),
                                  record_loss=d[key].mean(),event_loss=each[key].mean(),
                                  sequence_loss=d.groupby("sequence_group")[key].mean().mean(),
                                  peak_hit_010=(d["error_samples_"+side]<=10).mean()))
    write(pd.concat(all_events),"event_loss.csv")
    write(pd.DataFrame(summaries),"models.csv")
    for name in ("paired.csv","paired_corrected.csv","training_effect.csv"):
        shutil.copyfile(H/name,O/name)
    print("rows",len(data),"events x schemes",sum(len(x) for x in all_events),"training rows",sum(len(x) for x in members))
if __name__=="__main__":
    build()
