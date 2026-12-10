"""Offline audit of the distributed PhaseNet field tables. No model files required."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import argparse, hashlib
from itertools import combinations
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
SEEDS=[20261109+101*i for i in range(8)]
MODELS=["parent"]+[f"{s}_{seed}" for seed in SEEDS for s in ("north","south")]
L=["loss_"+m for m in MODELS]
E=["error_samples_"+m for m in MODELS]
KEY=["scheme","test"]
def read(name):
    return pd.read_csv(D/name,encoding="utf-8-sig")
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def verify(actual,name,keys,tol=1e-11):
    ref=read(name).set_index(keys).sort_index()
    val=actual.set_index(keys).sort_index()
    check(ref.index.is_unique and ref.index.equals(val.index),name+" keys changed")
    check(set(ref.columns)==set(val.columns),name+" columns changed")
    err=np.abs(ref.to_numpy(float)-val[ref.columns].to_numpy(float))
    check(np.isfinite(err).all() and err.max()<=tol,f"{name} residual {err.max():.9g}")
    print(f"PASS {name}: {len(val)} rows, max abs difference {err.max():.3g}")
def split_check(x):
    c=read("ceed_split.csv")
    m=read("ceed_members.csv.gz")
    check(len(c)==1968 and c.record_id.is_unique,"CEED sampling panel")
    check(c.groupby("sequence_group").split.nunique().max()==1 and
          c.groupby("event_id").split.nunique().max()==1,"CEED split overlap")
    check(len(m)==5648 and not m.duplicated(["seed","record_id"]).any(),"duplicate membership")
    m=m.merge(c,on="record_id",how="left",validate="many_to_one")
    check(m.split.eq("train").all() and m.region.eq(m.side).all(),"wrong training rows")
    used=m.drop_duplicates("record_id")
    check(len(used)==962 and used.station_holdout.sum()==144,"unexpected training pool")
    for side,med in (("north",264),("south",263)):
        groups=m[m.side==side].groupby("seed")
        check(sorted(groups.groups)==SEEDS,"missing seed")
        check(groups.old_pick.nunique().eq(1).all() and groups.new_pick.nunique().between(311,328).all(),"crop diversity")
        ids=[set(z.record_id) for _,z in groups]
        check(all(len(v)==353 for v in ids) and len(set.union(*ids))==481,"wrong size")
        check(np.median([len(a&b) for a,b in combinations(ids,2)])==med,"overlap")
    ce=x[x.test!="italy"]
    t=c[c.split=="test"]
    for mode,g in ce.groupby("scheme"):
        joined=g.merge(t,on=["record_id","event_id","sequence_group","station_id"],validate="one_to_one")
        check(len(joined)==474 and joined.region.eq(joined.test).all(),"mismatched CEED records")
        check(g.p_position.nunique()==(1 if mode=="archived" else 419),"CEED crop positions")
    seen=set(used.station_id)
    check(t.station_id.isin(seen).sum()==342,"seen stations")
    print("PASS splits: 16 x 353 training assignments, 962 distinct records, 342/474 test traces at seen stations")
    return seen

def summaries(x):
    events=[]
    models=[]
    for (mode,test),d in x.groupby(KEY):
        g=d.groupby(["event_id","sequence_group"])
        t=g[L].mean()
        t["records"]=g.size()
        t["scheme"],t["test"]=mode,test
        for s in ("north","south"):
            t[s]=t[[f"loss_{s}_{seed}" for seed in SEEDS]].mean(axis=1)
        events.append(t.reset_index())
        for m in MODELS:
            v="loss_"+m
            models.append(dict(test=test,scheme=mode,model=m,records=len(d),events=len(t),
                record_loss=d[v].mean(),event_loss=t[v].mean(),sequence_loss=d.groupby("sequence_group")[v].mean().mean(),
                peak_hit_010=(d["error_samples_"+m]<=10).mean()))
    return pd.concat(events,ignore_index=True),pd.DataFrame(models)
def groups(x,seen):
    r={}
    for (mode,test),a in x.groupby(KEY):
        if test=="italy":
            label="new_INSTANCE" if mode=="corrected" else "INSTANCE"
            largest=a.sequence_group.value_counts().index[0]
            r[label]=a
            r[label+"_except_largest"]=a[a.sequence_group!=largest]
            r[label+"_high_confidence"]=a[a.high_confidence==1]
        else:
            label=("new_CEED_" if mode=="corrected" else f"CEED_{mode}_")+test
            mask=a.station_id.isin(seen)
            r[label]=a
            r[label+"_seen"]=a[mask]
            r[label+"_unseen"]=a[~mask]
    return r
def paired(x,seen):
    d=x.copy()
    cols=["north","south","parent","north_hit","south_hit","parent_hit"]
    for s in ("north","south","parent"):
        mods=[m for m in MODELS if m.startswith(s)]
        d[s]=d[["loss_"+m for m in mods]].mean(axis=1)
        d[s+"_hit"]=(d[["error_samples_"+m for m in mods]]<=10).mean(axis=1)
    tables=groups(d,seen)
    primary,old,changes=[],[],[]
    # Archived INSTANCE arrays were float32. Newly corrected losses were promoted
    # to float64 before aggregation, except the shared archived parent column.
    for label,rows in tables.items():
        if "INSTANCE" in label:
            rows=rows.copy()
            rows["parent"]=rows.loss_parent.astype(np.float32)
            if not label.startswith("new_"):
                for side in ("north","south"):
                    rows[side]=rows[[f"loss_{side}_{k}" for k in SEEDS]].astype(np.float32).mean(axis=1)
            tables[label]=rows
    for label,rows in tables.items():
        z=rows.set_index("record_id").copy()
        new=label.startswith("new_")
        current_cols=list(cols)
        if new:
            source=label.replace("new_CEED_","CEED_record_jitter_").replace("new_INSTANCE","INSTANCE")
            before=tables[source].set_index("record_id").loc[z.index]
            check(before.p_position.equals(z.p_position),"different evaluation crops")
            for side in ("north","south"):
                z[side+"_effect"]=before[side]-z[side]
                current_cols.append(side+"_effect")
        n=z.sequence_group.nunique()
        rng=np.random.default_rng(20261208)
        counts=rng.multinomial(n,np.full(n,1/n),size=4000)
        for unit,by in (("record",None),("event",["sequence_group","event_id"]),("sequence",["sequence_group"])):
            v=z if by is None else z.groupby(by,as_index=False)[current_cols].mean()
            grouped=v.groupby("sequence_group")
            sums=grouped[current_cols].sum().to_numpy()
            size=grouped.size().to_numpy()
            point=sums.sum(axis=0)/size.sum()
            boot=(counts@sums)/(counts@size)[:,None]
            row=dict(sample=label,weight=unit,records=len(z),events=z.event_id.nunique(),
                     sequences=n,**dict(zip(cols,point[:6])))
            for name,i,j in [("N_minus_S",0,1),("P_minus_N",2,0),("P_minus_S",2,1),
                             ("N_minus_S_hit",3,4),("N_minus_P_hit",3,5),("S_minus_P_hit",4,5)]:
                row[name]=point[i]-point[j]
                row[name+"_lo"],row[name+"_hi"]=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
            (primary if new else old).append(row)
            if new:
                for ix,side in [(6,"north"),(7,"south")]:
                    lo,hi=np.quantile(boot[:,ix],[.025,.975])
                    changes.append(dict(sample=label,weight=unit,trained=side,old_minus_corrected=point[ix],lo=lo,hi=hi))
    return pd.DataFrame(primary),pd.DataFrame(old),pd.DataFrame(changes)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="Optional fresh directory for regenerated tables.")
    args=p.parse_args()
    for row in (D/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        sha,name=row.split("  ",1)
        check(Path(name).name==name and hashlib.sha256((D/name).read_bytes()).hexdigest()==sha,"hash differs "+name)
    x=read("record_metrics.csv.gz")
    check(len(x)==14214 and not x.duplicated(["record_id","scheme"]).any(),"record count")
    check(x.record_id.nunique()==6870 and x.groupby("event_id").sequence_group.nunique().max()==1,"group mapping")
    check(np.isfinite(x[L+E]).all().all() and (x[L+E]>=0).all().all(),"invalid metric")
    seen=split_check(x)
    events,models=summaries(x)
    main,old,effects=paired(x,seen)
    for frame,name,keys,tol in [(events,"event_loss.csv",KEY+["event_id","sequence_group"],1e-11),
                                (models,"models.csv",KEY+["model"],1e-11),
                                (main,"paired_corrected.csv",["sample","weight"],1e-10),
                                (old,"paired.csv",["sample","weight"],1e-7),
                                (effects,"training_effect.csv",["sample","weight","trained"],1e-7)]:
        verify(frame,name,keys,tol)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for data,name in [(events,"event_loss"),(models,"models"),(main,"paired_corrected"),(old,"paired"),(effects,"training_effect")]:
            data.to_csv(args.out/(name+".csv"),index=False)
    print(main[(main.weight=="event")&main["sample"].isin(["new_CEED_north","new_CEED_south","new_INSTANCE"])][
          ["sample","north","south","N_minus_S","N_minus_S_lo","N_minus_S_hi"]].to_string(index=False))
if __name__=="__main__":
    main()

