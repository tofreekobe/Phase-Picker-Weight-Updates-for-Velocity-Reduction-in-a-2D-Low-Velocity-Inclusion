"""Field supplement: CEED paired re-inference and archived INSTANCE reanalysis.

Run python -B field.py from revision_20261208. All source archives stay read-only.
"""
import hashlib
from itertools import combinations
import json
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "field"
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT),str(ROOT/"code/src"),str(ROOT/"code/scripts")]
REG = ROOT/"runs/sparc_extension_20261109_e3b_f8a63920c9"
EXT = ROOT/"runs/sparc_extension_20261109_e4_5e8836ecab"
INDEX = ROOT/"data/indices/ceed_nc_geographic_matched.csv"
MEMBER = REG/"analysis/model_training_membership.csv"
ORIGINAL = REG/"analysis/regional_test_behavior.csv"
N,S = ("NC_geographic_north","NC_geographic_south")
SEEDS = [20261109 + 101*i for i in range(8)]
SEED = 20261208
BOOT = 4000


def digest(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def jsonwrite(filename, v):
    (OUT/filename).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False), encoding="utf8")


def check_artifacts():
    manifest = {}
    for fold in (REG,EXT):
        entries = [it for p in (fold/"units").glob("*/commit.json")
                   for it in json.loads(p.read_text(encoding="utf8"))["artifacts"]]
        for it in entries:
            p = fold/it["path"].replace("\\","/")
            if p.suffix not in (".npz",".csv"):
                continue
            sha = digest(p)
            if sha != it["sha256"]:
                raise ValueError(f"Changed artifact {p}")
            manifest[p.relative_to(ROOT).as_posix()] = sha
        cfg = json.loads((fold/"config.json").read_text(encoding="utf8"))
        for key,val in cfg["input_hashes"].items():
            if key.endswith("run_manifest.json"):
                continue  # the manifest's review state can change after completion
            sha = digest(ROOT/key)
            if sha != val:
                raise ValueError(f"Changed input {key}")
            manifest[key] = sha
    if sum(k.endswith("/adaptation.npz") for k in manifest) != 16:
        raise ValueError("Missing adaptation receipts")
    return manifest


def run_inference(device="cuda"):
    import torch
    import run_real_region_adaptation as reg
    import run_instance_external_audit as ext
    from seisstruct.models import load_model,prepare_input
    torch.set_num_threads(4)
    reg.set_determinism(SEED)
    manifest = check_artifacts()
    print("Verified",len(manifest),"archive inputs",flush=True)
    c = pd.read_csv(INDEX)
    test = c[c.split=="test"].reset_index(drop=True)
    for path in ["scripts/dataset_io.py","code/src/seisstruct/models.py","data/indices/split_policy.json",*test.path.unique()]:
        manifest[path.replace("\\","/")] = digest(ROOT / path)
    full = reg._load_full_waveforms(test.sort_values(["path","row_index"]))
    print("Loaded",len(full),"CEED waveforms in RAM",flush=True)
    parent = load_model(ROOT,"phasenet","cpu")
    groups = []
    for scheme in ("archived","record_jitter"):
        waves,picks,starts = [],[],[]
        for row in test.itertuples(index=False):
            seed = reg.TEST_CROP_SEED if scheme=="archived" else int.from_bytes(
                    hashlib.sha256(f"{SEED}|CEED|{row.record_id}".encode()).digest()[:8],"little")
            w,p,s = reg._crop(full[row.record_id],row.p_sample,seed)
            waves.append(w)
            picks.append(p)
            starts.append(s)
        data = test[["record_id","event_id","sequence_group","station_id","region"]].copy()
        data["scheme"] = scheme
        data["pick"] = picks
        data["start"] = starts
        groups.append((data,prepare_input(parent,torch.from_numpy(np.stack(waves))),np.array(picks)))
        print(scheme,"P positions",data.pick.nunique(),int(data.pick.min()),int(data.pick.max()),flush=True)
    parent = parent.to(device)
    expected = pd.read_csv(ORIGINAL).set_index(["model_seed","trained_region"])
    residuals = []
    for trained,seed in [("parent",None)]+[(region,seed) for seed in SEEDS for region in (N,S)]:
        mod = parent if seed is None else ext._load_adapted_model(ROOT,REG,seed,trained,device)
        name = "parent" if seed is None else f"{trained[-5:]}_{seed}"
        for data,prepared,picks in groups:
            loss = np.empty(len(data),np.float32)
            errors = np.empty(len(data),int)
            for region in (N,S):
                sel = np.flatnonzero(data.region.eq(region))
                loss[sel],errors[sel] = ext._evaluate(mod,prepared[sel],picks[sel],device)
            if not np.isfinite(loss).all():
                raise ValueError("Nonfinite CEED inference")
            data["L_"+name] = loss
            data["E_"+name] = errors/100
            if data.scheme.iloc[0]=="archived" and seed is not None:
                for region in (N,S):
                    prior = expected.loc[(seed,trained),"test_region_"+region[-5:]+"_loss"]
                    current = float(loss[data.region.eq(region)].mean())
                    residuals.append(dict(seed=seed,trained=trained,test=region,prior=prior,
                                          inferred=current,absolute_difference=abs(prior-current)))
        print(name,flush=True)
    audit = pd.DataFrame(residuals)
    audit.to_csv(OUT/("ceed_reproduction.csv" if device=="cuda" else "ceed_cpu_comparison.csv"),index=False)
    print("Max archived mean difference",audit.absolute_difference.max(),flush=True)
    if device=="cpu":
        return audit
    if len(audit)!=32 or audit.absolute_difference.max()>1e-5:
        raise ValueError("CEED archived mean loss could not be reproduced")
    allrows = pd.concat([x[0] for x in groups],ignore_index=True)
    for key in ["record_id","event_id","sequence_group","station_id"]:
        allrows[key] = allrows[key].map(lambda x:hashlib.sha256(str(x).encode()).hexdigest()[:20])
    allrows.to_csv(OUT/"ceed_inference.csv",index=False,float_format="%.12g")
    jsonwrite("input_hashes.json",manifest)



def keyhash(x):
    return hashlib.sha256(str(x).encode()).hexdigest()[:20]


def overlap(t, q, train, test):
    row = dict(train=train,test=test,n_train=len(t),n_test=len(q))
    for k in ("record_id","event_id","sequence_group","station_id"):
        common = set(t[k].astype(str)) & set(q[k].astype(str))
        row[k+"_shared"] = len(common)
        row[k+"_test_rows_seen"] = int(q[k].astype(str).isin(common).sum())
    return row


def membership(c, ext):
    m = pd.read_csv(MEMBER).merge(c,on=["record_id","region"],how="left",validate="many_to_one")
    if len(m)!=16*353 or not m.split.eq("train").all() or m.duplicated(["model_seed","record_id"]).any():
        raise ValueError("Bad membership")
    training = m.drop_duplicates("record_id")
    details,rows,pairs = [],[],[]
    tests = {f"{reg[-5:]}_{split}":c[(c.region==reg)&(c.split==split)]
             for reg in (N,S) for split in ("test","validation")}
    tests["INSTANCE"] = ext
    for label,t in [("all_used",training),("north_used",training[training.region==N]),
                    ("south_used",training[training.region==S]),("all_eligible",c[c.split=="train"]),
                    ("validation",c[c.split=="validation"])]:
        for name,q in tests.items():
            if label=="validation" and name.endswith("_validation"):
                continue
            rows.append(overlap(t,q,label,name))
    rows.append(overlap(training[training.region==N],training[training.region==S],"north_used","south_used"))
    for reg in (N,S):
        g = m[m.region==reg]
        for seed,a in g.groupby("model_seed",sort=True):
            path = REG/f"units/model_{seed}"/reg/"adaptation.npz"
            with np.load(path) as f:
                picks = a.p_sample.to_numpy()-f["training_starts"]
            if len(picks)!=353 or picks.min()<500 or picks.max()>2200:
                raise ValueError("Training crop or membership mismatch")
            details.append(dict(region=reg,seed=seed,n=len(a),events=a.event_id.nunique(),
                         stations=a.station_id.nunique(),p_positions=len(set(picks)),
                         p_min=picks.min(),p_max=picks.max(),flagged_station_rows=a.station_holdout.sum()))
            for name,q in tests.items():
                rows.append(overlap(a,q,f"{reg[-5:]}_{seed}",name))
        for (seed_a,a),(seed_b,b) in combinations(g.groupby("model_seed",sort=True),2):
            x=overlap(a,b,seed_a,seed_b)
            x.update(region=reg,intersection_fraction=x["record_id_shared"]/len(a),
                     jaccard=x["record_id_shared"]/(len(a)+len(b)-x["record_id_shared"]))
            pairs.append(x)
    pd.DataFrame(rows).to_csv(OUT/"split_overlap.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"training_crops.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"training_pairs.csv",index=False)
    return training


def instance():
    meta = pd.read_csv(EXT/"analysis/external_records.csv",dtype={"event_id":str})
    source = pd.read_csv(ROOT/"data/indices/all_records.csv",dtype={"event_id":str},low_memory=False)
    source = source[(source.dataset=="INSTANCE") & (source.split=="external_test")].reset_index(drop=True)
    for key in ("record_id","event_id","sequence_group","station_id","p_sample","p_uncertainty_s"):
        np.testing.assert_array_equal(meta[key].to_numpy(),source[key].to_numpy())
    if meta.record_id.duplicated().any() or len(meta)!=6396:
        raise ValueError("Unexpected INSTANCE membership")
    ref = pd.read_csv(EXT/"analysis/model_summary.csv")
    diffs = []
    with np.load(EXT/"analysis/per_record_metrics.npz") as a:
        for row in ref.itertuples(index=False):
            name = row.model_label.replace("|","__")
            short = "parent" if name=="parent" else name.replace("NC_geographic_","").replace("__seed=","_")
            vals = a[name+"__loss"]
            peaks = a[name+"__peak_error_samples"]
            meta["L_"+short] = vals
            meta["E_"+short] = peaks/100
            check = [abs(vals.mean(dtype=np.float64)-row.mean_loss),
                     abs(meta.groupby("sequence_group")["L_"+short].mean().mean()-row.sequence_equal_mean_loss),
                     abs(np.mean(peaks<=10)-row.fraction_peak_error_le_0_10s)]
            diffs.append(dict(model=short,max_difference=max(check)))
    if len(diffs)!=17 or max(x["max_difference"] for x in diffs)>1e-6:
        raise ValueError("External summaries do not reproduce")
    pd.DataFrame(diffs).to_csv(OUT/"instance_reproduction.csv",index=False)
    return meta


def aggregate(d, label, rows):
    """Paired comparisons resample full sequence clusters including all models jointly."""
    d = d.copy()
    for reg in ("north","south","parent"):
        names = [reg] if reg=="parent" else [reg+"_"+str(s) for s in SEEDS]
        d[reg] = d[["L_"+n for n in names]].mean(axis=1)
        d[reg+"_hit"] = (d[["E_"+n for n in names]]<=.10).mean(axis=1)
    cols = ["north","south","parent","north_hit","south_hit","parent_hit"]
    if not np.isfinite(d[cols]).all().all() or d.groupby("event_id").sequence_group.nunique().max()!=1:
        raise ValueError("Missing value or event mapped to multiple sequences")
    clusters = d.sequence_group.nunique()
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(clusters,np.full(clusters,1/clusters),size=BOOT)
    event = d.groupby(["sequence_group","event_id"])[cols].mean().reset_index()
    seq = d.groupby("sequence_group")[cols].mean().reset_index()
    if label in ("CEED_archived_north","CEED_archived_south","CEED_record_jitter_north","CEED_record_jitter_south","INSTANCE","new_CEED_north","new_CEED_south","new_INSTANCE"):
        view = event.copy()
        if label in ("INSTANCE","new_INSTANCE"):
            for key in ("sequence_group","event_id"):
                view[key] = view[key].map(keyhash)
        view.to_csv(OUT/f"{label}_event.csv",index=False)
    for weighting,f in (("record",d),("event",event),("sequence",seq)):
        groups = f.groupby("sequence_group")
        sums = groups[cols].sum().to_numpy(dtype=float)
        den = groups.size().to_numpy()
        point = sums.sum(axis=0)/den.sum()
        sim = counts @ sums / (counts@den)[:,None]
        row = dict(sample=label,weight=weighting,records=len(d),events=len(event),sequences=clusters,
                   **dict(zip(cols,point)))
        for desc,i,j in [("N_minus_S",0,1),("P_minus_N",2,0),("P_minus_S",2,1),
                         ("N_minus_S_hit",3,4),("N_minus_P_hit",3,5),("S_minus_P_hit",4,5)]:
            row[desc]=point[i]-point[j]
            row[desc+"_lo"],row[desc+"_hi"]=np.quantile(sim[:,i]-sim[:,j],[.025,.975])
        rows.append(row)


def summary():
    c = pd.read_csv(INDEX)
    ext = instance()
    used = membership(c,ext)
    inf = pd.read_csv(OUT/"ceed_inference.csv",dtype={k:str for k in ["record_id","station_id","event_id","sequence_group"]})
    t = c[c.split=="test"]
    rows=[]
    for (scheme,reg),a in inf.groupby(["scheme","region"]):
        if set(a.record_id) != set(t[t.region==reg].record_id.map(keyhash)) or len(a)!=237:
            raise ValueError("CEED test identity mismatch")
        label = "CEED_"+scheme+"_"+reg[-5:]
        aggregate(a,label,rows)
        seen = a.station_id.isin(used.station_id.map(keyhash))
        for name,sub in (("seen",a[seen]),("unseen",a[~seen])):
            aggregate(sub,label+"_"+name,rows)
    aggregate(ext,"INSTANCE",rows)
    largest = ext.sequence_group.value_counts().index[0]
    aggregate(ext[ext.sequence_group!=largest],"INSTANCE_except_largest",rows)
    aggregate(ext[ext.p_uncertainty_s<=.1],"INSTANCE_high_confidence",rows)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"paired.csv",index=False)
    stats = dict(n_bootstrap=BOOT,seed=SEED,cluster="sequence_group",
                 n_largest_instance=int((ext.sequence_group==largest).sum()),
                 instance_sequences=int(ext.sequence_group.nunique()),
                 original_test_positions=int(inf[inf.scheme=="archived"].pick.nunique()),
                 independent_test_positions=int(inf[inf.scheme=="record_jitter"].pick.nunique()),
                 used_stations=int(used.station_id.nunique()),
                 flagged_train_records=int(used.station_holdout.sum()))
    jsonwrite("design.json",stats)
    print(result[~result["sample"].str.endswith("seen")][["sample","weight","records","events","sequences","north","south","parent","N_minus_S","N_minus_S_lo","N_minus_S_hi","north_hit","south_hit","parent_hit"]].to_string(index=False))
    return result




def corrected():
    folder = OUT/"corrected"
    plan = json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    if digest(OUT/"field_retrain.py")!=plan["hashes"]["field_retrain.py"]:
        raise ValueError("Protocol hash changed")
    for key,sha in plan["hashes"].items():
        if key!="field_retrain.py" and digest(ROOT/key)!=sha:
            raise ValueError(f"Changed source {key}")
    c = pd.read_csv(INDEX)
    membership = pd.read_csv(MEMBER)
    used = c[c.record_id.isin(membership.record_id)]
    ce = pd.read_csv(OUT/"ceed_inference.csv")
    ce = ce[ce.scheme=="record_jitter"].copy().reset_index(drop=True)
    external = instance()
    old_ce = ce.copy()
    old_external = external.copy()
    frames = [("ceed",ce),("instance",external)]
    with np.load(folder/"parent.npz") as parent:
        for name,d in frames:
            ids = d.record_id if name=="ceed" else d.record_id.map(keyhash)
            np.testing.assert_array_equal(ids,parent[name+"_record_hash"])
            np.testing.assert_array_equal(d.L_parent.to_numpy(dtype=np.float32),parent[name+"_loss"])
            np.testing.assert_array_equal(np.rint(d.E_parent*100),parent[name+"_error"])
    checks=[]
    for seed in SEEDS:
        for region in (N,S):
            tag = f"{region[-5:]}_{seed}"
            path = folder/f"{tag}.npz"
            log = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            if digest(path)!=log["sha256"]:
                raise ValueError("Checkpoint hash differs")
            actual = membership[(membership.model_seed==seed)&(membership.region==region)]
            with np.load(path) as a:
                np.testing.assert_array_equal(actual.record_id.map(keyhash),a["record_hash"])
                rng=np.random.default_rng(seed+int(region==S))
                ids=np.concatenate([rng.permutation(353) for i in range(10)])[:3200].reshape(200,16)
                np.testing.assert_array_equal(a["batch_indices"],ids)
                if (len(a["parameter_names"])!=19 or len(a["loss_history"])!=200
                        or not np.isfinite(a["loss_history"]).all() or not all(
                             np.isfinite(a[f"adapted_{i:02d}"]).all() for i in range(19))):
                    raise ValueError("Unexpected training budget or weights")
                checks.append(dict(**log,first_batch_loss=a["loss_history"][0],last_batch_loss=a["loss_history"][-1],
                                   p_min=a["p_samples"].min(),p_max=a["p_samples"].max()))
                for name,d in frames:
                    d["L_"+tag] = a[name+"_loss"].astype(float)
                    d["E_"+tag] = a[name+"_error"]/100
    pd.DataFrame(checks).to_csv(OUT/"training_corrected.csv",index=False)
    out=[]
    changes=[]
    def compare(d, prior, key):
        aggregate(d,key,out)
        # Keep identical inputs and weight groups when comparing before and after correction.
        work = d.copy()
        for which in ("north","south"):
            cols=["L_"+which+"_"+str(seed) for seed in SEEDS]
            work[which]=prior.loc[d.index,cols].mean(axis=1)-d[cols].mean(axis=1)
        event=work.groupby(["sequence_group","event_id"])[["north","south"]].mean().reset_index()
        seq=work.groupby("sequence_group")[["north","south"]].mean().reset_index()
        for weighting,sub in [("record",work),("event",event),("sequence",seq)]:
            agg=sub.groupby("sequence_group")
            n=agg.ngroups
            m=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=BOOT)
            sim=m@agg[["north","south"]].sum().to_numpy()/(m@agg.size().to_numpy())[:,None]
            for i,group in enumerate(("north","south")):
                lo,hi=np.quantile(sim[:,i],[.025,.975])
                changes.append(dict(sample=key,weight=weighting,trained=group,
                                    old_minus_corrected=sub[group].mean(),lo=lo,hi=hi))
    for region,d in ce.groupby("region"):
        name="new_CEED_"+region[-5:]
        compare(d,old_ce,name)
        seen=d.station_id.isin(used.station_id.map(keyhash))
        for suffix,sub in [("seen",d[seen]),("unseen",d[~seen])]:
            compare(sub,old_ce,name+"_"+suffix)
    compare(external,old_external,"new_INSTANCE")
    largest=external.sequence_group.value_counts().index[0]
    compare(external[external.sequence_group!=largest],old_external,"new_INSTANCE_except_largest")
    compare(external[external.p_uncertainty_s<=.1],old_external,"new_INSTANCE_high_confidence")
    pd.DataFrame(changes).to_csv(OUT/"training_effect.csv",index=False)
    result=pd.DataFrame(out)
    result.to_csv(OUT/"paired_corrected.csv",index=False)
    print(result[(result.weight=="event") | result["sample"].eq("new_INSTANCE")][
        ["sample","weight","records","events","sequences","north","south","parent","N_minus_S",
         "N_minus_S_lo","N_minus_S_hi","north_hit","south_hit","parent_hit"]].to_string(index=False))
    return result


def render_report():
    prior=pd.read_csv(OUT/"paired.csv")
    corrected_rows=pd.read_csv(OUT/"paired_corrected.csv")
    tbl=pd.concat([prior,corrected_rows],ignore_index=True).set_index(["sample","weight"])
    change=pd.read_csv(OUT/"training_effect.csv").set_index(["sample","weight","trained"])
    train=pd.read_csv(OUT/"training_corrected.csv")
    old=pd.read_csv(OUT/"ceed_reproduction.csv")
    cpu=pd.read_csv(OUT/"ceed_cpu_comparison.csv")
    configs=json.loads((OUT/"design.json").read_text())
    def table(items):
        lines=['<div class="scroll"><table><thead><tr><th>测试样本与权重</th><th>道 / 事件 / 序列</th><th>父模型</th><th>北训</th><th>南训</th><th>北训减南训 [95% 区间]</th></tr></thead><tbody>']
        for key,w,title in items:
            a=tbl.loc[(key,w)]
            lines.append(f'<tr><td>{title}</td><td>{int(a.records)} / {int(a.events)} / {int(a.sequences)}</td><td>{a.parent:.5f}</td><td>{a.north:.5f}</td><td>{a.south:.5f}</td><td>{a.N_minus_S:+.5f} [{a.N_minus_S_lo:+.5f}, {a.N_minus_S_hi:+.5f}]</td></tr>')
        return ''.join(lines)+'</tbody></table></div>'
    def effect(items):
        lines=['<div class="scroll"><table><thead><tr><th>独立移窗测试</th><th>北训旧损失减新损失</th><th>南训旧损失减新损失</th><th>新模型命中率<br>父 / 北 / 南</th></tr></thead><tbody>']
        for key,w,title in items:
            a=tbl.loc[(key,w)]
            cells=[]
            for region in ("north","south"):
                b=change.loc[(key,w,region)]
                cells.append(f'<td>{b.old_minus_corrected:+.5f} [{b.lo:+.5f}, {b.hi:+.5f}]</td>')
            lines.append(f'<tr><td>{title}</td>'+''.join(cells)+f'<td>{a.parent_hit*100:.1f} / {a.north_hit*100:.1f} / {a.south_hit*100:.1f}%</td></tr>')
        return ''.join(lines)+'</tbody></table></div>'
    ce=[("new_CEED_north","event","北区 · 事件等权"),("new_CEED_south","event","南区 · 事件等权"),
        ("new_CEED_north_unseen","event","北区未见台站 · 事件等权"),
        ("new_CEED_south_unseen","event","南区未见台站 · 事件等权")]
    ex=[("new_INSTANCE","record","全部 · 记录等权"),("new_INSTANCE","event","全部 · 事件等权"),
        ("new_INSTANCE","sequence","全部 · 序列等权"),
        ("new_INSTANCE_except_largest","record","去最大序列 · 记录等权"),
        ("new_INSTANCE_high_confidence","sequence","标注不确定度 ≤0.1 s · 序列等权")]
    originals=[("CEED_archived_north","record","旧窗北区 · 记录等权"),("CEED_archived_south","record","旧窗南区 · 记录等权"),
               ("CEED_record_jitter_north","event","改窗北区 · 事件等权"),("CEED_record_jitter_south","event","改窗南区 · 事件等权"),
               ("INSTANCE","record","意大利 · 记录等权"),("INSTANCE","sequence","意大利 · 序列等权")]
    an=tbl.loc[("new_CEED_north","event")]
    ass=tbl.loc[("new_CEED_south","event")]
    msg=("南训模型在两区的平均损失都较低，北区差值的区间包含零" if min(an.N_minus_S,ass.N_minus_S)>0 else
         "北训模型在两区损失都较低" if max(an.N_minus_S,ass.N_minus_S)<0 else
         "两区损失排序不同，需结合区间和未见台站子集判断")
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>区域适配复核 · CEED 与 INSTANCE</title>
<style>body{{max-width:1030px;margin:32px auto;padding:0 5%;font:16px/1.8 'Microsoft YaHei',sans-serif;color:#18374a}}h1,h2{{line-height:1.4}}h2{{font-size:21px;border-top:1px solid #bdd1da;padding-top:19px;margin-top:30px}}strong,a{{color:#11685e}}aside{{background:#eaf5f3;padding:18px 21px;border-left:4px solid #14746b}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}}th,td{{padding:8px 9px;text-align:right;border-bottom:1px solid #d7e3e7}}td:first-child,th:first-child{{text-align:left}}th{{background:#e7eff3}}small{{color:#477081}}pre{{background:#f4f7fa;padding:12px;overflow:auto}}@media print{{body{{font-size:11pt;margin:0;padding:0}}table{{font-size:8pt}}th,td{{padding:3px}}table,aside,h2{{break-inside:avoid}}h2{{break-after:avoid}}}}</style>
<small>补充研究　/　2026 年 12 月 8 日　/　PhaseNet　/　探索性复核</small>
<h1>固定测试事件，再比较训练区</h1>
<aside>逐条独立裁窗重训后，在 CEED 两个测试区按事件等权计算，{msg}。两组训练样本都来自加州北部 NCEDC 档案。这里只有两个按地理位置划出的子区，结果限于已测试的检查点与样本，不能归因于地下结构。</aside>
<h2>1　训练裁窗和测试裁窗分别改了什么</h2>
<p>原代码每条记录都用相同种子重新抽取裁窗起点。核对 16 组保存的起点后，每个模型的 353 条训练记录只有一种窗内 P 位置，各模型之间位置不同。原测试 474 条的 P 标签均在零起算第 1054 个样点。仅改变测试裁窗后有 {configs['independent_test_positions']} 种位置，保持这批测试窗不变再重训，各模型训练标签分布在 {train.n_positions.min()}–{train.n_positions.max()} 个不同位置。</p>
<p>两区各 8 个模型从同一 PhaseNet 父权重开始。沿用原训练成员、顺序、批次种子、19 组卷积权重和 Adam 优化器，学习率 10⁻⁴，200 步，每批 16 条。只将裁窗随机数流绑定到原种子与记录 ID。保留 100 Hz、3001 点及窗内第 500–2200 样点的标签约束。测试时所有模型共用同一组窗口。人工标签仍参与选窗，结果限定于已有事件窗内的拾取，不能外推到连续流检测。</p>
<h2>2　纠正后的 CEED 测试</h2>{table(ce)}
<p>损失是正类权重 10、目标标准差 0.10 秒的 P 相高斯标签二元交叉熵，越低越好。表中差值为北训减南训，正值表示南训损失更低。每道先平均同一训练区的八个模型，再在事件内平均。未见台站限定为所有适配训练成员都没有使用的台站。该子集沿用了相同检查点，未对父模型预训练资料做台站排重。</p>
<p>北、南两区训练并集各 481 条，同区模型两两共享记录数中位数 264、263 条。两区适配训练合计 962 条，与测试记录、事件和序列 ID 均无交叉。北区测试的 96 个台站中有 60 个、南区 67 个中有 47 个出现在适配训练中，分别涉及 168 和 174 道。原数据中的台站留出标志没有用作训练筛选条件，标记为留出的记录仍有 144 条进入适配训练。两区训练集之间共享 2 个启发式序列组和 4 个台站。</p>
<h2>3　INSTANCE 的加权方式会改变问题</h2>{table(ex)}
<p>意大利样本中有 336 个台站。重训模型按记录等权时北训的平均损失较低，按序列等权时南训较低。两种差值区间均包含零。最大序列组含 4865 道，占 76.1%。按记录等权回答平均一道的表现，按序列等权则减少大序列对结论的影响。去最大序列与高置信标注两行只是敏感性检查。INSTANCE 与本次 CEED 适配训练的记录、事件、序列及台站 ID 交集均为零，无法从这一点排除父模型预训练或不同目录别名的影响。索引的 within_dataset_split 仅供库内诊断，全部 6396 道均按 external_test 评估，没有参与本次训练。</p>
<h2>4　只改变训练裁窗的配对差异</h2>{effect(ce+ex[:3])}
<p>正差值表示纠正训练窗后损失下降。命中率按全窗 P 概率最大处与人工标注相差不超过 0.10 秒计算，未设置信心阈值。较低的概率损失未必伴随更高的命中率。</p>
<h2>5　保留原检查点的对照</h2>{table(originals)}
<p>重建原 CEED 测试的 32 个模型与测试区均值，原设备与分批方法的最大绝对差为 {old.absolute_difference.max():.3g}，CPU 对照为 {cpu.absolute_difference.max():.3g}。INSTANCE 原结果来自已校验的逐道数组。重测前按旧流程分别恢复 CEED 的确定性卷积配置及 INSTANCE 的默认配置。两套测试的父模型逐道损失和 INSTANCE 峰值误差均复现。</p>
<p>区间按序列整组有放回重抽 4000 次，固定种子 20261208，取 2.5% 和 97.5% 分位数。每次在相同样本上比较各模型，按表中单位重新分配权重。序列组由 72 小时、约 20 千米范围内事件传递合并，是经验分组。区间只描述固定训练结果对测试样本的敏感性，没有重抽训练集、独立区域或台站，也未校正多项比较。旧结果已知后才设计这次修正，不能视为独立确认性检验。</p>
<h2>数据与复算</h2>
<p><a href="https://huggingface.co/datasets/AI4EPS/CEED">AI4EPS / CEED 数据卡</a>标记 MIT，说明见 <a href="https://arxiv.org/abs/2502.11500">Zhu 等（2025）</a>，档案引用 <a href="https://doi.org/10.7932/NCEDC">NCEDC</a> 和 <a href="https://doi.org/10.7909/C3WD3xH1">SCEDC</a>。本次仅使用 NCEDC 的 2023 与 2024 年样本。<a href="https://www.pi.ingv.it/banche-dati/instance/">INGV / INSTANCE</a> 标记 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>，来源为 Michelini 等（2021），<a href="https://doi.org/10.13127/instance">数据 DOI</a>。沿用本地 10k 地面运动样例中符合速度、分量及标签条件的 6396 道。处理包括筛选、移窗、标准化和模型计算。本目录只提供派生结果、参数和程序，不附原始波形。</p>
<p>在 revision_20261208 中使用已配置的 Python 3.13 和 CUDA 环境，保留原项目目录层级。依次复算旧检查点、逐记录裁窗训练和汇总。重复执行时会检查模型哈希并跳过已完成训练。完整重训可在独立副本中使用空的 field/corrected 目录。</p>
<pre>.runtime/python.exe -B -X utf8 field.py infer
.runtime/python.exe -B -X utf8 field/field_retrain.py
.runtime/python.exe -B -X utf8 field.py report</pre>
<p><a href="paired_corrected.csv">重训后配对表</a>　<a href="training_effect.csv">训练修正差值</a>　<a href="paired.csv">旧模型对照</a>　<a href="split_overlap.csv">分割重叠</a>　<a href="training_pairs.csv">同区模型重叠</a>　<a href="corrected/protocol.json">修正参数与输入哈希</a></p>
</html>"""
    (OUT/"区域适配复核.html").write_text(doc,encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["infer","report","legacy"],nargs="?",default="report")
    args=p.parse_args()
    if args.action=="infer":
        run_inference("cpu")
        run_inference()
    summary()
    if args.action=="report":
        corrected()
        render_report()

