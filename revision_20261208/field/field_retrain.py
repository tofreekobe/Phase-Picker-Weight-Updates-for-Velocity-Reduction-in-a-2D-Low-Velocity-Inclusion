"""Exploratory CEED crop correction. Reuses the old model, matched subsets and budget.

Run from revision_20261208 with python -B field/field_retrain.py. Never select on
test scores. No raw or filtered observations are saved.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import field as f
from seisstruct.models import load_model,prepare_input,p_loss,trainable_parameters
from seisstruct.runtime import set_determinism
import run_instance_external_audit as ext
import run_real_region_adaptation as reg
import torch

DIR=HERE/"corrected"
DIR.mkdir(exist_ok=True)
DEVICE="cuda"


def crops(rows,waves,seed,model):
    cropped=[]
    picks=[]
    starts=[]
    for row in rows.itertuples(index=False):
        stream=int.from_bytes(hashlib.sha256(f"{seed}|CEED|{row.record_id}".encode()).digest()[:8],"little")
        wave,pick,start=reg._crop(waves[row.record_id],row.p_sample,stream)
        cropped.append(wave)
        picks.append(pick)
        starts.append(start)
    if len(set(picks))<2:
        raise ValueError("Constant crop target")
    return prepare_input(model,torch.from_numpy(np.stack(cropped))),np.array(picks),np.array(starts)


def fit(rows,full,seed,region,check_historical_checkpoint=True):
    crop_seed=seed+int(region==f.S)
    template=load_model(f.ROOT,"phasenet","cpu")
    x,p,starts=crops(rows,full,crop_seed,template)
    if check_historical_checkpoint:
        original=f.REG/f"units/model_{seed}"/region/"adaptation.npz"
        with np.load(original) as old:
            if len(set(rows.p_sample.to_numpy()-old["training_starts"]))!=1:
                raise ValueError("Original training membership order changed")
            for i,n in enumerate(old["parameter_names"]):
                np.testing.assert_array_equal(template.state_dict()[str(n)].numpy(),old[f"parent_{i:02d}"])
    set_determinism(crop_seed)
    model=load_model(f.ROOT,"phasenet",DEVICE)
    names,weights=zip(*trainable_parameters(model))
    opt=torch.optim.Adam(weights,lr=reg.LEARNING_RATE)
    x=x.to(DEVICE)
    y=torch.as_tensor(p,dtype=torch.float32,device=DEVICE)
    rng=np.random.default_rng(crop_seed)
    count=reg.TRAIN_STEPS*reg.BATCH_SIZE
    ids=np.concatenate([rng.permutation(len(p)) for _ in range((count+len(p)-1)//len(p))])[:count]
    batches=ids.reshape(reg.TRAIN_STEPS,reg.BATCH_SIZE)
    history=[]
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        loss=p_loss(model,x[batch],y[batch])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        for w in weights:
            if w.grad is not None and not torch.isfinite(w.grad).all():
                raise ValueError("Nonfinite gradient")
        opt.step()
        history.append(loss.detach().item())
    arrays=dict(record_hash=np.array([f.keyhash(r) for r in rows.record_id]),p_samples=p,
                crop_starts=starts,batch_indices=batches,loss_history=np.array(history),
                parameter_names=np.asarray(names),
                **{f"adapted_{i:02d}":w.detach().cpu().numpy() for i,w in enumerate(weights)})
    return model,arrays


def evaluate_ceed(model,ce,cp,test):
    losses=np.empty(len(cp),np.float32)
    errors=np.empty(len(cp),int)
    for region in (f.N,f.S):
        sel=np.flatnonzero(test.region.eq(region))
        losses[sel],errors[sel]=ext._evaluate(model,ce[sel],cp[sel],DEVICE)
    return losses,errors


def evaluate_instance(model,ix,ip):
    # The pre-existing E4 audit used cuDNN defaults. E3B used deterministic kernels.
    try:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic=False
        return ext._evaluate(model,ix,ip,DEVICE)
    finally:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True


def main():
    start=time.monotonic()
    torch.set_num_threads(3)
    set_determinism(f.SEED)
    manifest=f.check_artifacts()
    cohort=pd.read_csv(f.INDEX)
    train=pd.read_csv(f.MEMBER).merge(cohort,on=["record_id","region"],how="left",validate="many_to_one")
    test=cohort[cohort.split=="test"].reset_index(drop=True)
    if len(train)!=16*353 or not train.split.eq("train").all() or len(test)!=474:
        raise ValueError("CEED membership mismatch")
    assert (reg.TRAIN_STEPS,reg.BATCH_SIZE,reg.LEARNING_RATE)==(200,16,.0001)
    assert reg.MODEL_SEEDS==tuple(f.SEEDS)
    combined=pd.concat([train.drop_duplicates("record_id"),test],ignore_index=True)
    assert len(combined)==962+474
    source=pd.read_csv(f.ROOT/"data/indices/all_records.csv",low_memory=False)
    source=source[(source.dataset=="INSTANCE") & (source.split=="external_test")].reset_index(drop=True)
    for rel in [*combined.path.unique(),*source.path.unique(),"code/src/seisstruct/models.py","scripts/dataset_io.py"]:
        manifest[rel.replace("\\","/")]=f.digest(f.ROOT/rel)
    manifest["field_retrain.py"]=f.digest(Path(__file__))
    plan=dict(locked_before_retraining=True,scope="Exploratory correction after reviewing the existing results. No tuning.",
              n_models=16,steps=200,lr=.0001,batch_size=16,seed_policy="sha256(crop_seed|CEED|record_id), first eight bytes little endian",
              training="same 353 ordered records per old model; old crop seed, batch-order seed and optimizer; label-relative crop [500,2200] independently per record",
              test="CEED record_jitter with 20261208 as crop seed, INSTANCE unchanged; 0.10 s global P peak hit; sequence-cluster 4000 bootstrap resamples",
              hashes=manifest,torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    plan_path=DIR/"protocol.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf8"))!=plan:
        raise ValueError("Different rerun protocol or inputs")
    plan_path.write_text(json.dumps(plan,indent=2),encoding="utf8")
    print("Loading CEED",flush=True)
    full=reg._load_full_waveforms(combined.sort_values(["path","row_index"]))
    reg.dataset_io.parquet_group.cache_clear()
    template=load_model(f.ROOT,"phasenet","cpu")
    ce,cp,cs=crops(test,full,f.SEED,template)
    old=pd.read_csv(HERE/"ceed_inference.csv")
    old=old[old.scheme=="record_jitter"]
    np.testing.assert_array_equal(old.record_id,test.record_id.map(f.keyhash))
    np.testing.assert_array_equal(old.pick,cp)
    np.testing.assert_array_equal(old.start,cs)
    print("Loading INSTANCE",flush=True)
    w,ip,meta,failures=ext._load_crops(f.ROOT,source)
    prior=pd.read_csv(f.EXT/"analysis/external_records.csv")
    assert not failures and len(w)==6396
    np.testing.assert_array_equal(meta.record_id,prior.record_id)
    np.testing.assert_array_equal(ip,prior.crop_p_sample)
    ix=prepare_input(template,torch.from_numpy(w))
    del w
    parent=template.to(DEVICE)
    ce_base=evaluate_ceed(parent,ce,cp,test)
    in_base=evaluate_instance(parent,ix,ip)
    with np.load(f.EXT/"analysis/per_record_metrics.npz") as raw:
        np.testing.assert_array_equal(in_base[0],raw["parent__loss"])
        np.testing.assert_array_equal(in_base[1],raw["parent__peak_error_samples"])
    np.testing.assert_array_equal(ce_base[0],old.L_parent.to_numpy(dtype=np.float32))
    np.savez_compressed(DIR/"parent.npz",ceed_loss=ce_base[0],ceed_error=ce_base[1],
                        instance_loss=in_base[0],instance_error=in_base[1],
                        ceed_record_hash=np.array(list(test.record_id.map(f.keyhash))),
                        instance_record_hash=np.array(list(meta.record_id.map(f.keyhash))))
    print("Parent controls verified",time.monotonic()-start,flush=True)
    for seed in f.SEEDS:
        for region in (f.N,f.S):
            tag=f"{region[-5:]}_{seed}"
            path=DIR/f"{tag}.npz"
            receipt=path.with_suffix(".json")
            if path.exists() and receipt.exists():
                if f.digest(path)!=json.loads(receipt.read_text())["sha256"]:
                    raise ValueError("Modified checkpoint")
                continue
            t=time.monotonic()
            rows=train[(train.region==region)&(train.model_seed==seed)].reset_index(drop=True)
            assert len(rows)==353
            model,a=fit(rows,full,seed,region)
            a["ceed_loss"],a["ceed_error"]=evaluate_ceed(model,ce,cp,test)
            a["instance_loss"],a["instance_error"]=evaluate_instance(model,ix,ip)
            if not np.isfinite(a["ceed_loss"]).all() or not np.isfinite(a["instance_loss"]).all():
                raise ValueError("Nonfinite evaluation")
            tmp=path.with_suffix(".partial")
            with tmp.open("wb") as out:
                np.savez_compressed(out,**a)
            tmp.replace(path)
            note=dict(sha256=f.digest(path),model=tag,n_positions=len(set(a["p_samples"])),
                      elapsed_s=time.monotonic()-t,train_records=len(rows),n_batches=len(a["batch_indices"]))
            receipt.write_text(json.dumps(note,indent=2),encoding="utf8")
            print(note,flush=True)
            del model,a
    print("Finished",time.monotonic()-start,flush=True)


if __name__=="__main__":
    main()

