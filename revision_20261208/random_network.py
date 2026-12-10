"""CPU frozen random-network supplement. Run python -B random_network.py.

Never deserializes weights. No adaptation, readout or structural target evaluation.
"""
from pathlib import Path
import os
import sys
import hashlib
import json
import time
import random
from unittest.mock import patch
os.environ["CUDA_VISIBLE_DEVICES"]=""
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
OUT=HERE/"random_network"
ROOT=HERE.parent
SEEDS=(2026120801,2026120802,2026120803)
IDS=tuple(f"{p}{i}{j}{k}" for p in "CX" for i in range(6) for j in range(4) for k in range(3))
WIDTH={"phasenet":256,"eqtransformer":32}


def refuse_weights(event,args):
    if event!="open" or not isinstance(args[0],(bytes,str)):
        return
    name=os.fsdecode(args[0]).replace("\\","/").lower()
    if ".pt.v" in name or name.endswith((".pt",".pth",".ckpt",".safetensors",".bin")) or "/adapt/" in name:
        raise PermissionError("Random-control process may not read checkpoints or adaptation outputs")


if __name__=="__main__":
    sys.addaudithook(refuse_weights)

import adapt
import numpy as np
import torch
from seisbench.models import PhaseNet,EQTransformer
from seisstruct.models import trainable_parameters
from seisstruct.runtime import atomic_json,atomic_npz,sha256_file


def make(arch,seed):
    """Read configuration only. Constructor initializers and fixed norm defaults are left intact."""
    meta_path=ROOT/f"assets/models/seisbench_{arch}"/("original.json.v2" if arch=="phasenet" else "original.json.v3")
    meta=json.loads(meta_path.read_text(encoding="utf8"))
    args=dict(meta["model_args"])
    args["component_order"]=args.get("component_order",meta.get("component_order"))
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if arch=="eqtransformer":
        args.update(in_samples=6000,sampling_rate=100,phases="PS")
        if args["original_compatible"]!="conservative":
            raise ValueError("Wrong EQTransformer variant")
        model=EQTransformer(**args)
    else:
        model=PhaseNet(**args)
    model.default_args.update(meta.get("default_args",{}))
    model._seisstruct_contract={"name":arch}
    model.eval().requires_grad_(False)
    if (model.in_samples,model.component_order)!={"phasenet":(3001,"ENZ"),"eqtransformer":(6000,"ZNE")}[arch]:
        raise ValueError("Model input contract differs")
    return model, dict(metadata_sha256=sha256_file(meta_path),constructor=args,defaults=meta.get("default_args",{}))


def fingerprint(model):
    h=hashlib.sha256()
    for n,t in model.state_dict().items():
        if t.device.type!="cpu" or not torch.isfinite(t).all():
            raise ValueError("Bad CPU initialization")
        h.update(n.encode())
        h.update(t.detach().contiguous().numpy().tobytes())
    weights={n:hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
             for n,t in trainable_parameters(model)}
    return dict(state_sha256=h.hexdigest(),matrix_sha256=weights)


def frozen_set(arch):
    models=[]
    state=[]
    for seed in SEEDS:
        model,spec=make(arch,seed)
        identity=fingerprint(model)
        other,_=make(arch,seed)
        if fingerprint(other)!=identity:
            raise ValueError("Seed did not reproduce constructor initialization")
        models.append(model)
        state.append(identity)
    if len(set(d["state_sha256"] for d in state))!=len(SEEDS):
        raise ValueError("Duplicate model initialization")
    for name in state[0]["matrix_sha256"]:
        if len({d["matrix_sha256"][name] for d in state})!=len(SEEDS):
            raise ValueError(f"Shared selected weight matrix {arch}: {name}")
    return models,state,spec


@torch.inference_mode()
def extract(models,raw):
    x=adapt.preprocess(models[0],raw)
    values=[]
    for model in models:
        _,rep=adapt.predict(model,x)
        if not torch.isfinite(rep).all() or rep.shape[0]!=48:
            raise FloatingPointError("Invalid per-trace representation")
        values.append(np.median(rep.numpy(),axis=0))
    return np.array(values),hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def validate(a,arch):
    if a.shape!=(144,3,WIDTH[arch]) or not np.isfinite(a).all():
        raise ValueError(f"Bad array shape or values {a.shape}")
    audit=[]
    for cohort,z in (("C",a[:72]),("X",a[72:])):
        for i,seed in enumerate(SEEDS):
            v=z[:,i].astype(np.float64)
            sd=v.std(axis=0)
            if not np.any(sd>0) or len(np.unique(v,axis=0))!=72:
                raise ValueError("No effective variation or duplicate medium representations")
            audit.append(dict(cohort=cohort,seed=seed,variable_columns=int(np.sum(sd>0)),
                              exact_constant_columns=int(np.sum(sd==0)),mean_sd=float(sd.mean()),
                              max_sd=float(sd.max()),median_sd=float(np.median(sd)),
                              centered_rank=int(np.linalg.matrix_rank(v-v.mean(axis=0)))))
        if not all(np.any(z[:,i]!=z[:,j]) for i,j in [(0,1),(1,2),(0,2)]):
            raise ValueError("Identical features from different initializations")
    return audit


def run():
    OUT.mkdir(exist_ok=True)
    start=time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with patch.object(torch,"load",side_effect=PermissionError("torch.load forbidden")),patch.object(
            torch.nn.Module,"load_state_dict",side_effect=PermissionError("load_state_dict forbidden")):
        for arch in ("phasenet","eqtransformer"):
            models,state,spec=frozen_set(arch)
            files={}
            features=[]
            for i,mid in enumerate(IDS):
                raw,shift,times,wh,lh=adapt.inputs(mid)
                observation=adapt.windows(raw,shift,times,adapt.reference()[0],mid,10.)
                width=models[0].in_samples
                xa=observation["waves"][adapt.A,:,:,:width].reshape(48,3,width)
                feature,input_hash=extract(models,xa)
                if i==0:
                    np.testing.assert_array_equal(feature,extract(models,xa)[0])
                features.append(feature)
                files[mid]=dict(waveform=wh,arrival_file=lh,normalized_A=input_hash)
                if (i+1)%12==0 or i==0:
                    print(arch,i+1,"of",len(IDS),round(time.monotonic()-start,1),"s",flush=True)
            if state!=[fingerprint(model) for model in models]:
                raise RuntimeError("Frozen state changed during extraction")
            values=np.stack(features)
            audit=validate(values,arch)
            path=OUT/f"{arch}.npz"
            atomic_npz(path,F=values,ids=np.array(IDS),seeds=np.array(SEEDS,dtype=np.int64))
            with np.load(path,allow_pickle=False) as d:
                np.testing.assert_array_equal(d["F"],values)
                np.testing.assert_array_equal(d["ids"],IDS)
                np.testing.assert_array_equal(d["seeds"],SEEDS)
            atomic_json(path.with_suffix(".json"),dict(
                arch=arch,device="cpu",threads=torch.get_num_threads(),torch=str(torch.__version__),
                initialization="SeisBench constructor defaults, random matrices, frozen default normalization; no parent checkpoint",
                no_weight_deserialization=True,recreated_each_seed=True,unchanged_after_inference=True,
                ids_order="C000..C532 then X000..X532 in radius-depth-contrast order",
                seeds=list(SEEDS),initializers=state,config=spec,shape=list(values.shape),
                readout_fitted=False,control_only=True,feature="adapt.predict time mean + population SD then coordinatewise median over 48 A traces",
                sources=adapt.SOURCES[adapt.A],reference_hashes=list(adapt.reference()[1:]),inputs=files,variation=audit,
                script_sha256=sha256_file(__file__),adapt_sha256=sha256_file(adapt.__file__),sha256=sha256_file(path)))
            print("Verified",arch,values.shape,audit,flush=True)


if __name__=="__main__":
    run()
