"""Weight observables and a fixed-hyperparameter, group-isolated structure reader.

Gradient responses at a fixed anchor are not evidence of stored structure.
Weight deltas must be computed against the same verified parent checkpoint.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .runtime import RunStore,atomic_npz,atomic_json,sha256_file


def weight_delta(parent,adapted,names):
    if not names or len(names)!=len(set(names)):raise ValueError('Unique parameter names required')
    vectors=[]
    for name in names:
        if name not in parent or name not in adapted or parent[name].shape!=adapted[name].shape:raise ValueError('Different parameter coordinate systems')
        a=parent[name].detach().cpu().double();b=adapted[name].detach().cpu().double()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite parameter')
        vectors.append((b-a).reshape(-1).numpy())
    return np.concatenate(vectors)


def delta_summary(a,b):
    a=np.asarray(a,dtype=np.float64).ravel();b=np.asarray(b,dtype=np.float64).ravel()
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Incompatible vectors')
    na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b))
    return dict(l2_a=na,l2_b=nb,l2_difference=float(np.linalg.norm(a-b)),
                cosine=None if min(na,nb)==0 else float(np.clip(a@b/(na*nb),-1,1)),
                zero_vector_a=na==0,zero_vector_b=nb==0)


def checkpoint_delta(root,run_id):
    from .models import load_model,trainable_parameters,model_contract
    root=Path(root);config=json.loads((root/'runs'/run_id/'config.json').read_text(encoding='utf-8'))
    store=RunStore(root,run_id,config);state,commit=store.latest_checkpoint()
    if state is None:raise ValueError('No adapted checkpoint')
    model=load_model(root,config['model']);contract=model_contract(root,config['model'])
    if config['input_hashes'].get(contract['weight_path'])!=contract['weight_sha256']:raise ValueError('Parent lineage differs')
    names=[n for n,_ in trainable_parameters(model)];delta=weight_delta(model.state_dict(),state['model'],names)
    with store.lock():
        path=store.path/'analysis'/f"delta_step_{state['step']:08d}.npz"
        atomic_npz(path,delta=delta,names=np.asarray(names))
        record={'parent_sha256':contract['weight_sha256'],'checkpoint_sha256':commit['sha256'],
            'step':state['step'],'parameters':names,'l2':float(np.linalg.norm(delta)),
            'purpose':config['purpose'],'claim':'adaptation magnitude only; no structural decoding evidence'}
        atomic_json(path.with_suffix('.json'),record)
        store.commit_unit(f"delta-{state['step']}",[path,path.with_suffix('.json')],record)
    return record


def gradient_response(model,x,p_samples):
    from .models import trainable_parameters,p_loss
    selected=trainable_parameters(model);names=[n for n,_ in selected]
    old=[p.requires_grad for _,p in selected]
    try:
        for _,p in selected:p.requires_grad_(True)
        loss=p_loss(model,x,p_samples)
        grads=torch.autograd.grad(loss,[p for _,p in selected],allow_unused=False)
        vector=np.concatenate([g.detach().cpu().double().reshape(-1).numpy() for g in grads])
        if not np.isfinite(vector).all():raise ValueError('Nonfinite gradient response')
        return vector,names,float(loss.detach().cpu())
    finally:
        for (_,p),flag in zip(selected,old):p.requires_grad_(flag)


def common_probe(model,x):
    """Caller must pin one identical, target-independent probe bank for all models."""
    from .models import p_probability
    with torch.no_grad():return p_probability(model,x).detach().cpu().numpy()


def grouped_ridge(features,targets,groups,train_indices,test_indices,*,alpha=1.):
    """One row per independently trained layout; C/F mates share one group.

    Fixed alpha, no test-label tuning. This is a reader primitive, not a full
    inferential claim; use independent layout groups, predeclared features and
    nuisance-only/waveform baselines in the scientific-stage protocol.
    """
    x=np.asarray(features,dtype=np.float64);y=np.asarray(targets,dtype=np.float64)
    g=np.asarray(groups);tr=np.asarray(list(train_indices),dtype=int);te=np.asarray(list(test_indices),dtype=int)
    if x.ndim!=2 or y.ndim!=1 or len(x)!=len(y) or len(g)!=len(x):raise ValueError('Expected one vector/target/group per row')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(alpha) or alpha<=0:raise ValueError('Finite data and positive fixed ridge alpha required')
    if min(len(tr),len(te))<2 or any(np.any(i<0) or np.any(i>=len(x)) or len(i)!=len(set(i)) for i in (tr,te)):raise ValueError('Invalid/nonunique split indices')
    if set(g[tr]) & set(g[te]):raise ValueError('Independent-layout group leakage')
    mu=x[tr].mean(0);sigma=x[tr].std(0);sigma[sigma==0]=1.
    a=(x[tr]-mu)/sigma;b=(x[te]-mu)/sigma;ym=float(y[tr].mean());center=y[tr]-ym
    # Dual solve avoids allocating a huge square matrix for weight vectors.
    coef=a.T@np.linalg.solve(a@a.T+alpha*np.eye(len(tr)),center)
    predictions=b@coef+ym;baseline=np.full(len(te),ym)
    return dict(predictions=predictions,targets=y[te].copy(),baseline_predictions=baseline,
        rmse=float(np.sqrt(np.mean((predictions-y[te])**2))),
        baseline_rmse=float(np.sqrt(np.mean((baseline-y[te])**2))),
        feature_mean=mu,feature_scale=sigma,coef=coef,intercept=ym,alpha=float(alpha),
        n_train_groups=len(set(g[tr])),n_test_groups=len(set(g[te])))
