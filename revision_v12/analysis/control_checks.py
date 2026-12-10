"""Post hoc controls on corrected observations. A seeded original design is retained."""
import csv
from pathlib import Path
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from readouts import HERE, CAL, IDS, TR, TE, Y, axes, kernel, ridge, fit, paired, save


def run(arch):
    with np.load(CAL/'features.npz') as f:
        x=f['X_A_velocity_edges']
    with np.load(HERE/f'{arch}_velocity.npz') as f:
        weights, seeds=f['P'],f['seeds']
    wave=kernel(x)
    xb = axes(wave)
    base=ridge(xb)
    ys=Y[TR]
    rows=[]
    # A test order never contributes to the fitted standardization or axes.
    for source,s1 in enumerate(seeds):
        for test,s2 in enumerate(seeds):
            w=weights[:,source].copy()
            w[TE]=weights[TE,test]
            candidate=fit(wave+kernel(w))
            rows.append(dict(arch=arch,train_seed=s1,apply_seed=s2,**paired(base[None,TE],candidate[None,TE])))
    rng=np.random.default_rng(20261209)
    draws=[(rng.random((48,3)).argsort(axis=1)+np.arange(0,144,3)[:,None]).ravel() for _ in range(500)]
    norm_rng=np.random.default_rng(20261210)
    design=np.column_stack((np.ones(len(xb)),xb))
    base_resid=ys-base[TR]
    def residual_model(u):
        u=u-design@np.linalg.lstsq(design[TR],u[TR],rcond=None)[0]
        a=u[TR]
        v=np.linalg.solve(a.T@a+np.eye(4),a.T@base_resid)
        return (base+u@v)[TE]
    reduced=[axes(kernel(weights[:,s]),4) for s in range(3)]
    clean=np.stack([residual_model(u) for u in reduced])
    out=HERE/'results'
    control=[]
    for i,ind in enumerate(draws):
        perm=np.stack([residual_model(u[ind]) for u in reduced])
        noise=np.stack([residual_model(norm_rng.standard_normal(u.shape)*u[TR].std(axis=0)) for u in reduced])
        control.append(dict(arch=arch,draw=i+1,shuffle_delta=np.abs(base[TE]-Y[TE]).mean()-np.abs(perm-Y[TE]).mean(),gaussian_delta=np.abs(base[TE]-Y[TE]).mean()-np.abs(noise-Y[TE]).mean()))
    return rows,control,dict(arch=arch,**paired(base[None,TE],clean))


if __name__=='__main__':
    rows,nulls,truth=[],[],[]
    for arch in ('eqtransformer','phasenet'):
        r,n,t=run(arch)
        rows.extend(r)
        nulls.extend(n)
        truth.append(t)
    for name,data in [('cross_seed',rows),('mismatched',nulls),('residual_check',truth)]:
        save(name,data,HERE/'results')



