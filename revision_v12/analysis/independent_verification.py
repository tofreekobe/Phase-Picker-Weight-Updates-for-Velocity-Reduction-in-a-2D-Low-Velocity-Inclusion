"""Independently reconstruct both readouts using direct SVD and augmented least squares."""
import csv, json, os
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
HERE=Path(__file__).resolve().parent


def direct(train,test,target):
    mu=train.mean(axis=0)
    sd=train.std(axis=0)
    sd[sd<=1e-13]=1
    a=(train-mu)/sd
    b=(test-mu)/sd
    _,s,v=np.linalg.svd(a,full_matrices=False)
    v=v[:min((s>s[0]*1e-6).sum(),8)]
    z=a@v.T
    design=np.r_[z,np.eye(len(v))]
    dy=np.r_[target-target.mean(),np.zeros(len(v))]
    coef=np.linalg.lstsq(design,dy,rcond=None)[0]
    return target.mean()+b@v.T@coef


def main():
    with (HERE/'results/predictions.csv').open(encoding='utf-8-sig') as f:
        predictions={(r['arch'],r['clock'],r['band'],r['route'],r['mid']):r for r in csv.DictReader(f)}
    with (HERE/'results/effects.csv').open(encoding='utf-8-sig') as f:
        effects={(r['arch'],r['clock'],r['band']):r for r in csv.DictReader(f) if r['route']=='XA+W' and r['baseline']=='XA'}
    y=np.tile([2.,5.,9.],24)
    summary=[]
    with np.load(HERE.parent/'calibration/features.npz') as f:
        d=dict(f)
    for arch in ['eqtransformer','phasenet']:
        for clock in ['array','velocity']:
            with np.load(HERE/f'{arch}_{clock}.npz') as f:
                w,s=f['P'],f['seeds']
            for band in ['grid','edges']:
                x=d[f'X_A_{clock}_{band}']
                byroute={}
                maxerr=0.
                for route in ['XA','XA+W']:
                    p=[]
                    for j,seed in enumerate(s):
                        a=x if route=='XA' else np.concatenate((x,w[:,j]),axis=1)
                        val=direct(a[:72],a[72:],y)
                        ref=[float(predictions[arch,clock,band,route,m][str(seed)]) for m in d['ids'][72:]]
                        maxerr=max(maxerr,float(np.max(np.abs(val-ref))))
                        p.append(val)
                    byroute[route]=np.mean(np.abs(np.array(p)-y),axis=0)
                delta=byroute['XA']-byroute['XA+W']
                geom=delta.reshape(6,4,3).mean(axis=-1).ravel()
                side=np.indices((6,4)).sum(axis=0).ravel()%2
                rand=np.random.default_rng(20261208)
                a=rand.choice(geom[side==0],(4000,12))
                b=rand.choice(geom[side==1],(4000,12))
                lo,hi=np.quantile(np.column_stack((a,b)).mean(axis=1),[.025,.975])
                comp=np.array([delta.mean(),lo,hi])
                expected=[float(effects[arch,clock,band][k]) for k in ('delta','lo','hi')]
                np.testing.assert_allclose(comp,expected,atol=1e-9,rtol=0)
                assert maxerr<1e-8
                summary.append(dict(arch=arch,clock=clock,band=band,prediction_max_absolute_error=maxerr,
                    delta_pp=comp[0],ci_low=lo,ci_high=hi))
    (HERE/'results/direct_svd_check.json').write_text(json.dumps(summary,indent=2),'utf-8')
    print(f'{len(summary)} comparisons verified; maximum difference {max(a["prediction_max_absolute_error"] for a in summary):.4g}')

if __name__=='__main__':
    main()

