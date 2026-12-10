"""Readouts for the finite 72+72 design. Runs on archived arrays with NumPy only."""
from pathlib import Path
import argparse
import csv
import json
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / 'calibration'
IDS = [f'{area}{i}{j}{k}' for area in 'CX' for i in range(6) for j in range(4) for k in range(3)]
Y = np.tile([2., 5., 9.], 48)
R = [0.4,0.6,0.9,1.2,1.8,2.6]
Z = [3,5,7,9]
TR = np.arange(72)
TE = np.arange(72,144)
G = np.arange(24).repeat(3)
SIDE = np.array([(i+j)%2 for i in range(6) for j in range(4)])
RNG = np.random.default_rng(20261208)
DRAW = np.concatenate([RNG.choice(np.flatnonzero(SIDE == s), (4000,12)) for s in (0,1)], axis=1)


def save(name, rows, out):
    if not rows:
        return
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as target:
        writer = csv.DictWriter(target,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def kernel(data, tr=TR):
    x = np.asarray(data,dtype=float)
    sd = x[tr].std(0)
    x = (x - x[tr].mean(0)) / np.where(sd > 1e-13,sd,1.)
    return x @ x[tr].T


def axes(k, n=8, tr=TR):
    values,vectors = np.linalg.eigh(k[tr])
    idx = np.flatnonzero(values > max(1e-12, values[-1]*1e-12))[-n:]
    return k @ (vectors[:,idx]/np.sqrt(values[idx]))


def ridge(x, tr=TR):
    y = Y[tr]
    a = x[tr]
    return y.mean() + x @ np.linalg.solve(a.T@a + np.eye(a.shape[1]), a.T@(y-y.mean()))


def fit(k,n=8,tr=TR):
    return ridge(axes(k,n,tr),tr)


def fixed_correction(kx, kw):
    x, w = axes(kx), axes(kw,4)
    base = ridge(x)
    design = np.column_stack((np.ones(len(x)),x))
    residual_w = w - design @ np.linalg.lstsq(design[TR],w[TR],rcond=None)[0]
    train = residual_w[TR]
    coef = np.linalg.solve(train.T@train+np.eye(4), train.T@(Y[TR]-base[TR]))
    return base + residual_w@coef


def paired(base,candidate):
    before = np.abs(base - Y[TE]).mean(axis=0)
    after = np.abs(candidate - Y[TE]).mean(axis=0)
    d = before - after
    grouped = d.reshape(24,3).mean(axis=1)
    lo,hi = np.quantile(grouped[DRAW].mean(axis=1),[.025,.975])
    mean_pred = np.asarray(candidate).mean(axis=0).reshape(24,3)
    return dict(base_mae=before.mean(),mae=after.mean(),delta=d.mean(),lo=lo,hi=hi,
        positive_geometry=int((grouped>0).sum()), ascending=int((np.diff(mean_pred,axis=1)>0).all(axis=1).sum()),
        span_9_5=(mean_pred[:,2]-mean_pred[:,1]).mean())


def concat_record(kx, kw, mode):
    if mode == 'split4+4':
        return ridge(np.column_stack((axes(kx,4),axes(kw,4))))
    if mode == 'balanced':
        x = kx / np.linalg.eigvalsh(kx[TR])[-1]
        w = kw / np.linalg.eigvalsh(kw[TR])[-1]
        scale = np.trace(kx[TR]+kw[TR]) / np.trace(x[TR]+w[TR])
        return fit((x+w)*scale)
    return fit(kx+kw)


def evaluate(arch, clock, band, d, features, trace, reference, out):
    tag = dict(arch=arch,clock=clock,band=band)
    full = d['P']
    xa, xb = (features['X_'+s] for s in 'AB')
    kx,kb,kf,kt,ku = [kernel(a) for a in (xa,xb,d['F_A'],features['Tpick_A'],features['U_A'])]
    field = {'XA':kx,'XB':kb,'FA':kf,'TAq':kt,'TA':kernel(features['T_A']),'UA':ku,'XA+T':kx+kt,'XB+XA':kb+kx}
    routes = {name:[fit(k)[TE]]*3 for name,k in field.items()}
    for key,c in [('constant5',5.),('constant_mean',Y[TR].mean())]:
        routes[key]=[np.full(72,c)]*3
    for source in ('record','measures'):
        routes[source+'8']=[fit(trace[source])[TE]]*3
        routes[source+'4']=[fit(trace[source],4)[TE]]*3
    def add(key,pred):
        routes.setdefault(key,[]).append(pred[TE])
    for i in range(3):
        kw = kernel(full[:,i,:])
        kn = kernel(full[:,i,4::5])
        kd = kernel(full[:,i,np.arange(full.shape[-1])%5!=4])
        add('W',fit(kw))
        for name in ('XA','XB','XA+T','FA','UA'):
            add(name+'+W',fit(field[name]+kw))
        add('XA+norm',fit(kx+kn))
        add('XA+dir',fit(kx+kd))
        add('fixed8+4',fixed_correction(kx,kw))
        for source in ('record','measures'):
            for mode in ('joint','split4+4','balanced'):
                add(source+'+'+mode,concat_record(trace[source],kw,mode))
    routes={k:np.array(v) for k,v in routes.items()}
    assert all(a.shape==(3,72) and np.isfinite(a).all() for a in routes.values())
    if (clock,band)==('array','grid'):
        for key,old_key in [('W','P'),('XA+W','XA+P'),('XA','XA')]:
            check = [[reference[arch,mid,int(seed),old_key] for mid in IDS[72:]] for seed in d['seeds']]
            np.testing.assert_allclose(routes[key],check,rtol=0,atol=2e-8)
    pairs = [('XA','XA+W'),('constant5','W'),('constant5','XA'),('constant5','FA'),('FA','FA+W'),
        ('XA+T','XA+T+W'),('XB','XB+W'),('XB+XA','XB+W'),('UA','UA+W'),('XA','fixed8+4'),
        ('XA','XA+norm'),('XA+norm','XA+W'),('XA','XA+dir')]
    pairs += [(source+'8',source+'+'+method) for source in ('record','measures') for method in ('joint','split4+4','balanced')]
    for base,key in pairs:
        out['effects'].append(dict(**tag,baseline=base,route=key,**paired(routes[base],routes[key])))
    for key,a in routes.items():
        e = np.abs(a-Y[TE])
        out['routes'].append(dict(**tag,route=key,mae=e.mean(),r2=1-((a-Y[TE])**2).mean()/Y[TE].var()))
        for mid,truth,vals in zip(IDS[72:],Y[TE],a.T):
            out['predictions'].append(dict(**tag,route=key,mid=mid,truth=truth,**{str(seed):p for seed,p in zip(d['seeds'],vals)}))
    base,cand = (np.abs(routes[key]-Y[TE]).mean(axis=0).reshape(6,4,3) for key in ('XA','XA+W'))
    preds = routes['XA+W'].mean(axis=0).reshape(6,4,3)
    for i,radius in enumerate(R):
        for j,depth in enumerate(Z):
            out['geometries'].append(dict(**tag,radius=radius,depth=depth,side=10+4*((i+j)%2),
                base=base[i,j].mean(),joint=cand[i,j].mean(),delta=(base[i,j]-cand[i,j]).mean(),
                pred2=preds[i,j,0],pred5=preds[i,j,1],pred9=preds[i,j,2]))
    if (clock,band)==('velocity','edges'):
        for i in range(6):
            fold=(npcodes()[:,0]+2*npcodes()[:,1])%6
            tr=TR[fold[TR]!=i]
            test=TR[fold[TR]==i]
            k = kernel(xa,tr)
            solo = fit(k,tr=tr)[test]
            both=np.stack([fit(k+kernel(full[:,s,:],tr),tr=tr)[test] for s in range(3)])
            for j,idx in enumerate(test):
                out['centered_oof'].append(dict(arch=arch,mid=IDS[idx],fold=i,truth=Y[idx],solo=solo[j],
                    **{str(seed):v for seed,v in zip(d['seeds'],both[:,j])}))


def npcodes():
    return np.array([[int(mid[1]),int(mid[2])] for mid in IDS])


def main(legacy_only,archs):
    out=HERE/('legacy_check' if legacy_only else 'results')
    out.mkdir(exist_ok=True)
    results={k:[] for k in ['effects','routes','predictions','geometries','centered_oof']}
    with (HERE/'v11_reference.csv').open(encoding='utf-8-sig') as f:
        reference={(r['arch'],r['medium'],int(r['seed']),r['route']):float(r['prediction']) for r in csv.DictReader(f)}
    for arch in archs:
        for clock in (('array',) if legacy_only else ('array','velocity')):
            with np.load(HERE/f'{arch}_{clock}.npz') as f:
                d=dict(f)
            np.testing.assert_array_equal(d['ids'],IDS)
            for band in (('grid',) if legacy_only else ('grid','edges')):
                if legacy_only:
                    features=d
                    with np.load(HERE/'old_trace_kernels.npz') as f:
                        trace=dict(f)
                else:
                    with np.load(CAL/'features.npz') as f:
                        np.testing.assert_array_equal(f['ids'],IDS)
                        features={k:f[k+'_'+clock+'_'+band] for k in ('X_A','X_B')}
                        features.update(Tpick_A=f['Tpick_A_'+clock],U_A=f['U_A'],T_A=f['T_A'])
                    with np.load(CAL/'kernels.npz') as f:
                        trace={'record':f['record_K_'+clock],'measures':f['measures_K_'+clock+'_'+band]}
                evaluate(arch,clock,band,d,features,trace,reference,results)
    for key,rows in results.items():
        save(key,rows,out)
    print(json.dumps([r for r in results['effects'] if r['baseline']=='XA' and r['route']=='XA+W'],indent=1))

if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--legacy-only',action='store_true')
    cli.add_argument('--arch',choices=['phasenet','eqtransformer'],nargs='+',default=['eqtransformer','phasenet'])
    opts=cli.parse_args()
    main(opts.legacy_only,opts.arch)

