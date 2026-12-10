"""POST HOC compression diagnostic. No changes to locked training or readouts.

Run python compression.py. Needs only precomputed X/Gram matrices, projections
and C/X manifests. Results in compression/. Replicate axis is the training
order, not additional geology. No model selection based on these scores.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import json
from pathlib import Path
import hashlib
from analysis import np,here,MODELS,kernel,pcs,op,write,intervals

DEST=here/'compression'
DRAWS=500
SEED=2026120817
TR=np.arange(72)
TE=TR+72
NAMES=('X','record_K','measures_K')
METHODS=('base8','base4','real4plus4','shuffle4plus4','gaussian4plus4')


def read_input():
    items=[]
    for path in [here.parent/'assets/synthetic/cloud_continuous/manifest.json',here/'new_media/manifest.json']:
        doc=json.loads(path.read_text(encoding='utf-8-sig'))
        items.extend(sorted((i for i in doc['media'] if i['target_anomaly']),key=lambda a:a['medium_id']))
    ids=[a['medium_id'] for a in items]
    assert ids==[f'{t}{r}{d}{k}' for t in 'CX' for r in range(6) for d in range(4) for k in range(3)]
    y=np.array([m['vp_contrast_percent'] for m in items],float)
    side=np.array([m['center_x_km'] for m in items])
    group=np.arange(144)%72//3
    for start in (0,72):
        for j in range(start,start+72,3):
            assert len({(m['radius_km'],m['depth_km'],m['center_x_km']) for m in items[j:j+3]})==1
            assert list(y[j:j+3])==[2.,5.,9.]
    assert list(np.unique(side[TE],return_counts=True)[1])==[36,36]
    with np.load(here/'record_features/kernels.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==ids
        x=f['X']
        kernels=[kernel(x,TR),f['record_K'],f['measures_K']]
    assert all(k.shape==(144,72) and np.isfinite(k).all() for k in kernels)
    z8=[pcs(k,TR,8) for k in kernels]
    z4=[k[:,-4:] for k in z8]  # analysis.pcs returns increasing eigenvalues
    for k,a in zip(kernels,z4):
        np.testing.assert_allclose(a,pcs(k,TR,4),rtol=0,atol=1.e-10)
    return ids,x,y,side,group,z8,z4


def project(v):
    a=pcs(kernel(v,TR),TR,4)
    assert a.shape==(144,4)
    return a


def weights(arch,ids,x):
    p=[]
    for j,i in enumerate(ids):
        with np.load(here/'adapt'/arch/(i+'.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(z['X_A'],x[j],atol=1.e-11,rtol=0)
            np.testing.assert_array_equal(z['seeds'],[20261115,20261116,20261117])
            p.append(z['P'])
    p=np.array(p,dtype=float).transpose(1,0,2)
    assert p.shape==(3,144,295 if arch=='eqtransformer' else 95) and np.isfinite(p).all()
    return p


def schedules():
    # Jointly move all three optimizer-order replicates of the same medium.
    # Every training and test triple is shuffled independently. Fixed points
    # are intentionally permitted under the complete within-group null.
    train,test=np.random.SeedSequence(SEED).spawn(2)
    chunks=[]
    for offset,ss in [(0,train),(72,test)]:
        rng=np.random.default_rng(ss)
        perm=np.argsort(rng.random((DRAWS,24,3)),axis=2)
        chunks.append((perm+np.arange(24)[None,:,None]*3+offset).reshape(DRAWS,72))
    p=np.hstack(chunks)
    np.testing.assert_array_equal(np.sort(p,axis=1),np.tile(np.arange(144),(DRAWS,1)))
    assert np.all(p//3==np.arange(144)//3)
    return p


def fit(z,y):
    return y[TR].mean()+op(z,TR,TE,1.)@(y[TR]-y[TR].mean())


def branch(base,other,y):
    return np.array([fit(np.column_stack((x,w)),y) for x in base for w in other]).reshape(3,3,72)


def main():
    DEST.mkdir(exist_ok=True)
    ids,x,y,side,group,z8,z4=read_input()
    perms=schedules()
    truth=y[TE]
    a,b=[np.stack([fit(z,y) for z in zs]) for zs in (z8,z4)]
    ae8,ae4=[abs(v-truth) for v in (a,b)]
    summary=[];draws=[];details=[]
    for ai,arch in enumerate(MODELS):
        p=weights(arch,ids,x)
        w=np.stack([project(v) for v in p])
        real=branch(z4,w,y)
        # Training permutations leave fitted column moments and PCA subspace
        # invariant. Validate the shortcut by recomputing all steps from raw P.
        perm0=perms[0]
        first=branch(z4,[project(v[perm0]) for v in p],y)
        np.testing.assert_allclose(first,branch(z4,w[:,perm0,:],y),rtol=0,atol=1.e-8)
        rng=np.random.default_rng([SEED,91,ai])
        shuffle=np.empty((DRAWS,3,3,72));gaussian=np.empty_like(shuffle)
        for t,order in enumerate(perms):
            shuffle[t]=branch(z4,w[:,order,:],y)
            # Match original projection width before training-only scaling/PCA.
            random_p=rng.standard_normal(p.shape)
            gaussian[t]=branch(z4,[project(v) for v in random_p],y)
        preds=[np.repeat(v[None,:,None,:],3,axis=2) for v in (a,b)]+[real[None],shuffle,gaussian]
        assert all(np.isfinite(v).all() for v in preds)
        np.savez_compressed(DEST/(arch+'.npz'),ids=ids,test_ids=ids[72:],truth=truth,
            features=NAMES,seeds=[20261115,20261116,20261117],permutations=perms,
            **dict(zip(METHODS,preds)))
        for j,name in enumerate(NAMES):
            actual=abs(real[j]-truth).mean(axis=0)
            for method,v in zip(METHODS,preds):
                loss=np.mean(abs(v[:,j]-truth),axis=1)
                mean_loss=loss.mean(axis=0)
                mae=loss.mean(axis=1)
                delta8,lo,hi=intervals(ae8[j]-mean_loss,group[TE],side[TE])
                delta4,lo4,hi4=intervals(ae4[j]-mean_loss,group[TE],side[TE])
                ends=np.quantile(mae,[.025,.5,.975])
                better=int((mae<=actual.mean()).sum()) if len(mae)>1 else ''
                summary.append(dict(arch=arch,features=name,method=method,n_draws=len(loss),
                    mae=float(mae.mean()),delta_vs_8pc=delta8,delta_vs_4pc=delta4,
                    paired_geom_q025=lo,paired_geom_q975=hi,vs4_geom_q025=lo4,vs4_geom_q975=hi4,
                    draw_mae_q025=ends[0],
                    draw_mae_median=ends[1],draw_mae_q975=ends[2],
                    n_draws_mae_le_real=better,mean_mae_minus_real=mae.mean()-actual.mean()))
                for i,d in enumerate(mae):
                    draws.append(dict(arch=arch,features=name,method=method,draw=i,
                        mae=d,delta_vs_8pc=ae8[j].mean()-d,delta_vs_4pc=ae4[j].mean()-d,
                        mae_minus_real=d-actual.mean()))
                for i,mid in enumerate(ids[72:]):
                    details.append(dict(arch=arch,features=name,method=method,mid=mid,
                        truth=truth[i],mean_absolute_error=mean_loss[i],
                        delta_vs_8pc=ae8[j,i]-mean_loss[i],delta_vs_4pc=ae4[j,i]-mean_loss[i]))
            print(arch,name,'8PC/4PC/real/shuffle/gaussian',
                  [round(v['mae'],6) for v in summary[-5:]],
                  'nulls <= real',[v['n_draws_mae_le_real'] for v in summary[-2:]],flush=True)
    write(DEST/'summary.csv',summary)
    write(DEST/'draws.csv',draws)
    write(DEST/'per_medium.csv',details)
    spec=dict(stage='POST HOC, after seeing the locked C to X results. Descriptive only.',
        seed=SEED,draws=DRAWS,architectures=MODELS,features=NAMES,methods=METHODS,
        npz_prediction_axes=['draw','features','training_order','test_medium'],
        permutation='Zero-based source row selected for each destination, across ids. Independent per cohort and geometry; same maps across repeats, families and input sets.',
        gaussian='Independent standard normals in original projection shape (3,144,295 or 95), standardize and fit 4 PCs using C, reuse across feature sets.',
        units='percentage points of velocity reduction',numpy=np.__version__,
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__),here/'analysis.py',here/'record_features/kernels.npz']})
    (DEST/'design.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

