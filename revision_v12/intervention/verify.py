"""Independent checks on archived per-condition inputs, model deltas, and readouts."""
from pathlib import Path
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import sys,csv,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_data import HERE,ROOT,DATA,FIT,adapt,np,AIDX
import analysis

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def reader(x,y,q):
    mu=x.mean(0)
    std=x.std(0)
    std[std<=1e-13]=1
    z=(x-mu)/std
    u,s,vt=np.linalg.svd(z,full_matrices=False)
    k=8
    beta=vt[:k].T@((s[:k]/(s[:k]**2+1))*(u[:,:k].T@(y-y.mean())))
    return y.mean()+((q-mu)/std)@beta

def check():
    data=rows(HERE/'readouts.csv');b=rows(HERE/'b_paths.csv');effects=rows(HERE/'effects.csv')
    assert len(data)==768 and len(b)==36864
    # Reconstruct every representation from archived unprojected, fitted parameter changes.
    verify_p=0.
    self_retrains=0
    for file in sorted(FIT.glob('*/*.npz')):
        receipt=json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
        assert adapt.sha256_file(file)==receipt['result_sha256']
        with np.load(file) as z:
            names=z['names']
            chunks=np.split(z['weight_delta'],z['sz'][1:-1])
            v=[]
            for n,chunk in zip(names,chunks,strict=True):
                length=float(np.linalg.norm(chunk))
                q=chunk/length if length>1e-30 else np.zeros_like(chunk)
                v.extend(adapt.projection('eqtransformer',str(n),len(q),None).T@q)
                v.append(np.log1p(length))
            verify_p=max(verify_p,float(np.max(np.abs(z['P']-v))))
            if file.stem.endswith('self'):
                with np.load(file.with_name('5_host.npz')) as ref:
                    for k in ('weight_delta','P','history','prob','xa','pick_A','pick_B'):
                        np.testing.assert_array_equal(z[k],ref[k])
                self_retrains+=1
    assert verify_p<1e-12 and self_retrains==24
    ids,_,_,_,Y=analysis.grid(False)
    with np.load(HERE.parent/'calibration/features.npz') as z:
        x=z['X_A_velocity_edges'][:72]
    tr=[]
    for mid in ids:
        with np.load(HERE.parent/'training/eqtransformer'/(mid+'.npz')) as z:
            tr.append(z['P'][0])
    xw=np.array(tr)
    out_x=[];out_w=[];host_x={}
    for r in data:
        with np.load(HERE/r['result_file']) as z:
            out_x.append(z['xa'])
            out_w.append(z['P'])
        if r['arm']=='host':
            host_x[(r['geometry'],r['repetition'],r['host'])]=out_x[-1]
    xx=np.array(out_x)
    xx0=np.array([host_x[(r['geometry'],r['repetition'],r['host'])] for r in data])
    ww=np.array(out_w)
    with np.load(HERE/data[0]['result_file']) as z:
        mask=np.zeros(xw.shape[1],bool)
        mask[np.cumsum(1+np.minimum(4,np.diff(z['sz'])))-1]=True
    arms=dict(xa_only=(x,xx),norm_only=(xw[:,mask],ww[:,mask]),direction_only=(xw[:,~mask],ww[:,~mask]),
        w_only=(xw,ww),joint_sync=(np.c_[x,xw],np.c_[xx,ww]),joint_fixed_xa=(np.c_[x,xw],np.c_[xx0,ww]))
    eps={}
    for arm,(a,q) in arms.items():
        pred=reader(a,Y[:,0],q)
        eps[arm]=float(np.max(np.abs(pred-np.array([float(r[arm]) for r in data]))))
    assert max(eps.values()) < 1e-8
    within={}
    for r in data:
        key=(r['geometry'],r['repetition'],r['host'])
        arm=r['arm']
        if arm in ('s','adj'):
            within.setdefault(key,{})[arm]=float(r['w_only'])
    grp={}
    for (g,_,h),v in within.items():
        grp.setdefault(g,[]).append((1 if h=='5' else -1)*(v['s']-v['adj']))
    group=np.array([np.mean(v) for _,v in sorted(grp.items())])
    effect_ref=float(group.mean())
    expected=next(r for r in effects if r['comparison']=='S_minus_adj' and r['readout']=='w_only')
    np.testing.assert_allclose(effect_ref,float(expected['mean_pp']),rtol=0.,atol=1e-12)
    # Reconstruct all B path metrics from full float32 time-score arrays, evaluated on same input.
    max_b=0.
    all_b={}
    for r in b:
        all_b.setdefault((r['geometry'],r['repetition'],r['host'],r['arm']),[]).append(r)
    for (g,rep,h,arm),rr in all_b.items():
        with np.load(FIT/f'{g}_{rep}'/f'{h}_host.npz') as f:
            b0=f['prob'];p=f['pick_B']
        with np.load(HERE/rr[0]['result_file']) as f:
            b1=f['other_B_prob'] if arm=='natural' else f['prob']
        av=(np.abs(b1.astype(float)-b0)).mean(-1)
        peak=b1.argmax(1)
        near=np.array([s[j-10:j+11].max() for s,j in zip(b1,p)])
        max_b=max(max_b,float(np.max(np.abs(av-[float(r['curve_mean_abs']) for r in rr]))),
                float(np.max(np.abs(near-[float(r['near_p']) for r in rr]))))
        np.testing.assert_array_equal(peak,np.array([float(r['peak_sample']) for r in rr]))
    assert max_b<1e-12
    files=['protocol.md','protocol_addendum.md','selection.csv','wave_audit.csv','wave_summary.csv','case_effects.csv',
           'geometry_effects.csv','b_paths.csv','b_summary.csv','readouts.csv','effects.csv','readout_training.json',
           'paired_data.py','train.py','readout.py','verify.py']
    rec=dict(fitted_conditions=len(list(FIT.glob('*/*.npz'))),paired_observations=len(list(DATA.glob('X*.npz'))),
         independent_self_retrains=self_retrains,n_readouts=len(data),n_B_paths=len(b),max_project_error=verify_p,
         max_independent_SVD_readout_error=eps,max_reconstructed_b_curve_metric_error=max_b,
         primary_S_minus_adj_pp=effect_ref,primary_lo_pp=float(expected['lo_pp']),primary_hi_pp=float(expected['hi_pp']),
         hashes={n:adapt.sha256_file(HERE/n) for n in files})
    adapt.atomic_json(HERE/'verification.json',rec)
    print(json.dumps(rec,indent=2),flush=True)
if __name__=='__main__':
    check()


