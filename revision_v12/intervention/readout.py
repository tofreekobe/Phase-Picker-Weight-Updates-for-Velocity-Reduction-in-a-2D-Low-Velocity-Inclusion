"""Frozen C-only readouts and geometry-paired descriptive inference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_data import np,adapt,HERE,ROOT,FIT,DATA,AIDX,BIDX,write
import json,csv
from collections import defaultdict
import analysis

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

class Frozen:
    def __init__(self,x,y):
        self.mean=x.astype(float).mean(axis=0)
        sd=x.astype(float).std(axis=0)
        self.scale=np.where(sd>1e-13,sd,1.)
        z=(x-self.mean)/self.scale
        k=z@z.T
        val,v=np.linalg.eigh(k)
        valid=np.flatnonzero(val>max(1e-12,val[-1]*1e-12))[-8:]
        self.h0=float(y.mean())
        self.basis=z.T@(v[:,valid]/np.sqrt(val[valid]))
        t=z@self.basis
        self.gamma=np.linalg.solve(t.T@t+np.eye(len(valid)),t.T@(y-self.h0))
        self.beta=(self.basis@self.gamma)/self.scale
    def __call__(self,x):
        return float(((x-self.mean)/self.scale)@self.basis@self.gamma+self.h0)

def fit_readers():
    cf=HERE.parent/'calibration'/'features.npz'
    ids=[f'C{i}{j}{k}' for i,j,k in np.ndindex(6,4,3)]
    with np.load(cf) as z:
        assert z['ids'][:72].tolist()==ids
        x=z['X_A_velocity_edges'][:72]
    p=[]; dig=[]
    for m in ids:
        v=HERE.parent/'training'/'eqtransformer'/(m+'.npz')
        rec=json.loads(v.with_suffix('.json').read_text(encoding='utf-8'))
        assert rec['features_sha256']==adapt.sha256_file(v)
        with np.load(v) as z:
            assert z['seeds'][0]==20261115
            p.append(z['P'][0])
        dig.append(rec['features_sha256'])
    with np.load(ROOT/'revision_20261208/adapt/eqtransformer/deltas/C000_20261115.npz') as z:
        n=np.array([z[f'delta_{i:02d}'].size for i in range(len(z['parameter_names']))])
    norm=np.cumsum(1+np.minimum(4,n))-1
    mask=np.zeros(len(p[0]),bool)
    mask[norm]=True
    tr=np.arange(72)
    ids_all,_,_,_,y=analysis.grid(False)
    assert ids_all==ids
    y=y[:,0]
    p=np.stack(p)
    blocks={'w':[p],'norm':[p[:,mask]],'dir':[p[:,~mask]],'x':[x],'joint':[x,p]}
    fits={}
    for name,b in blocks.items():
        v=np.column_stack(b)
        f=Frozen(v,y)
        generic=analysis.fit(b,tr,tr,y)
        np.testing.assert_allclose([f(q) for q in v],generic,atol=1e-8,rtol=0.)
        fits[name]=f
    adapt.atomic_json(HERE/'readout_training.json',dict(ids=ids,seed=20261115,
        features_sha256=adapt.sha256_file(cf),weight_result_sha256=dig,pc=8,alpha=1))
    payload={'norm_mask':mask}
    for name,f in fits.items():
        for field in ('mean','scale','basis','gamma','beta','h0'):
            payload[f'{name}_{field}']=np.asarray(getattr(f,field))
    frozen=HERE/'frozen_readers.npz'
    if frozen.exists():
        with np.load(frozen) as z:
            assert set(z.files)==set(payload)
            for k,v in payload.items():np.testing.assert_array_equal(z[k],v)
    else:
        np.savez_compressed(frozen,**payload)
    return fits,mask

def eval_read(f,m,x,w,x0,w0):
    j=f['joint']
    dx=float(j.beta[:len(x)]@(x-x0))
    dw=float(j.beta[len(x):]@(w-w0))
    y0=j(np.r_[x0,w0])
    yf=j(np.r_[x0,w])
    ys=j(np.r_[x,w])
    ef=yf-y0-dw
    es=ys-y0-dw-dx
    if max(abs(ef),abs(es))>1e-8:
        raise ArithmeticError('Linear contribution identity failed')
    return dict(w_only=f['w'](w),norm_only=f['norm'](w[m]),direction_only=f['dir'](w[~m]),
        xa_only=f['x'](x),joint_fixed_xa=yf,joint_sync=ys,beta_x_delta=dx,beta_w_delta=dw,
        identity_fixed_error=ef,identity_sync_error=es)

def lookup(folder,host,arm):
    f=folder/f'{host}_{arm}.npz'
    if arm=='self' and not f.is_file():
        f=folder/f'{host}_host.npz'
    if arm=='natural':
        f=folder/f'{14-host}_host.npz'
    return f

def bmetrics(prob,base,t):
    n=len(t)
    ii=np.arange(n)
    near=t[:,None]+np.arange(-10,11)
    peak=prob.argmax(1)
    baseline=base.argmax(1)
    ma=np.abs(prob.astype(float)-base)
    return dict(curve_mean_abs=ma.mean(1),curve_max_abs=ma.max(1),peak_sample=peak,
        base_peak_sample=baseline,peak_shift_s=(peak-baseline)/100.,peak_error_s=np.abs(peak-t)/100.,
        abs_peak_error_change_s=(np.abs(peak-t)-np.abs(baseline-t))/100.,
        near_p=prob[ii[:,None],near].max(1),base_near_p=base[ii[:,None],near].max(1),
        near_p_delta=prob[ii[:,None],near].max(1)-base[ii[:,None],near].max(1))

def calc():
    manifest=json.loads((ROOT/'revision_20261208/new_media/manifest.json').read_text(encoding='utf-8-sig'))
    meta={r['medium_id'][:3]:r for r in manifest['media']}
    f,m=fit_readers()
    out=[];b=[];qc=[]
    arms=['host','s','adj','wrong','self','natural','fixed_s','fixed_adj']
    for folder in sorted(p for p in FIT.iterdir() if p.is_dir()):
        g,r=folder.name.split('_')
        med=meta[g]
        q=rows(folder/'qc.csv')
        qc.extend(q)
        for h in (5,9):
            with np.load(lookup(folder,h,'host')) as z:
                x0=z['xa'];w0=z['P'];base=z['prob'];ts=z['pick_B']
            for arm in arms:
                file=lookup(folder,h,arm)
                with np.load(file) as z:
                    x=z['xa'];w=z['P']
                    prob=z['other_B_prob'] if arm=='natural' else z['prob']
                    if arm!='natural':
                        np.testing.assert_array_equal(z['pick_B'],ts)
                    v=eval_read(f,m,x,w,x0,w0)
                info=dict(geometry=g,repetition=int(r),radius_km=med['radius_km'],depth_km=med['depth_km'],
                    center_x_km=med['center_x_km'],host=h,donor=14-h,arm=arm,direction_sign=1 if h==5 else -1,
                    result_file=str(file.relative_to(HERE)).replace('\\','/'))
                out.append(dict(**info,**v))
                mm=bmetrics(prob,base,ts)
                for i in range(len(ts)):
                    b.append(dict(**info,source=2*(i//12)+2,receiver=i%12+1,p_reference=int(ts[i]),
                        **{k:float(a[i]) for k,a in mm.items()}))
    assert len(qc)==24*2*2*8*(3*2+2) and len(out)==96*len(arms) and len(b)==48*len(out)
    write(HERE/'wave_audit.csv',qc)
    write(HERE/'readouts.csv',out)
    write(HERE/'b_paths.csv',b)
    rid= ('w_only','norm_only','direction_only','xa_only','joint_fixed_xa','joint_sync')
    k2row={(v['geometry'],v['repetition'],v['host'],v['arm']):v for v in out}
    effects=[]; bygeom=[]; cases=[]
    for name,left,right in [('S_minus_adj','s','adj'),('S_minus_wrong','s','wrong'),('S_minus_self','s','self'),
                    ('adj_minus_host','adj','host'),('wrong_minus_host','wrong','host'),('self_minus_host','self','host'),
                    ('natural_minus_host','natural','host'),('fixed_S_minus_fixed_adj','fixed_s','fixed_adj'),
                    ('S_minus_fixed_S','s','fixed_s')]:
        for col in rid:
            geo=defaultdict(list)
            for v in out:
                if v['arm']!=left:continue
                ov=k2row[(v['geometry'],v['repetition'],v['host'],right)]
                e=v['direction_sign']*(v[col]-ov[col])
                geo[v['geometry']].append(e)
                cases.append(dict(comparison=name,readout=col,geometry=v['geometry'],repetition=v['repetition'],host=v['host'],delta_pp=e))
            gs=sorted(geo)
            a=np.array([np.mean(geo[k]) for k in gs])
            for k,v in zip(gs,a,strict=True):
                bygeom.append(dict(comparison=name,readout=col,geometry=k,radius_km=meta[k]['radius_km'],
                    depth_km=meta[k]['depth_km'],center_x_km=meta[k]['center_x_km'],delta_pp=v))
            rng=np.random.default_rng(20261209)
            sides=np.array([meta[k]['center_x_km'] for k in gs])
            ix=np.column_stack([rng.choice(np.flatnonzero(sides==s),size=(4000,int(np.sum(sides==s)))) for s in sorted(set(sides))])
            ci=np.quantile(a[ix].mean(1),[.025,.975])
            effects.append(dict(comparison=name,readout=col,n_geometry=len(gs),mean_pp=a.mean(),lo_pp=ci[0],hi_pp=ci[1],positive_geometry=int((a>0).sum())))
    write(HERE/'effects.csv',effects);write(HERE/'geometry_effects.csv',bygeom);write(HERE/'case_effects.csv',cases)
    bsum=[]
    for arm in arms:
        vs=[v for v in b if v['arm']==arm]
        bsum.append(dict(arm=arm,n_paths=len(vs),**{k:np.mean([r[k] for r in vs]) for k in
            ('curve_mean_abs','curve_max_abs','peak_shift_s','abs_peak_error_change_s','near_p_delta')},
            peak_changed_fraction=np.mean([v['peak_shift_s']!=0 for v in vs])))
    write(HERE/'b_summary.csv',bsum)
    from summary_b import summarize as describe_b
    describe_b(b,HERE,write)
    qsum=[]
    for arm in ('s','adj','wrong'):
        for space in ('raw','model','fixed_host_norm'):
            v=[r for r in qc if r['arm']==arm and r['space']==space]
            if not v:continue
            row=dict(arm=arm,space=space,n=len(v))
            for key in ('in_l2','out_l2_fraction','p_diff_rms','seam_delta','band_1_3','band_3_8','band_8_15'):
                a=np.array([float(r[key]) for r in v]);row[key+'_median']=np.median(a);row[key+'_max']=a.max()
            qsum.append(row)
    write(HERE/'wave_summary.csv',qsum)
    print(effects[0],flush=True)
if __name__=='__main__':
    if '--freeze-c' in sys.argv:
        fit_readers()
    else:
        calc()



