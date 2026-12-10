"""Independent NumPy-only re-fit of published intervention readouts; no GPU or project imports."""
from pathlib import Path
import os
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
import csv,json
import argparse
import numpy as np

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def solve(x,y):
    center=x.mean(0)
    std=x.std(0)
    sd=np.where(std>1e-13,std,1.)
    u,s,vt=np.linalg.svd((x-center)/sd,full_matrices=False)
    k=np.count_nonzero(s*s>max(1e-12,1e-12*s[0]**2))
    k=min(k,8)
    b=(vt[:k].T@((s[:k]/(s[:k]**2+1))*(u[:,:k].T@(y-y.mean()))))/sd
    return b,y.mean()-center@b

def verify(directory):
    rr=rows(directory/'readouts.csv')
    ee=rows(directory/'effects.csv')
    with np.load(directory/'compact_features.npz') as f:
        d=dict(f)
    assert len(d['train_ids'])==72 and len(rr)==768
    x,p,y=d['train_X'],d['train_W'],d['train_y']
    xx,pp=d['X'],d['W']
    mask=d['norm_indices']
    geom,rep,host,arm=(d[n] for n in ('geometry','repetition','host','arm'))
    lookup={(g,r,h,a):i for i,(g,r,h,a) in enumerate(zip(geom,rep,host,arm,strict=True))}
    nude=np.array([lookup[g,r,h,'host'] for g,r,h in zip(geom,rep,host,strict=True)])
    routes=dict(w_only=(p,pp),direction_only=(p[:,~mask],pp[:,~mask]),norm_only=(p[:,mask],pp[:,mask]),
       xa_only=(x,xx),joint_sync=(np.c_[x,p],np.c_[xx,pp]),joint_fixed_xa=(np.c_[x,p],np.c_[xx[nude],pp]))
    bb,_=solve(np.c_[x,p],y)
    xd=(xx-xx[nude])@bb[:x.shape[1]]
    wd=(pp-pp[nude])@bb[x.shape[1]:]
    values={'beta_x_delta':xd,'beta_w_delta':wd}
    for name,(a,q) in routes.items():
        b,i=solve(a,y)
        values[name]=q@b+i
    error={k:float(np.max(np.abs(v-np.array([float(r[k]) for r in rr])))) for k,v in values.items()}
    assert max(error.values())<1e-8
    couples=dict(S_minus_adj=('s','adj'),S_minus_wrong=('s','wrong'),S_minus_self=('s','self'),
        adj_minus_host=('adj','host'),wrong_minus_host=('wrong','host'),self_minus_host=('self','host'),
        natural_minus_host=('natural','host'),fixed_S_minus_fixed_adj=('fixed_s','fixed_adj'),S_minus_fixed_S=('s','fixed_s'))
    geometry=np.unique(geom)
    side=np.array([d['center_x_km'][np.flatnonzero(g==geom)[0]] for g in geometry])
    random=np.random.default_rng(20261209)
    sample=np.hstack([random.choice(np.flatnonzero(side==s),size=(4000,int(sum(side==s)))) for s in np.unique(side)])
    me=0.
    for row in ee:
        c=row['comparison'];name=row['readout'];a,b=couples[c]
        z=values[name]
        ds=[]
        for g in geometry:
            vec=[(1 if h==5 else -1)*(z[lookup[g,r,h,a]]-z[lookup[g,r,h,b]]) for r in (0,1) for h in (5,9)]
            ds.append(np.mean(vec))
        ds=np.array(ds)
        result=np.r_[ds.mean(),np.quantile(ds[sample].mean(1),[.025,.975])]
        ref=np.array([float(row[k]) for k in ('mean_pp','lo_pp','hi_pp')])
        me=max(me,float(np.abs(ref-result).max()))
        if c=='S_minus_adj' and name=='w_only':
            primary=result
    assert len(ee)==54 and me<1e-8
    return dict(n_test_conditions=len(rr),n_effects=len(ee),max_point_error_pp=error,max_interval_error_pp=me,
                primary=dict(mean_pp=primary[0],lo_pp=primary[1],hi_pp=primary[2]))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path(__file__).resolve().parent)
    result=verify(p.parse_args().dir)
    print(json.dumps(result,indent=2))

