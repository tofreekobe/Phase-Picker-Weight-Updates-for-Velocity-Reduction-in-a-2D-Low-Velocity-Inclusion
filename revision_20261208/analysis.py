"""Paired readouts. All hyperparameters are specified in protocol.json.
NumPy only. Use --mode dev for original 72, --mode locked for final transfer.
No pooling of errors across independent fits as if they were new Earth models."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json,csv,sys,hashlib,argparse
import numpy as np
from functools import lru_cache
here=Path(__file__).resolve().parent;root=here.parent
MODELS=['eqtransformer','phasenet']; targets=['contrast_pp','radius_km','depth_km','vp_kms']
routes={'XA':('X_A',),'XA+P':('X_A','P'),'P':('P',),'W':('W',),'XA+W':('X_A','W'),'FA':('F_A',),'FA+P':('F_A','P'),'FA+W':('F_A','W'),
 'XB':('X_B',),'XB+P':('X_B','P'),'XB+XA':('X_B','X_A'),'XB+W':('X_B','W'),'FB':('F_B',),'FB+P':('F_B','P'),'FB+FA':('F_B','F_A'),
 'TA':('T_A',),'TAq':('Tpick_A',),'UA':('U_A',),'UA+P':('U_A','P'),'XA+T':('X_A','Tpick_A'),'XA+T+P':('X_A','Tpick_A','P'),
 'XA+R':('X_A','rand'),'XA+shuffle':('X_A','shuffle'),'XA+FA':('X_A','F_A'),'XA+FA+P':('X_A','F_A','P'),'XA+P.sep':('X_A','P'),'XA+P.tuned':('X_A','P'),'XA.tuned':('X_A',)}
pairs=[('XA','XA+P'),('XA','XA+W'),('FA','FA+P'),('FA','FA+W'),('P','FA+P'),('P','XA+P'),('XB','XB+P'),('XB','XB+XA'),('XB+XA','XB+P'),('XB','XB+W'),('FB','FB+P'),('FB+FA','FB+P'),('UA','UA+P'),('XA+T','XA+T+P'),('XA','XA+R'),('XA','XA+shuffle'),('XA+FA','XA+FA+P'),('XA','XA+P.sep'),('XA.tuned','XA+P.tuned')]
def write(p,rows):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def standard(X,tr):
 X=np.asarray(X,float);sd=X[tr].std(0);return (X-X[tr].mean(0))/np.where(sd>1.e-13,sd,1.)
def kernel(X,tr):
 Z=standard(X,tr);return Z@Z[tr].T
def pcs(K,tr,d):
 w,V=np.linalg.eigh(K[tr]);valid=np.flatnonzero(w>max(1e-12,w[-1]*1e-12))[-d:]
 return K@(V[:,valid]/np.sqrt(w[valid]))
def design(arrays,tr,d=8,separate=False):
 blocks=[kernel(a,tr) for a in arrays]
 if separate:return np.hstack([pcs(k,tr,d//len(arrays)) for k in blocks])
 return pcs(sum(blocks),tr,d)
def op(Z,tr,te,alpha=1.):
 a=Z[tr];return Z[te]@np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]),a.T)
def fit(arrays,tr,te,Y,d=8,separate=False,alpha=1.):
 z=design(arrays,tr,d,separate); y=Y[tr];return op(z,tr,te,alpha)@(y-y.mean(0))+y.mean(0)
def permutation(keys,n,seed):
 rng=np.random.default_rng(seed);p=np.empty((n,len(keys)),int)
 for k in np.unique(keys):
  idx=np.flatnonzero(keys==k);p[:,idx]=idx[rng.random((n,len(idx))).argsort(1)]
 return p
def intervals(delta,keys,side):
 u=np.unique(keys);agg=np.array([np.mean(delta[keys==k]) for k in u])
 sides=np.array([side[keys==k][0] for k in u])
 rng=np.random.default_rng(20261208); ix=[]
 for s in np.unique(sides):
  j=np.flatnonzero(sides==s); ix.append(rng.choice(j,(4000,len(j))))
 boot=agg[np.concatenate(ix,1)].mean(1)
 return np.r_[np.mean(delta),np.quantile(boot,[.025,.975])]
def assignments(name,fold,groups):
 train=np.arange(72)
 if name=='shift':return [(train,np.arange(72,144))]
 f=fold[:72] if name=='oof' else ((groups[:72]//4+2*(groups[:72]%4))%6)
 return [(train[f!=i],train[f==i]) for i in range(6)]
def binary(Z,tr,te,y):
 x=np.c_[Z,np.ones(len(Z))];A=x[tr];t=y[tr];weights=len(t)/(2*np.bincount(t)[t]);R=np.eye(x.shape[1]);R[-1,-1]=0
 b=np.zeros(x.shape[1]);sig=lambda z:1/(1+np.exp(-np.clip(z,-500,500)))
 fun=lambda h:weights@np.logaddexp(0,(1-2*t)*(A@h))+.5*h@R@h
 for step in range(90):
  p=sig(A@b);g=A.T@(weights*(p-t))+R@b
  if abs(g).max()<1.e-7:break
  diff=np.linalg.solve(A.T@((weights*p*(1-p))[:,None]*A)+R,g)
  scale=1.
  while fun(b-scale*diff)>fun(b)+1e-12 and scale>1e-10:scale*=.5
  b-=scale*diff
 assert abs(g).max()<1e-5
 return sig(x[te]@b)
def grid(locked):
 items=[]
 for folder in [root/'assets/synthetic/cloud_continuous']+([here/'new_media'] if locked else []):
  items+=sorted([r for r in json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))['media'] if r['target_anomaly']],key=lambda x:x['medium_id'])
 ids=[r['medium_id'] for r in items]
 groups=np.array([int(i[1])*4+int(i[2]) for i in ids])
 side=np.array([r['center_x_km'] for r in items])
 f=np.array([r['group_fold'] for r in items])
 from labels import D
 def path(i):
  with np.load(here/'labels'/(i+'.npz')) as z:return D[2].sum()/z['travel_time_s'][2].sum()
 Y=np.array([[r['vp_contrast_percent'],r['radius_km'],r['depth_km'],path(i)] for i,r in zip(ids,items)])
 assert len(ids)==(144 if locked else 72) and np.all(Y[:,3]>=6*(1-Y[:,0]/100)-1.e-12)
 return ids,groups,side,f,Y
def read_features(arch,ids):
 data=[]
 for i in ids:
  with np.load(here/'adapt'/arch/(i+'.npz')) as z:
   z={k:z[k] for k in ['X_A','X_B','F_A','F_B','T_A','T_B','Tpick_A','U_A','U_B','W','P','P_alt','seeds']}
   data.append(z)
 arrays={k:np.stack([r[k] for r in data]) for k in data[0]}
 assert all(np.isfinite(a).all() for a in arrays.values()) and np.all(arrays['seeds']==arrays['seeds'][0])
 assert arrays['W'].shape==(len(ids),3,12) and arrays['X_A'].shape==(len(ids),2417)
 return arrays
def tune(arr,tr,te,Y,group):
 # Fixed grid, geometry-grouped inner validation. Select by mean absolute contrast error.
 inner=(group//4+group%4)%3
 errs={a:[] for a in (.1,1.,10.,100.)}
 for k in range(3):
  it=tr[inner[tr]!=k];iv=tr[inner[tr]==k]
  z=design(arr,it); yy=Y[it,0]
  for a in errs:errs[a].extend(abs(op(z,it,iv,a)@(yy-yy.mean())+yy.mean()-Y[iv,0]))
 best=min(errs,key=lambda a:np.mean(errs[a]))
 return fit(arr,tr,te,Y,alpha=best),best
def stats(y,p):
 return np.mean(abs(p-y)),1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)

def evaluate(arch,locked):
 ids,G,S,F,Y=grid(locked)
 data=read_features(arch,ids)
 if arch==MODELS[1] and (here/'adapt'/MODELS[0]/(ids[-1]+'.npz')).exists():
  for j,i in enumerate(ids):
   with np.load(here/'adapt'/MODELS[0]/(i+'.npz')) as ref:
    for k in ['X_A','X_B','T_A','T_B','U_A','U_B','Tpick_A']:np.testing.assert_array_equal(data[k][j],ref[k])
 summary=[];perseed=[];effects=[];predictions=[];classification=[];clpred=[];tuning=[];perms=[];pvals=[];sensitive=[];conditions=[]
 for regime in (['shift'] if locked else ['oof','geometry']):
  splits=assignments(regime,F,G);ev=np.unique(np.concatenate([te for tr,te in splits]));e=ev
  # Identical group-wise permutations across representations, training seeds & arms.
  perm=permutation(G[:72],500,20261209)
  ys=Y[perm,0].T
  Y1=np.c_[Y[:72],ys]
  res={}; prand={}
  for si,seed in enumerate(data['seeds'][0]):
   rng=np.random.default_rng(40400+si)
   col=dict(data);col['P']=data['P'][:,si];col['W']=data['W'][:,si]
   col['rand']=rng.standard_normal(col['P'].shape)
   # Shuffle within geometries, separately in each arm; never pair test weights with development records.
   col['shuffle']=np.vstack([col['P'][offset+permutation(G[offset:offset+72],1,7140+si+offset)[0]] for offset in range(0,len(G),72)])
   for name,feat in routes.items():
    xx=[col[k] for k in feat];pred=np.full_like(Y,np.nan);randmat=np.zeros((len(Y),500)) if name in ('P','W','XA','XA+P') else None
    for fi,(tr,te) in enumerate(splits):
     if name.endswith('.tuned'):
      pred[te],alpha=tune(xx,tr,te,Y,G);tuning.append(dict(regime=regime,seed=seed,route=name,fold=fi,alpha=alpha))
     else:
      Z=design(xx,tr,8,name.endswith('.sep')); H=op(Z,tr,te)
      yc=Y1[tr] if randmat is not None else Y[tr]
      est=H@(yc-yc.mean(0))+yc.mean(0)
      pred[te]=est[:,:4]
      if randmat is not None:randmat[te]=est[:,4:]
    if randmat is not None:prand.setdefault(name,[]).append(np.mean(abs(randmat[e]-(Y[e,0,None] if locked else ys[e])),axis=0))
    assert np.isfinite(pred[e]).all()
    res.setdefault(name,[]).append(pred[e])
    for j,tg in enumerate(targets):
     mae,r2=stats(Y[e,j],pred[e,j]);perseed.append(dict(regime=regime,seed=seed,route=name,target=tg,mae=mae,r2=r2))
    for idx in e:
     predictions.append(dict(regime=regime,route=name,seed=seed,medium=ids[idx],geometry=G[idx],x_km=S[idx],old_fold=F[idx],
     **{('true_'+t):Y[idx,j] for j,t in enumerate(targets)},**{('pred_'+t):pred[idx,j] for j,t in enumerate(targets)}))
   # Three fixed readout dimensions, projection profiles; no selection based on results.
   for name in ['XA','FA','P','XA+P','FA+P','XA+W','W']:
    for profile in ([-1,0,1,2,3,4] if 'P' in name else [-1]):
     xx=[data['P_alt'][:,si,profile] if k=='P' and profile>=0 else col[k] for k in routes[name]]
     result={d:np.zeros(len(Y)) for d in (4,8,16)}
     for tr,te in splits:
      Z=design(xx,tr,16)
      for d in result:
       y=Y[tr,0];result[d][te]=op(Z[:,-d:],tr,te)@(y-y.mean())+y.mean()
     for d,yh in result.items():
      mae,r2=stats(Y[e,0],yh[e]);sensitive.append(dict(regime=regime,route=name,seed=seed,profile=profile,k=d,mae=mae,r2=r2))
      if d==8 and profile==-1:np.testing.assert_allclose(yh[e],res[name][-1][:,0],atol=1e-7)
   for tj,(task,j,lo,hi) in enumerate([('contrast',0,2,9),('radius',1,.9,1.8),('depth',2,5,7)]):
    valid=(Y[:,j]<=lo)|(Y[:,j]>=hi);y=(Y[:,j]>=hi).astype(int);v=ev[valid[ev]]
    for name in ['XA','XA+P','P','W','XA+W','FA','FA+P','XB','XB+P','XB+XA','XB+W']:
     xx=[col[k] for k in routes[name]];prob=np.full(len(Y),np.nan)
     for tr,te in splits:
      tr=tr[valid[tr]];te=te[valid[te]]
      if len(te):prob[te]=binary(design(xx,tr),tr,te,y)
     assert np.isfinite(prob[v]).all()
     correct=((prob[v]>=.5)==y[v])
     ba=.5*sum(correct[y[v]==k].mean() for k in (0,1));brier=np.mean((prob[v]-y[v])**2)
     d=prob[v][y[v]==1][:,None]-prob[v][y[v]==0][None,:]
     classification.append(dict(regime=regime,task=task,route=name,seed=seed,n=len(v),ba=ba,brier=brier,auc=(d>0).mean()+.5*(d==0).mean()))
     clpred.extend(dict(regime=regime,task=task,route=name,seed=seed,medium=ids[i],y=y[i],p=prob[i]) for i in v)
  err={}
  for name,p in res.items():
   p=np.stack(p); y=Y[e]
   err[name]=np.abs(p-y[None]).mean(0)
   for j,tg in enumerate(targets):
    scores=np.array([stats(y[:,j],pk[:,j]) for pk in p])
    summary.append(dict(regime=regime,route=name,target=tg,n=len(y),mae=scores[:,0].mean(),mae_sd=scores[:,0].std(ddof=1),r2=scores[:,1].mean(),r2_sd=scores[:,1].std(ddof=1)))
   if name in prand:
    null=np.mean(prand[name],0);real=err[name][:,0].mean()
    # In development score on the same permuted labels, in transfer keep test fixed.
    # Report descriptive tail frequencies, not simultaneous confirmatory p-values.
    perms.extend(dict(regime=regime,route=name,k=k,mae=z) for k,z in enumerate(null))
    pvals.append(dict(regime=regime,route=name,mae=real,null05=np.quantile(null,.05),null50=np.median(null),null95=np.quantile(null,.95),frac_as_good=(1+sum(null<=real))/501))
  for base,joint in pairs:
   for j,tg in enumerate(targets):
    delta=err[base][:,j]-err[joint][:,j]
    mean,low,high=intervals(delta,G[e],S[e])
    effects.append(dict(regime=regime,target=tg,base=base,candidate=joint,delta=mean,lo=low,hi=high,wins=int((delta>0).sum()),n=len(e)))
    if j==0:
     for key,values in [('side',S[e]),('depth',Y[e,2]),('radius',Y[e,1]),('contrast',Y[e,0]),('geometry',G[e])]:
      for v in np.unique(values):
       m=values==v
       conditions.append(dict(regime=regime,base=base,candidate=joint,variable=key,level=v,n=int(m.sum()),mae0=err[base][m,0].mean(),mae1=err[joint][m,0].mean(),delta=delta[m].mean()))
  print(arch,regime,len(predictions),flush=True)
 path=here/'results'/('locked' if locked else 'dev')/arch
 for k,rows in [('summary',summary),('per_seed',perseed),('effects',effects),('predictions',predictions),('classification',classification),('classification_predictions',clpred),('ridge_grid',tuning),('controls',perms),('control_summary',pvals),('sensitivity',sensitive),('strata',conditions)]:write(path/(k+'.csv'),rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['dev','locked'],required=True);p.add_argument('--arch',choices=MODELS,nargs='+',default=MODELS);a=p.parse_args()
 for arch in a.arch:evaluate(arch,a.mode=='locked')
if __name__=='__main__':main()
