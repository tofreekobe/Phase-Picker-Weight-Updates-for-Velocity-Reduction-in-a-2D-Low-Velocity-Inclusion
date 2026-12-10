"""Secondary analysis. Keep the identity of all 48 waveforms instead of averaging.
Extract once with the full scientific environment; run readout with numpy only."""
from analysis import np,grid,write,here,read_features,kernel,pcs,op,MODELS,intervals,stats
import argparse
path=here/'record_features'
def normalize(w,t):
 w=w.reshape(-1,3,w.shape[-1]);j=t.ravel()[:,None,None]+np.arange(-200,601)
 x=np.take_along_axis(w,j,axis=-1).astype(float)
 x-=x.mean(2,keepdims=True);x/=np.sqrt((x*x).mean((1,2),keepdims=True));return x
def raw_gram(X,n):
 out=np.zeros((len(X),n))
 for start in range(0,X.shape[1],2048):
  out+=kernel(X[:,start:start+2048],np.arange(n))
 return out
def extract():
 from adapt import inputs,observations,transparent_waveform_features,aggregate_physical_features
 path.mkdir(exist_ok=True);ids=grid(True)[0];waves=[];feats=[];compressed=[]
 for i,mid in enumerate(ids):
  raw,shift,t,_,_=inputs(mid);d,a=observations(mid,raw,shift,t)
  sig=d['waves'][::2,:,:,:3001];p=d['picks'][::2]
  x=normalize(sig,p);f=transparent_waveform_features(sig,p)
  assert np.isfinite(f).all()
  np.testing.assert_allclose(np.r_[aggregate_physical_features(f),x.mean(0).ravel()],a['X_A'],atol=1.e-11)
  waves.append(x.ravel());feats.append(np.r_[f.ravel(),a['Tpick_A']]);compressed.append(a['X_A'])
  if i%24==23:print('extracted',i+1,flush=True)
 np.savez(path/'kernels.npz',record_K=raw_gram(np.array(waves),72),measures_K=raw_gram(np.array(feats),72),X=np.array(compressed),ids=ids)
def readout():
 ids,g,s,f,Y=grid(True);tr=np.arange(72);te=np.arange(72,144)
 d=np.load(path/'kernels.npz');assert list(d['ids'])==ids
 rows=[];detail=[]
 for arch in MODELS:
  feat=read_features(arch,ids);np.testing.assert_allclose(d['X'],feat['X_A'],atol=1.e-11)
  for key in ('record_K','measures_K'):
   k=d[key]
   def apply(z):return op(z,tr,te)@(Y[tr,0]-Y[tr,0].mean())+Y[tr,0].mean()
   base=apply(pcs(k,tr,8))
   for method in ('joint','branch'):
    new=[]
    for j in range(3):
     w=kernel(feat['P'][:,j],tr)
     z=pcs(k+w,tr,8) if method=='joint' else np.c_[pcs(k,tr,4),pcs(w,tr,4)]
     new.append(apply(z))
    delta=abs(base-Y[te,0])-np.mean(abs(np.array(new)-Y[te,0]),axis=0)
    avg,lo,hi=intervals(delta,g[te],s[te]);m,r=stats(Y[te,0],base)
    rows.append(dict(arch=arch,features=key,method=method,base_mae=m,candidate_mae=m-avg,delta=avg,lo=lo,hi=hi))
    for i,idx in enumerate(te):detail.append(dict(arch=arch,features=key,method=method,mid=ids[idx],y=Y[idx,0],base=base[i],p1=new[0][i],p2=new[1][i],p3=new[2][i]))
 write(path/'effects.csv',rows);write(path/'predictions.csv',detail)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--extract',action='store_true')
 if p.parse_args().extract:extract()
 else:readout()
