"""Supplementary, untrained architecture control, fixed fit as for the main outcome."""
from analysis import *
def run():
 ids,g,s,f,y=grid(True);tr=np.arange(72);te=tr+72;rows=[];pred=[]
 for arch in MODELS:
  A=read_features(arch,ids)
  d=np.load(here/'random_network'/(arch+'.npz'));assert list(d['ids'])==ids
  for i,seed in enumerate(d['seeds']):
   R=d['F'][:,i];assert R.shape==A['F_A'].shape and R[:72].std(0).min()>1.e-13
   for lab,arr in [('untrained',[R]),('XA+untrained',[A['X_A'],R]),('FA',[A['F_A']]),('XA',[A['X_A']]),('XA+FA',[A['X_A'],A['F_A']])]:
    v=fit(arr,tr,te,y[:,0]);m,r=stats(y[te,0],v)
    rows.append(dict(arch=arch,route=lab,seed=seed,mae=m,r2=r))
    for ix,q in zip(te,v):pred.append(dict(arch=arch,route=lab,seed=seed,mid=ids[ix],target=y[ix,0],estimate=q))
 write(here/'random_network'/'results.csv',rows);write(here/'random_network'/'predictions.csv',pred)
if __name__=='__main__':run()
