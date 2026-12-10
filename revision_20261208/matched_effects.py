"""Additional paired remeasurement: only the original C arm is used to fit the mapping."""
from analysis import *
def run(arch):
 ids,g,s,_,y=grid(True);ct=ids[:72];xx=ids[72:];tr=np.arange(72);te=tr+72
 assert np.array_equal(y[te,:3],y[tr,:3]) and np.array_equal(g[te],g[tr])
 d=read_features(arch,ids);mk=here/'adapt/matched'/arch
 names=['XA','XA+P','FA','FA+P','UA','UA+P','P','W','XB','XB+P','XB+XA','XA+P.sep']
 keys=set(k for name in names for k in routes[name]);obs={k:[] for k in keys}
 for a,b in zip(ct,xx):
  with np.load(mk/(a+'.npz')) as z,np.load(here/'adapt'/arch/(b+'.npz')) as z1,np.load(here/'adapt'/arch/(a+'.npz')) as z0:
   for k in ['offsets','noise_scale','seeds']:np.testing.assert_array_equal(z[k],z1[k])
   for k in ['T_A','Tpick_A','T_B']:np.testing.assert_array_equal(z[k],z0[k])
   for k in keys:obs[k].append(z[k])
 pred={};rows=[];detail=[]
 with (here/'results/locked'/arch/'predictions.csv').open(encoding='utf-8-sig') as f:
  locked={(r['medium'],int(r['seed']),r['route']):float(r['pred_contrast_pp']) for r in csv.DictReader(f)}
 for name in names:
  pred[name]=[]
  for i,seed in enumerate(d['seeds'][0]):
   arrays=[]
   for k in routes[name]:
    a=np.concatenate([d[k],np.array(obs[k])])
    arrays.append(a[:,i] if k in ['P','W'] else a)
   yy=fit(arrays,tr,np.r_[te,te+72],y[:,0],separate=name.endswith('.sep')).reshape(2,-1)
   np.testing.assert_allclose(yy[0],[locked[mid,int(seed),name] for mid in xx],atol=1.e-8)
   pred[name].append(yy)
   for j in tr:detail.append(dict(arch=arch,route=name,seed=seed,c=ct[j],x=xx[j],truth=y[j,0],shift=yy[0,j],repeat=yy[1,j]))
 err={name:np.abs(np.stack(v)-y[tr,0]).mean(0) for name,v in pred.items()}
 def delta(name,x):
  v,lo,hi=intervals(x,g[te],s[te]);return {name:v,name+'_low':lo,name+'_high':hi}
 for a,b in [('XA','XA+P'),('FA','FA+P'),('UA','UA+P'),('XB','XB+P'),('XB+XA','XB+P'),('XA','XA+P.sep'),('P','W')]:
  shift,repeat=err[a]-err[b]
  rows.append(dict(arch=arch,base=a,joint=b,C_repeat_base=err[a][1].mean(),C_repeat_joint=err[b][1].mean(),X_base=err[a][0].mean(),X_joint=err[b][0].mean(),
  **delta('repeat',repeat),**delta('shift',shift),**delta('shift_minus_repeat',shift-repeat),**delta('extra_error_base',err[a][0]-err[a][1]),**delta('extra_error_joint',err[b][0]-err[b][1])))
 return rows,detail
if __name__=='__main__':
 a,b=zip(*(run(arch) for arch in MODELS))
 for name,r in [('effects',a),('predictions',b)]:write(here/'results/matched'/(name+'.csv'),sum(r,[]))
