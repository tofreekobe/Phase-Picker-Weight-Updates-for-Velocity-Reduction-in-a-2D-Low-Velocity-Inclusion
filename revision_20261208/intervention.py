"""Auxiliary re-analysis of archived paired PhaseNet checkpoints. No test-selection use.
Target reference and activation donor use different training seeds, identical inputs.
Original paired-library diagnostic P results are not physical onset ground truth."""
from pathlib import Path
import os,sys,csv,json,copy
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'code/src'))
os.environ.setdefault('SEISBENCH_CACHE_ROOT',str(root/'.cache/seisbench'))
source=root/'runs/necessity_20261108_v2_f3e598b66b/units'
store=root/'runs/sparc_extension_20261109_e1_90ec6e7bc8/units'
out=here/'intervention'
def write(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(rows):
 result=[];pairs=sorted({r['pair'] for r in rows})
 resample=np.random.default_rng(20261208).integers(0,len(pairs),(4000,len(pairs)))
 for site in sorted({r['site'] for r in rows}):
  s=[r for r in rows if r['site']==site]
  row={'site':site,'n':len(pairs)}
  for metric in ('restore','mae_ms','error_gain_ms','prob_gap'):
   vals={k:np.array([np.mean([r[metric] for r in s if r['condition']==k and r['pair']==i]) for i in pairs]) for k in ['same','other','shift','noise']}
   for k,v in vals.items():row[metric+'_'+k]=v.mean()
   for k in ['other','shift','noise']:
    val=vals['same']-vals[k];key=('adv_' if metric=='restore' else metric+'_difference_')+k
    row[key]=val.mean();row[key+'_low'],row[key+'_high']=np.quantile(val[resample].mean(1),[.05,.95])
  result.append(row)
 return result
def main():
 import torch
 from seisstruct.models import load_model,prepare_input
 from seisstruct.sparc import phase_probability_with_sites as forward
 out.mkdir(exist_ok=True)
 seeds=[20261108,20261110,20261111];pairs=[f'P{i:03d}' for i in range(7,13)]
 sites=['encoder.1','encoder.3','encoder.4','skip.1','skip.2','decoder.1','decoder.3']
 torch.set_num_threads(3);torch.manual_seed(20261208);torch.backends.cudnn.benchmark=False
 device='cuda' if torch.cuda.is_available() else 'cpu'
 parent=load_model(root,'phasenet','cpu')
 def load(seed,mid):
  path=source if seed==seeds[0] else store/f'seed_{seed}'
  m=copy.deepcopy(parent);sd=m.state_dict()
  with np.load(path/f'adapt_{mid}'/'adaptation.npz') as z:
   for i,n in enumerate(z['parameter_names']):sd[str(n)]=torch.as_tensor(z[f'adapted_{i:02d}'])
  m.load_state_dict(sd);return m.eval().to(device)
 models={(s,p+'_'+a):load(s,p+'_'+a) for s in seeds for p in pairs for a in 'CF'}
 rows=[]
 with torch.inference_mode():
  for p in pairs:
   for a,b in [('C','F'),('F','C')]:
    mid=p+'_'+a;target=p+'_'+b
    with np.load(source/('noise_'+mid)/'noisy_waveforms.npz') as z: w=z['noisy_waveforms_enz_m_s'][1::2].reshape(-1,3,3001)
    with np.load(source/('simulate_'+mid)/'waveforms.npz') as z: lab=torch.tensor(z['p_samples'][1::2].reshape(-1),device=device)
    X=prepare_input(parent,torch.tensor(w,dtype=torch.float32)).to(device)
    for si,s in enumerate(seeds):
     donor=seeds[(si+1)%3]
     base=models[s,mid];y,base_h=forward(base,X,capture=True);ref,_=forward(models[s,target],X)
     assert torch.allclose(y,base(X)[:,1],atol=1.e-6)
     err=lambda pred:float((pred.argmax(1)-lab).abs().float().mean()*10)
     orig=err(y);gap=float((y-ref).abs().mean());assert gap>1e-12
     H={q:forward(models[donor,q+'_'+b],X,capture=True)[1] for q in pairs}
     for site in sites:
      v=H[p][site]; v0=base_h[site];diff=v-v0
      noise=torch.randn_like(v);noise*=torch.linalg.vector_norm(diff,dim=(1,2),keepdim=True)/torch.linalg.vector_norm(noise,dim=(1,2),keepdim=True).clamp_min(1e-20)
      cand=[('same',p,v)]+[('other',q,H[q][site]) for q in pairs if q!=p]+[('shift',str(t),torch.roll(v,t,dims=-1)) for t in [7,19,37,73]]+[('noise','random',v0+noise)]
      for kind,q,h in cand:
       actual,_=forward(base,X,{site:h});delta=float((ref-actual).abs().mean());e=err(actual)
       rows.append(dict(pair=p,seed=s,donor_seed=donor,site=site,direction=a+'->'+b,condition=kind,donor=q,baseline_gap=gap,prob_gap=delta,restore=1-delta/gap,base_mae_ms=orig,mae_ms=e,error_gain_ms=orig-e))
   print(p,len(rows),flush=True)
 assert len(rows)==6*2*3*7*11
 write(out/'all_donors.csv',rows);write(out/'summary.csv',summarize(rows))
 write(out/'per_seed.csv',[dict(seed=s,**r) for s in seeds for r in summarize([v for v in rows if v['seed']==s])])
 write(out/'per_pair.csv',[dict(pair=p,**r) for p in pairs for r in summarize([v for v in rows if v['pair']==p])])
if __name__=='__main__':main()
