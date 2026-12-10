"""Paired training runner; use --check-cpu before a GPU handoff."""
import argparse
from pathlib import Path
import json
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_data import (adapt, np, DATA, FIT, HERE, ROOT, AIDX, BIDX, ARM,
                         audit, raw_hybrid, write)
import torch

def filtered(model,raw):
    assert model.filter_args==('bandpass',) or list(model.filter_args)==['bandpass']
    raw=adapt.bandpass(raw,df=100.,**model.filter_kwargs)
    a=np.ascontiguousarray(raw[:,['ENZ'.index(c) for c in model.component_order]],dtype='f4')
    return torch.as_tensor(a,device=next(model.parameters()).device)

def frozen(x,ref,model):
    assert not model.norm_amp_per_comp and not model.norm_detrend and model.norm=='std'
    mu=ref.mean(-1,keepdims=True)
    sd=(ref-mu).std((-1,-2),keepdims=True)
    y=(x-mu)/(sd+1e-10)
    tap=.5*(1+torch.cos(torch.linspace(np.pi,2*np.pi,6,device=x.device)))
    y[:,:,:6]*=tap
    y[:,:,-6:]*=tap.flip((0,))
    return y

def stored(path,arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,**arrays)
    path.with_suffix('.tmp').replace(path)

def projected(params,vec,sz):
    desc=[]
    for i,n in enumerate(params):
        v=vec[sz[i]:sz[i+1]]
        norm=float(np.linalg.norm(v))
        u=v/norm if norm>1e-30 else np.zeros_like(v)
        desc.extend(adapt.projection('eqtransformer',str(n),len(v),None).T@u)
        desc.append(np.log1p(norm))
    return np.array(desc)

def vector(state):
    names=state['parameter_names']
    v=[state[f'delta_{i:02d}'].ravel() for i in range(len(names))]
    sz=np.r_[0,np.cumsum([len(a) for a in v])]
    flat=np.concatenate(v)
    return dict(names=names,sz=sz,weight_delta=flat,P=projected(names,flat,sz))

def retrieve(d,host):
    return d['raw'][host,AIDX],d['raw'][host,BIDX],d['picks'][host,AIDX],d['picks'][host,BIDX]

def prepare(model,d,host):
    x,_,p,_=retrieve(d,host)
    ref=filtered(model,x)
    h=model.annotate_batch_pre(ref,model.default_args)
    c=d['chosen']
    assert torch.equal(h,frozen(ref,ref,model))
    out={'host':h,'self':h}
    qc=[]
    for form in ('s','adj','wrong'):
        y=raw_hybrid(d,host,form)
        ff=filtered(model,y[c])
        q=h.clone()
        q[c]=model.annotate_batch_pre(ff,model.default_args)
        out[form]=q
        ctr=d['centers']-(60 if form=='adj' else 0)
        def get_qc(pre,a,b):
            return audit(dict(host=(5,9)[host],arm=form,space=pre),a,b,ctr,p,c)
        qc+=get_qc('raw',x,y)
        pref=h.detach().cpu().numpy()
        qc+=get_qc('model',pref,q.detach().cpu().numpy())
        if form!='wrong':
            q=h.clone()
            q[c]=frozen(ff,ref[c],model)
            out['fixed_'+form]=q
            qc+=get_qc('fixed_host_norm',pref,q.detach().cpu().numpy())
    np.testing.assert_array_equal(x,raw_hybrid(d,host,'self'))
    return out,qc

def check_cpu():
    m=adapt.load_model(ROOT,'eqtransformer','cpu')
    with np.load(DATA/'X00_0.npz') as z:
        d=dict(z)
    v,qc=prepare(m,d,0)
    for f in ('host','s','adj','wrong'):
        a=adapt.preprocess(m,raw_hybrid(d,0,f))
        np.testing.assert_array_equal(a.numpy(),v[f].numpy())
    for row in qc:
        if row['space']=='raw':
            assert row['out_l2']==row['seam_delta']==0.
    print('CPU preprocessing, raw locality, self equality and all-path validation passed.',flush=True)
    old=ROOT/'revision_20261208/adapt/eqtransformer/deltas/C000_20261115.npz'
    with np.load(old) as z:
        q=vector(z)
    with np.load(ROOT/'revision_20261208/adapt/eqtransformer/C000.npz') as z:
        np.testing.assert_array_equal(z['P'][0],q['P'])
    print('Pinned checkpoint projection is bit-identical to archived descriptor.',flush=True)

def run(engine,file):
    g,rs=file.stem.split('_')
    r=int(rs)
    with np.load(file) as z:
        d=dict(z)
    out=FIT/file.stem
    out.mkdir(parents=True,exist_ok=True)
    spec={'data_sha256':adapt.sha256_file(file),'runner_sha256':adapt.sha256_file(__file__),
          'prepared_source_sha256':adapt.sha256_file(HERE/'paired_data.py'),
          'protocols':[adapt.sha256_file(HERE/x) for x in ('protocol.md','protocol_addendum.md')],
          'steps':60,'seed':20261115,'model_sha256':engine.model._seisstruct_contract['weight_sha256'],
          'adam_lr':adapt.LEARNING_RATE,'batch_size':adapt.BATCH_SIZE,'torch':str(torch.__version__),
          'numpy':np.__version__,'architecture':engine.arch,'trained_with_graph':engine.use_graph}
    nativeB=[adapt.preprocess(engine.model,retrieve(d,host)[1]) for host in range(2)]
    audits=[]
    for host in range(2):
        _,_,pa,pb=retrieve(d,host)
        val=nativeB[host]
        t=torch.as_tensor(pa,device=engine.device,dtype=torch.long)
        x,qc=prepare(engine.model,d,host)
        audits.extend(dict(geometry=g,repetition=r,**row) for row in qc)
        for arm in ARM:
            if arm=='self' and (r!=0 or host!=0):
                continue
            file=out/f'{(5,9)[host]}_{arm}.npz'
            rec=file.with_suffix('.json')
            if file.is_file() and rec.is_file():
                j=json.loads(rec.read_text(encoding='utf8'))
                assert j['spec']==spec and adapt.sha256_file(file)==j['result_sha256']
                continue
            tic=time.perf_counter()
            hist=engine.fit(x[arm],t,20261115,60)
            state=vector(engine.export())
            prob=engine.infer(val)[0]
            expectedF=('host','s','adj','wrong').index(arm.removeprefix('fixed_')) if arm!='self' else 0
            a=dict(**state,history=hist,prob=prob,pick_B=pb,pick_A=pa,xa=d['xa'][host,expectedF])
            if arm=='host':
                a['other_B_prob']=engine.infer(nativeB[1-host])[0]
            if arm=='self':
                with np.load(out/f'{(5,9)[host]}_host.npz') as ref:
                    for key in ('P','history','prob','weight_delta'):
                        np.testing.assert_array_equal(a[key],ref[key])
            assert np.isfinite(prob).all() and np.isfinite(a['P']).all()
            stored(file,a)
            adapt.atomic_json(rec,dict(spec=spec,result_sha256=adapt.sha256_file(file),
                elapsed_s=round(time.perf_counter()-tic,3)))
        print(g,r,(5,9)[host],flush=True)
    write(out/'qc.csv',audits)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-cpu',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.check_cpu:
        check_cpu()
    else:
        assert json.loads((DATA/'complete.json').read_text())['count']==48
        eng=adapt.Engine('eqtransformer','cuda',graph=True)
        for file in sorted(DATA.glob('X*.npz')):
            run(eng,file)
        assert len(list(FIT.glob('*/*.npz')))==600


