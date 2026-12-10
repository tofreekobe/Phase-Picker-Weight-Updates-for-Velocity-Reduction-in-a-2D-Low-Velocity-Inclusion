"""Read-only checks on paired observations and network-input displacements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import prepare
from paired_data import (adapt, ROOT, DATA, HERE, FORMS, AIDX, BIDX, raw_hybrid,np)
import torch

def main():
    model=adapt.load_model(ROOT,'eqtransformer','cpu')
    torch.set_num_threads(1)
    audit=[]
    largest=0.
    for file in sorted(DATA.glob('X*.npz')):
        g,r=file.stem.split('_')
        with np.load(file) as f:
            d=dict(f)
        chosen=d['chosen']
        for host in (0,1):
            h=d['raw'][host,AIDX]
            raw_s=raw_hybrid(d,host,'s')
            pure=raw_hybrid(d,host,'self')
            np.testing.assert_array_equal(h,pure)
            for i,c in zip(chosen,d['centers']):
                path=AIDX[i]
                sl=slice(c-15,c+16)
                # Identity at the flat top, up to one float32 rounding in x + (y − x).
                res=float(np.max(np.abs(raw_s[i,:,sl]-d['raw'][1-host,path,:,sl])))
                largest=max(largest,res)
            # Check actual preprocess for a distinct set of 8 paths and all 48 input shapes.
            prepared,rr=prepare(model,d,host)
            for form in FORMS:
                exact=adapt.preprocess(model,raw_hybrid(d,host,form))
                np.testing.assert_array_equal(exact.numpy(),prepared[form].numpy())
            audit+=rr
    s=[r for r in audit if r['arm']=='s' and r['space']=='raw']
    a=[r for r in audit if r['arm']=='adj' and r['space']=='raw']
    ratio=np.array([r['in_l2']/max(v['in_l2'],1e-30) for r,v in zip(s,a,strict=True)])
    assert all(r['out_l2']==r['seam_delta']==0 for r in audit if r['space']=='raw')
    assert all(np.isfinite([r['in_l2'],r['out_l2'],r['p_diff_rms']]).all() for r in audit)
    adapt.atomic_json(DATA/'preflight.json',dict(conditions=48*2,independent_checks=48*2*3,
        max_flat_top_float_error=largest,median_raw_S_to_adj_L2_ratio=float(np.median(ratio)),
        p10_p90_raw_S_to_adj_L2_ratio=np.quantile(ratio,[.1,.9]).tolist(),
        zero_doses={arm:int(sum(r['in_l2']==0 for r in audit if r['space']=='raw' and r['arm']==arm)) for arm in FORMS},
        selected_path_conditions=len(s)))
if __name__=='__main__':
    main()

