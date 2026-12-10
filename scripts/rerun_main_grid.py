"""Refit the primary 144-media experiment from regenerated waveforms."""
import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'revision_20261208'), str(ROOT / 'revision_v12/calibration'),
                 str(ROOT / 'reproduction')]
import numpy as np
import adapt
from calibrated_wave_features import reference_samples, summarize, VELOCITY_OFFSET_S
from reproduce import kernel, readout, compare
import torch

IDS = [f'{p}{i}{j}{k}' for p in 'CX' for i in range(6) for j in range(4) for k in range(3)]
ARCHS = ['phasenet','eqtransformer']

def fit(args):
    adapt.HERE = args.wave_root.resolve() / 'revision_20261208'
    adapt.OLD = args.wave_root.resolve() / 'runs/cloud_continuous_data_20261115/waveforms'
    torch.set_num_threads(args.threads)
    scale, noise_w, noise_l = adapt.reference()
    destination = args.out.resolve() / args.arch
    destination.mkdir(parents=True, exist_ok=True)
    engine = adapt.Engine(args.arch, args.device, graph=(args.device == 'cuda'))
    for medium in args.ids or IDS:
        raw, shift, times, wave_hash, label_hash = adapt.inputs(medium)
        parameters = dict(medium=medium, arch=args.arch, device=args.device, torch=torch.__version__,
                          parents=engine.model._seisstruct_contract['weight_sha256'],
                          wave=wave_hash, labels=label_hash, noise_wave=noise_w, noise_labels=noise_l,
                          seeds=list(adapt.SEEDS), steps=60, source=adapt.sha256_file(__file__),
                          adaptation=adapt.sha256_file(adapt.__file__))
        target = destination / (medium+'.npz')
        receipt = target.with_suffix('.json')
        if receipt.exists():
            previous=json.loads(receipt.read_text(encoding='utf-8'))
            if previous['spec']!=parameters or previous['sha256']!=adapt.sha256_file(target):
                raise ValueError(f'Incompatible output at {target}. Choose a new --out directory.')
            continue
        if target.exists():
            raise FileExistsError(f'Missing receipt for {target}. Choose a new --out directory.')
        data=adapt.windows(raw,shift,times+VELOCITY_OFFSET_S,scale,medium,10.)
        picks=reference_samples(times,data['offsets'])
        np.testing.assert_array_equal(picks,data['picks'])
        waves = data['waves'][adapt.A].reshape(48,3,6000)
        picks = picks[adapt.A].reshape(48)
        summary = summarize(waves[:,:,:3001],picks)
        x=adapt.preprocess(engine.model,waves[:,:,:engine.samples])
        y=torch.as_tensor(picks,device=args.device,dtype=torch.long)
        engine.reset()
        frozen=engine.infer(x)[1]
        columns=[]
        for seed in adapt.SEEDS:
            engine.fit(x,y,seed,60)
            columns.append(adapt.projected(args.arch,engine.export())[0])
        adapt.atomic_npz(target,X=summary,F=frozen,W=np.asarray(columns))
        adapt.atomic_json(receipt,dict(spec=parameters,sha256=adapt.sha256_file(target)))
        print(args.arch,medium,flush=True)

def aggregate(folder):
    inputs = {}
    for arch in ARCHS:
        arrays = {key:[] for key in ['X','F','W']}
        for medium in IDS:
            f=folder/arch/(medium+'.npz')
            r=json.loads(f.with_suffix('.json').read_text(encoding='utf-8'))
            if r['sha256']!=adapt.sha256_file(f) or r['spec']['medium']!=medium or r['spec']['arch']!=arch:
                raise ValueError(f'Invalid input or receipt: {f}')
            with np.load(f,allow_pickle=False) as z:
                for key in arrays:arrays[key].append(z[key])
        inputs[arch]={key:np.stack(values) for key,values in arrays.items()}
    np.testing.assert_array_equal(inputs['phasenet']['X'],inputs['eqtransformer']['X'])
    train=np.arange(72)
    truth=np.tile([2.,5.,9.],48)
    sides=np.asarray([(r+d)%2 for r in range(6) for d in range(4)])
    results={}
    for label,baseline in [('waveform_summary',inputs['phasenet']['X']),('frozen_phasenet',inputs['phasenet']['F'])]:
        gram=kernel(baseline,train)
        solo=readout(gram,train,truth)[72:]
        for arch in ARCHS:
            weights=inputs[arch]['W']
            joint=np.stack([readout(gram+kernel(weights[:,i],train),train,truth)[72:] for i in range(3)])
            results[label+'+'+arch]=compare(solo,joint,truth[72:],sides)
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='cmd',required=True)
    p=cmd.add_parser('fit');p.add_argument('--wave-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--arch',choices=ARCHS,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--threads',type=int,default=1)
    p.add_argument('--ids',choices=IDS,nargs='+')
    p=cmd.add_parser('summarize');p.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.cmd=='fit':fit(args)
    else:aggregate(args.out)

