"""Refit the 16 CEED PhaseNet checkpoints and score CEED and INSTANCE from provider waveforms."""
import argparse
from pathlib import Path
import csv, hashlib, json, sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'revision_20261208/field'),str(ROOT/'revision_20261208'),str(ROOT),
              str(ROOT/'code/src'),str(ROOT/'code/scripts')]
import numpy as np
import pandas as pd
import torch
import field_retrain as replay
import run_instance_external_audit as ext
import run_real_region_adaptation as reg
from seisstruct.models import load_model,prepare_input
from seisstruct.runtime import set_determinism,atomic_npz,atomic_json,sha256_file

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    cli.add_argument('--ceed-index',type=Path,default=ROOT/'data/indices/ceed_nc_geographic_matched.csv')
    args=cli.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    replay.DEVICE=args.device
    torch.set_num_threads(3)
    set_determinism(replay.f.SEED)
    basis=ROOT/'data/indices'
    ce=pd.read_csv(args.ceed_index)
    keys=pd.read_csv(basis/'ceed_training_membership.csv')
    train=keys.merge(ce,on=['record_id','region'],validate='many_to_one',how='left',sort=False)
    test=ce[ce.split=='test'].reset_index(drop=True)
    source=pd.read_csv(basis/'all_records.csv',low_memory=False)
    assert len(test)==474 and len(train)==16*353 and train.split.eq('train').all()
    assert len(source)==6396 and source.dataset.eq('INSTANCE').all() and source.split.eq('external_test').all()
    rows=pd.concat([train.drop_duplicates('record_id'),test],ignore_index=True)
    spec={'datasets':{rel:sha256_file(ROOT/rel) for rel in sorted(set(rows.path)|set(source.path))},
          'indices':{p.name:sha256_file(p) for p in sorted(basis.glob('*.csv'))},'ceed_index_sha256':sha256_file(args.ceed_index),'device':args.device,
          'torch':str(torch.__version__),'replay':sha256_file(replay.__file__),'runner':sha256_file(__file__)}
    receipt=out/'inputs.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf-8'))!=spec:raise ValueError('Output contains a different run')
    atomic_json(receipt,spec)
    full=reg._load_full_waveforms(rows.sort_values(['path','row_index']))
    reg.dataset_io.parquet_group.cache_clear()
    parent=load_model(ROOT,'phasenet','cpu')
    obs,picks,_=replay.crops(test,full,replay.f.SEED,parent)
    italian,ip,meta,failures=ext._load_crops(ROOT,source)
    if failures or len(italian)!=6396:raise ValueError('INSTANCE input mismatch')
    it=prepare_input(parent,torch.from_numpy(italian));del italian
    for seed in replay.f.SEEDS:
        for region in (replay.f.N,replay.f.S):
            name=f'{region[-5:]}_{seed}'
            target=out/(name+'.npz');note=out/(name+'.json')
            if note.exists():
                if json.loads(note.read_text(encoding='utf-8'))['sha256']!=sha256_file(target):raise ValueError(name)
                continue
            ordered=train[(train.model_seed==seed)&(train.region==region)].reset_index(drop=True)
            assert len(ordered)==353 and ordered.record_id.nunique()==353
            model,_=replay.fit(ordered,full,seed,region,check_historical_checkpoint=False)
            cl,ce_err=replay.evaluate_ceed(model,obs,picks,test)
            il,ie=replay.evaluate_instance(model,it,ip)
            atomic_npz(target, ceed_record=test.record_id.to_numpy(dtype=str), ceed_loss=cl, ceed_error=ce_err,
                       instance_record=meta.record_id.to_numpy(dtype=str), instance_loss=il, instance_error=ie)
            atomic_json(note,dict(sha256=sha256_file(target)))
            print(name,flush=True)

if __name__=='__main__':main()

