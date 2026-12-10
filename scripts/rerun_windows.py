"""Regenerate paired waveforms, repeat the EQTransformer fits and read the signed contrasts."""
from pathlib import Path
import argparse,csv,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'revision_v12/intervention'),str(ROOT/'reproduction')]
import paired_data as pairs
import train
from readout import Frozen,lookup
import reproduce
import numpy as np
import torch

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wave-root',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--grid-fits',type=Path,help='Use fresh centered EQTransformer fits from rerun_main_grid.py')
    cli.add_argument('--geom',nargs='+',choices=[f'X{i}{j}' for i in range(6) for j in range(4)])
    args=cli.parse_args()
    out=args.out.resolve()
    pairs.DATA=out/'pairs';pairs.DATA.mkdir(parents=True,exist_ok=True)
    train.FIT=out/'fits';train.FIT.mkdir(exist_ok=True)
    wave=args.wave_root.resolve()
    pairs.adapt.HERE=wave/'revision_20261208';pairs.adapt.OLD=wave/'runs/cloud_continuous_data_20261115/waveforms'
    if args.grid_fits:
        centered=[]
        for i,j,k in np.ndindex(6,4,3):
            name=f'C{i}{j}{k}';p=args.grid_fits/'eqtransformer'/(name+'.npz')
            receipt=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
            assert receipt['sha256']==pairs.adapt.sha256_file(p) and receipt['spec']['medium']==name
            with np.load(p) as z:centered.append(z['W'][0])
        centered=np.array(centered)
    else:
        with np.load(ROOT/'reproduction/data/readout_inputs.npz') as z:centered=z['eqtransformer_updates'][:72,0]
    reader=Frozen(centered,np.tile([2.,5.,9.],24))
    torch.set_num_threads(1)
    engine=pairs.adapt.Engine('eqtransformer','cuda',graph=True)
    rows=[]
    for geom in args.geom or [f'X{i}{j}' for i,j in np.ndindex(6,4)]:
        i,j=int(geom[1]),int(geom[2])
        pairs.geom(i,j)
        for rep in range(2):
            pair=pairs.DATA/f'{geom}_{rep}.npz';train.run(engine,pair)
            folder=train.FIT/f'{geom}_{rep}'
            for host in [5,9]:
                for arm in ['host','s','adj','wrong','self','natural','fixed_s','fixed_adj']:
                    with np.load(lookup(folder,host,arm)) as z:pred=reader(z['P'])
                    rows.append(dict(geometry=geom,repetition=rep,host=host,donor=14-host,arm=arm,
                                     center_x_km=10 if (i+j)%2==0 else 14,direction_sign=1 if host==5 else -1,w_only=pred))
    csv_path=out/'training_windows.csv'
    with csv_path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if len(rows)==768:
        reproduce.DATA=out
        print(json.dumps(reproduce.window_checks(),indent=2))
    else:print(f'{len(rows)} conditional predictions saved in {csv_path}')

if __name__=='__main__':main()

