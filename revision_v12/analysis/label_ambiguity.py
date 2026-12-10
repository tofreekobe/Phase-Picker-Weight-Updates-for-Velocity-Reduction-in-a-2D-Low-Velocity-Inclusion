"""Exact coincidence of noise-free geometric label vectors relative to simulation origin."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CAL=HERE.parent/'calibration'
y=np.tile([2.,5.,9.],24)

def main():
    rows=[]
    with np.load(CAL/'physical.npz') as physical,np.load(CAL/'features.npz') as vectors:
        np.testing.assert_array_equal(physical['ids'],vectors['ids'])
        for clock in ['array','velocity']:
            dose=.0025 if clock=='velocity' else 0.
            raw=100*(physical['p_time_s']+dose)
            quant=np.rint(raw).astype(int)
            np.testing.assert_array_equal(quant,physical['reference_index_'+clock])
            for i,(side,sl) in enumerate([('C',slice(0,72)),('X',slice(72,144))]):
                for name in ['A','AB']:
                    arr=quant[sl,::2] if name=='A' else quant[sl]
                    if name=='A':
                        np.testing.assert_array_equal(arr.reshape(72,-1),np.rint(vectors['Tindex_A_'+clock][sl]*100).astype(int))
                    keys,grp=np.unique(arr.reshape(72,-1),axis=0,return_inverse=True)
                    total=0.
                    ambiguous=0
                    for k in range(len(keys)):
                        level=y[grp==k]
                        total+=abs(level-np.median(level)).sum()
                        if len(set(level))>1:ambiguous+=len(level)
                    rows.append(dict(library=side,clock=clock,paths=name,unique=len(keys),ambiguous=ambiguous,minimum_MAE_pp=total/len(y)))
    with (HERE/'results/time_vector_ambiguity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows[-1])
if __name__=='__main__':main()

