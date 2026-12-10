"""Read indexed physical-velocity waveforms; no model fitting or label prediction."""
from pathlib import Path
from functools import lru_cache
import numpy as np, h5py, pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
@lru_cache(maxsize=2)
def parquet_group(path,group):
    return pq.ParquetFile(path).read_row_group(group,columns=['waveform'])['waveform']
def load_waveform(row):
    p=ROOT/str(row['path']);kind=row['format']
    if kind=='npz':
        with np.load(p,allow_pickle=False) as f:a=f['waveform_enz_m_s'].copy()
    elif kind=='hdf5':
        with h5py.File(p,'r') as f:a=f[str(row['dataset_key'])][...]
    elif kind=='parquet':
        pf=pq.ParquetFile(p);remaining=int(row['row_index'])
        for group in range(pf.num_row_groups):
            n=pf.metadata.row_group(group).num_rows
            if remaining<n:
                a=np.asarray(parquet_group(str(p),group)[remaining].as_py(),dtype='float32');break
            remaining-=n
        else:raise IndexError(row['row_index'])
    else:raise ValueError(kind)
    a=np.asarray(a,dtype=np.float32)*float(row['unit_multiplier'])
    assert a.ndim==2 and a.shape[0]==3 and np.isfinite(a).all()
    assert row['component_order']=='ENZ' and float(row['sampling_rate'])==100 and row['unit']=='m/s'
    return a
def phase_window(row,seed=0,npts=3001):
    a=load_waveform(row);p=float(row['p_sample']);rng=np.random.default_rng(seed)
    # Vary P position across examples; never let the fixed cache offset encode the target.
    lo=max(0,int(np.ceil(p-2200)));hi=min(a.shape[1]-npts,int(np.floor(p-500)))
    if lo>hi:raise ValueError('Insufficient context for randomized P crop')
    start=int(rng.integers(lo,hi+1));return a[:,start:start+npts],p-start,start
