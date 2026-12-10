"""Read frozen physical-velocity records with explicit split and crop contracts."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib
import math
from typing import Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REQUIRED_COLUMNS = {'dataset','record_id','path','format','p_sample','sampling_rate',
                    'component_order','unit','unit_multiplier','split'}


def _path(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    candidate = (root / str(relative)).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Record path escapes the declared project root')
    return candidate


def read_index(root: Path, path: str = 'data/indices/all_records.csv') -> pd.DataFrame:
    """Read an index without changing its frozen rows or roles."""
    frame = pd.read_csv(_path(root, path), low_memory=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f'Index missing columns: {sorted(missing)}')
    if frame[['dataset','record_id']].duplicated().any():
        raise ValueError('Duplicate dataset/record_id in index')
    return frame


@lru_cache(maxsize=2)
def _parquet_group(path: str, group: int, size: int, mtime: int):
    # The file fingerprint invalidates this bounded cache if a source changes.
    return pq.ParquetFile(path).read_row_group(group, columns=['waveform'])['waveform']


def load_waveform(root: Path, row: Mapping) -> np.ndarray:
    """Return physical velocity [ENZ, time] in m/s at 100 Hz; never pad or reorder."""
    if str(row['component_order']) != 'ENZ' or float(row['sampling_rate']) != 100:
        raise ValueError('Index contract requires ENZ at 100 Hz')
    if str(row['unit']) != 'm/s':
        raise ValueError('Index output unit must be m/s')
    scale = float(row['unit_multiplier'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid physical-unit multiplier')
    file = _path(root, row['path'])
    kind = str(row['format'])
    if kind == 'npz':
        with np.load(file, allow_pickle=False) as data:
            wave = data['waveform_enz_m_s'].copy()
    elif kind == 'hdf5':
        with h5py.File(file,'r') as data:
            wave = data[str(row['dataset_key'])][...]
    elif kind == 'parquet':
        index = float(row['row_index'])
        if not math.isfinite(index) or index < 0 or not index.is_integer():
            raise ValueError('Parquet row index must be a nonnegative integer')
        left = int(index)
        parquet = pq.ParquetFile(file)
        stat = file.stat()
        for group in range(parquet.num_row_groups):
            n = parquet.metadata.row_group(group).num_rows
            if left < n:
                wave = np.asarray(_parquet_group(str(file),group,stat.st_size,stat.st_mtime_ns)[left].as_py())
                break
            left -= n
        else:
            raise IndexError(f'Parquet row outside file: {index}')
    else:
        raise ValueError(f'Unsupported waveform format: {kind}')
    wave = np.asarray(wave,dtype=np.float32) * scale
    if wave.ndim != 2 or wave.shape[0] != 3 or wave.shape[1] < 2 or not np.isfinite(wave).all():
        raise ValueError('Waveform must be finite [3,time]')
    if not np.any(np.ptp(wave,axis=1)>0):
        raise ValueError('All waveform components are constant')
    return np.ascontiguousarray(wave)


def select_records(root: Path, dataset: str, split: str, limit: int | None,
                   seed: int, *, allow_evaluation: bool = False,
                   path: str = 'data/indices/all_records.csv') -> pd.DataFrame:
    """Deterministic selection; accessing held-out roles requires explicit intent."""
    if split not in {'train','validation','test','external_test'}:
        raise ValueError('An explicit known split is required')
    if split in {'test','external_test'} and not allow_evaluation:
        raise ValueError('Held-out selection requires allow_evaluation=True')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive or None')
    frame = read_index(root,path)
    chosen = frame[(frame.dataset==dataset)&(frame.split==split)].sort_values('record_id').reset_index(drop=True)
    if chosen.empty:
        raise ValueError(f'No records for {dataset}/{split}')
    if limit is not None and limit < len(chosen):
        indices=np.random.default_rng(seed).choice(len(chosen),limit,replace=False)
        chosen=chosen.iloc[np.sort(indices)]
    return chosen.reset_index(drop=True).copy()


def _row_at(rows, i: int):
    return rows.iloc[int(i)] if isinstance(rows,pd.DataFrame) else rows[int(i)]


def make_batch(root: Path, rows, indices: Sequence[int], seed: int, n_samples: int,
               *, purpose: str = 'training'):
    """Deterministic real crops, with exact P offset and crop diversity metadata.

    The caller must save ``indices`` and ``seed`` at each optimizer step. An
    evaluation batch is available only with an explicit ``purpose='evaluation'``.
    No station/event metadata is provided as a network feature.
    """
    if purpose not in {'training','evaluation'}:
        raise ValueError('purpose must be training or evaluation')
    if n_samples < 3 or len(indices) == 0:
        raise ValueError('Nonempty batch and n_samples >= 3 required')
    waves=[]; picks=[]; provenance=[]
    for i in indices:
        row=_row_at(rows,int(i))
        split=str(row['split'])
        if purpose=='training' and split!='train':
            raise ValueError(f'Training batch cannot use {split}')
        wave=load_waveform(root,row)
        p=float(row['p_sample'])
        if not math.isfinite(p) or not 0 <= p < wave.shape[-1]:
            raise ValueError('P arrival is outside the real waveform')
        if wave.shape[-1] < n_samples:
            raise ValueError(f'Insufficient real context: {wave.shape[-1]} < {n_samples}; padding disabled')
        # Preserve the prior PhaseNet protocol, scaled only for tiny unit tests.
        p_min=min(500,max(1,int(n_samples*.15)))
        p_max=min(2200,n_samples-p_min-1)
        low=max(0,int(math.ceil(p-p_max)))
        high=min(wave.shape[-1]-n_samples,int(math.floor(p-p_min)))
        if high < low:
            raise ValueError('Insufficient real context for the predeclared P-position crop')
        key=f'{int(seed)}|{row["dataset"]}|{row["record_id"]}'.encode('utf-8')
        crop_seed=int.from_bytes(hashlib.sha256(key).digest()[:8],'little')
        start=int(np.random.default_rng(crop_seed).integers(low,high+1))
        sample=wave[:,start:start+n_samples]
        waves.append(sample);picks.append(p-start)
        provenance.append(dict(record_id=str(row['record_id']),dataset=str(row['dataset']),
            event_id=str(row.get('event_id','')),sequence_group=str(row.get('sequence_group','')),
            station_id=str(row.get('station_id','')),split=split,purpose=purpose,
            source_path=str(row['path']),crop_start=start,n_samples=int(n_samples),
            p_sample=float(p-start),sampling_rate_hz=100,unit='m/s',component_order='ENZ',
            crop_low=low,crop_high=high,crop_candidate_count=high-low+1,
            low_crop_diversity=(high-low+1<100),seed=int(seed),crop_seed=crop_seed))
    return np.stack(waves).astype(np.float32),np.asarray(picks,dtype=np.float32),provenance
