"""Recover the CEED experiment inputs by record identity and historical ENZ fingerprints."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
KEY=['event_id','network','station','location','instrument']
ACQ=['component','unit','p_phase_index','s_phase_index','p_phase_evaluation_mode','s_phase_evaluation_mode']
def sha(arr):return hashlib.sha256(np.ascontiguousarray(arr,dtype='<f4').tobytes()).hexdigest()

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=ROOT)
    options=cli.parse_args()
    root=options.root.resolve(); base=ROOT/'data/indices'
    with (base/'ceed_nc_geographic_matched.csv').open(encoding='utf-8-sig',newline='') as f:
        index=list(csv.DictReader(f))
    bykey={r['record_id']:r for r in index}
    with gzip.open(ROOT/'sources/ceed_enz_fingerprints.csv.gz','rt',encoding='ascii',newline='') as f:
        old={r['record_id']:(r['enz_sha256'],r['reverse_components']) for r in csv.DictReader(f)}
    assert len(index)==len(bykey)==len(old)==1968
    recovered=root/'assets/source_documents/ceed_recovered'
    recovered.mkdir(parents=True,exist_ok=True)
    found=set();flips=0
    rows=json.loads((ROOT/'sources/files.json').read_text(encoding='utf-8'))
    for source in [r for r in rows if r['group']=='ceed-current']:
        path=root/source['path']
        with path.open('rb') as f:archive_hash=hashlib.file_digest(f,'sha256').hexdigest()
        if archive_hash!=source['sha256']:raise ValueError(f'Unexpected Parquet bytes: {path}')
        parquet=pq.ParquetFile(path);offset=0
        for group in range(parquet.num_row_groups):
            info=parquet.read_row_group(group,columns=KEY+ACQ).to_pylist()
            wave=parquet.read_row_group(group,columns=['waveform']).column(0)
            for i,meta in enumerate(info):
                name='.'.join(str(meta[k] or '') for k in KEY)
                if name not in bykey:continue
                if name in found:raise ValueError(f'Duplicate trace: {name}')
                row=bykey[name]
                if (meta['component'],meta['unit'],meta['p_phase_evaluation_mode'],meta['s_phase_evaluation_mode'])!=('ENZ','micro m/s','manual','manual'):
                    raise ValueError(f'Components, units or annotation type changed: {name}')
                if (meta['p_phase_index'],meta['s_phase_index'])!=(int(float(row['p_sample'])),int(float(row['s_sample']))):
                    raise ValueError(f'Arrival indices changed: {name}')
                a=np.stack([np.asarray(c.values.to_numpy(zero_copy_only=False),dtype='<f4') for c in wave[i]])
                if a.shape!=(3,12288):raise ValueError(f'Unexpected waveform shape: {name}')
                historical,reverse=old[name]
                if not reverse:
                    if sha(a)!=historical:raise ValueError(f'Historical fingerprint mismatch: {name}')
                    row.update(path=source['path'],row_index=offset+i)
                else:
                    changed=a.copy()
                    for component in reverse:
                        changed['ENZ'.index(component)]*=-1.
                    if sha(changed)!=historical:raise ValueError(f'Polarity restoration failed: {name}')
                    physical=changed*float(row['unit_multiplier'])
                    target=recovered/(hashlib.sha256(name.encode()).hexdigest()[:24]+'.npz')
                    np.savez_compressed(target,waveform_enz_m_s=physical)
                    row.update(path=target.relative_to(root).as_posix(),format='npz',unit_multiplier='1',row_index='')
                    flips+=1
                found.add(name)
            offset+=len(info)
    if found!=set(bykey):raise ValueError(f'Missing historical IDs: {sorted(set(bykey)-found)[:10]}')
    index_path=recovered/'ceed_nc_geographic_matched.csv'
    with index_path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(index[0]));writer.writeheader();writer.writerows(index)
    print(f'{len(index)} historical records verified; {flips} sign restorations. Index: {index_path}')
if __name__=='__main__':main()

