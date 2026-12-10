"""Portable, CPU-only replay of original/shifted clean records and analytic labels.

python rebuild_clean.py --out ../fresh_project --ids C000 X000 --check-adapt
python rebuild_clean.py --out ../fresh_all --all
Optional --compare checks old waveform/label archives. --from-archive ONLY
repackages existing clean samples. Never writes back into the source project.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REV='revision_20261208'
RUN='runs/cloud_continuous_data_20261115/waveforms'
OLD='assets/synthetic/cloud_continuous'
XW=REV+'/new_media/waveforms'
CORE=['configs/synthetic_v4.json','assets/synthetic/geometry.json',OLD+'/manifest.json',
      'code/src/seisstruct/__init__.py','code/src/seisstruct/physics.py',
      'code/scripts/prepare_cloud_waveforms.py','code/scripts/materialize_cloud_continuous_media.py',
      REV+'/new_media.py',REV+'/labels.py',REV+'/rebuild_clean.py']
EXTRA=[REV+'/adapt.py','code/scripts/run_cloud_adaptation.py']+[
    'code/src/seisstruct/'+name+'.py' for name in ('models','necessity','runtime')]


def module(root,name):
    path=root/REV/(name+'.py')
    spec=importlib.util.spec_from_file_location('replay_'+name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    if obj.ROOT.resolve()!=root:
        raise RuntimeError('incorrect project root for '+name)
    return obj


def fresh_tree(out,check_adapt):
    if out is None:
        root=Path(tempfile.mkdtemp(prefix='clean_replay_')).resolve()
    else:
        root=out.expanduser().resolve()
        root.mkdir(parents=True,exist_ok=False)
    print('New project root:',root,flush=True)
    paths=list(CORE)
    if check_adapt or all((ROOT/k).is_file() for k in EXTRA):
        paths.extend(EXTRA)
    paths.extend([str(p.relative_to(ROOT)) for p in sorted((ROOT/OLD).glob('*_si.npz'))])
    for rel in paths:
        dest=root/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/rel,dest)
    os.environ['SEISBENCH_CACHE_ROOT']=str(root/'.cache/seisbench')
    os.environ['MPLCONFIGDIR']=str(root/'.cache/matplotlib')
    return root


def source_archive(mid,m):
    path=ROOT/(XW if mid.startswith('X') else RUN)/(mid+'.npz')
    digest=m.wave.sha256(path)
    if json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))['sha256']!=digest:
        raise ValueError('Source archive hash mismatch for '+mid)
    return path,digest


def run(args):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]=str(args.threads)
    import numpy as np
    root=fresh_tree(args.out,args.check_adapt)
    m=module(root,'new_media')
    lab=module(root,'labels')
    if m.ARCHIVE.resolve()!=root/RUN or m.OUT.resolve()!=root/REV/'new_media':
        raise RuntimeError('output mapping would leave the new project')
    old=lab.media(m.OLD)
    shifted=m.materialize()
    items={it['medium_id']:it for it in old+shifted}
    if len(old)!=84 or len(shifted)!=72 or len(items)!=156:
        raise ValueError('expected 84 original and 72 shifted media')
    ids=list(dict.fromkeys(['N00']+(sorted(items) if args.all else args.ids)))
    if set(ids)-items.keys():
        raise ValueError('Unknown medium IDs: '+str(set(ids)-items.keys()))
    mode='archive_repack' if args.from_archive else 'cpu_forward'
    meta=dict(mode=mode,threads=args.threads,python=sys.version.split()[0],numpy=np.__version__,
              requested_media=ids,pml_width_cells=20,completed=[],reference_l2_limit=m.ALIGNMENT_MAX_TRACE_L2)
    if not args.from_archive:
        import torch,deepwave,scipy
        torch.set_num_threads(args.threads)
        meta.update(torch=torch.__version__,scipy=scipy.__version__,deepwave=deepwave.__version__)
    meta['input_hashes']={p:m.wave.sha256(root/p) for p in CORE}
    check=module(root,'adapt') if args.check_adapt else None
    if check and check.OLD.resolve()!=root/RUN:
        raise RuntimeError('adapt.inputs does not address the replay directory')
    baseline=None
    for mid in ids:
        start=time.monotonic()
        item=items[mid]
        directory=m.OUT if mid.startswith('X') else m.OLD
        material=directory/item['path']
        if m.wave.sha256(material)!=item['sha256']:
            raise ValueError('Material checksum mismatch: '+mid)
        target=root/(XW if mid.startswith('X') else RUN)/(mid+'.npz')
        src_hash=None
        if args.from_archive or args.compare:
            src,src_hash=source_archive(mid,m)
        if args.from_archive:
            with np.load(src,allow_pickle=False) as f:
                data={k:f[k] for k in ('waveforms_enz60_clean','shift_samples','source_ids',
                         'receiver_ids','train_source_ids','validation_source_ids')}
        elif mid.startswith('N') and baseline is not None and item['sha256']==items['N00']['sha256']:
            data=baseline
        else:
            data=m.record(m.forward(mid,'cpu',20))
        if mid=='N00':
            baseline=data
        raw,offset=data['waveforms_enz60_clean'],data['shift_samples']
        if raw.shape!=(8,12,3,6000) or raw.dtype!=np.float32 or not np.isfinite(raw).all() or raw[:,:,0].any():
            raise ValueError('Bad waveform: '+mid)
        for k,v in [('source_ids',m.wave.SOURCE_IDS),('receiver_ids',m.RECEIVERS),
                    ('train_source_ids',m.wave.TRAIN_SOURCE_IDS),('validation_source_ids',m.wave.VALIDATION_SOURCE_IDS)]:
            np.testing.assert_array_equal(data[k],v)
        if offset.shape!=(8,12) or any(raw[i,j,:,:offset[i,j]].any() for i,j in np.ndindex(8,12)):
            raise ValueError('Bad shifts: '+mid)
        np.testing.assert_array_equal(offset,baseline['shift_samples'])
        tt=lab.travel_times(item)
        p=tt+lab.PEAK
        new_labels=dict(medium_id=mid,p_time_s=p,travel_time_s=tt,
                        p_samples_60=np.rint(lab.FS*p).astype(np.int32)+offset,shift_samples=offset,
                        source_ids=lab.IDS,receiver_ids=lab.RID,source_peak_s=lab.PEAK,sampling_rate_hz=lab.FS)
        receipt=dict(medium_id=mid,mode=mode,unit='m/s',component_order='ENZ',samples_60=6000,
                     sampling_rate_hz=100,noise=None,material_sha256=item['sha256'],
                     source_archive_sha256=src_hash,reused_N00=mid!='N00' and data is baseline)
        if args.compare:
            with np.load(src,allow_pickle=False) as ref:
                for k in data:
                    if k!='waveforms_enz60_clean':
                        np.testing.assert_array_equal(data[k],ref[k])
                diff=m.error_stats(ref['waveforms_enz60_clean'],raw)
            receipt['agreement']=diff
            if diff['max_trace_relative_l2']>m.ALIGNMENT_MAX_TRACE_L2:
                raise ValueError(f'{mid} outside numerical tolerance: {diff}')
            with np.load(HERE/'labels'/(mid+'.npz'),allow_pickle=False) as ref:
                for k,v in new_labels.items():
                    if np.asarray(v).dtype.kind=='f':
                        np.testing.assert_allclose(v,ref[k],rtol=0,atol=1.e-12)
                    else:
                        np.testing.assert_array_equal(v,ref[k])
        m.wave.atomic_npz(target,**data)
        label_file=lab.OUT/(mid+'.npz')
        m.wave.atomic_npz(label_file,**new_labels)
        receipt.update(sha256=m.wave.sha256(target),label_sha256=m.wave.sha256(label_file))
        m.wave.write_json(target.with_suffix('.json'),receipt)
        if check:
            a,b,c,d,e=check.inputs(mid)
            for u,v in [(a,raw),(b,offset),(c,p)]:
                np.testing.assert_array_equal(u,v)
            if (d,e)!=(receipt['sha256'],receipt['label_sha256']):
                raise ValueError('Loading check failed for '+mid)
        receipt.update(elapsed_s=round(time.monotonic()-start,3),adapt_inputs_checked=bool(check))
        meta['completed'].append(receipt)
        m.wave.write_json(root/'rebuild_receipt.json',meta)
        print(json.dumps(receipt,allow_nan=False),flush=True)
    print('Complete:',len(ids),'media in',root,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='a new project root, must not exist; default: new system temp directory')
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--ids',nargs='+',default=['C000','X000'],help='N00 always included as noise reference')
    options.add_argument('--all',action='store_true',help='rebuild all 156 records of 96 traces each')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--compare',action='store_true',help='require reference waveforms, hashes and analytic labels')
    parser.add_argument('--from-archive',action='store_true',help='repackage clean arrays from source NPZ, NO forward modelling')
    parser.add_argument('--check-adapt',action='store_true',help='verify the actual adapt.inputs reader, without training')
    args=parser.parse_args()
    if args.threads<1:
        parser.error('--threads must be positive')
    run(args)
