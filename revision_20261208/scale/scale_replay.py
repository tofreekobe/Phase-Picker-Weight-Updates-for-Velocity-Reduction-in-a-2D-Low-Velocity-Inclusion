"""Reproduce the seven-radius screen. See method_zh.txt for physical conventions.

python scale_replay.py --collect   # from the original project, once
python scale_replay.py             # offline from scale_inputs.zip, needs NumPy
python scale_replay.py --from-traces  # standard library only, from scale_traces.csv
"""
from pathlib import Path
from statistics import median
import csv
import hashlib
import io
import json
import math
import argparse
import zipfile

HERE=Path(__file__).resolve().parent
RUN='runs/sparc_resolution_20261109_v2_8fe85b66cf'
ASSET='assets/synthetic'
REVIEW='manuscript/投稿前审阅_20261208/核验/尺度复核.csv'
FIG='manuscript/phase_parameter_information_v0.8/source_data'
INPUT=HERE/'scale_inputs.zip'
SOURCES=['S01','S03','S05','S07']
RECEIVERS=[f'R{j:02d}' for j in range(1,13)]
RADII=[200,400,800,1200,1600,2400,3200]
PAIRS=[(9,7),(9,0),(7,0)]
WINDOWS=['full','P']
IDS=['M0']+[f'SPARC_r{r:04d}_a{a:02d}' for r in RADII for a in (7,9)]


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def load_csv(buf):
    return list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig'))))


def collect(root):
    """Collect only measurement inputs and check their original receipts."""
    import numpy as np
    run=root/RUN
    cfg=json.loads((run/'config.json').read_bytes())
    conf_hash=sha((run/'config.json').read_bytes())
    files={}
    source_rows=[]
    def add(name,path,expected=None):
        data=path.read_bytes()
        if expected:
            check(sha(data)==expected,'Hash differs from original receipt: '+name)
        files[name]=data
        source_rows.append(dict(archive_name=name,project_path=path.relative_to(root).as_posix(),
                                bytes=len(data),sha256=sha(data),receipt_checked=bool(expected)))
    def receipts(folder):
        meta=json.loads((folder/'commit.json').read_bytes())
        check(conf_hash==meta['config_sha256'],'configuration mismatch')
        return {a['path'].replace(chr(92),'/').split('/')[-1]:a['sha256'] for a in meta['artifacts']}
    for name in ['geometry.json','sparc_resolution_manifest.json']:
        rel=ASSET+'/'+name
        add(name,root/rel,cfg['input_hashes'][rel])
    manifest=json.loads(files['sparc_resolution_manifest.json'])
    material={m['medium_id']:m['sha256'] for m in manifest['media']}
    material['M0']=next(m['sha256'] for m in cfg['media'] if m['medium_id']=='M0')
    check(set(material)==set(IDS),'wrong scale media')
    check(cfg['sources']==SOURCES and cfg['source']['main_frequency_hz']==2 and
          cfg['source']['peak_time_s']==.75 and cfg['time']['output_sampling_rate_hz']==100
          and cfg['time']['output_samples']==3001 and cfg['physics']['grid_spacing_m']==100,
          'unexpected time, source, or grid settings')
    for mid in IDS:
        unit=run/'units'/('simulate_'+mid)
        add(mid+'.npz',unit/'waveforms.npz',receipts(unit)['waveforms.npz'])
        add('media/'+mid+'.npz',root/ASSET/(mid+'_si.npz'),material[mid])
        with np.load(io.BytesIO(files['media/'+mid+'.npz']),allow_pickle=False) as a:
            radius=0 if mid=='M0' else int(mid[7:11])
            fraction=0 if mid=='M0' else int(mid[-2:])/100
            mask=(a['x_m'][None,:].astype(float)-12000)**2+(a['depth_m'][:,None].astype(float)-6000)**2<=radius**2
            for name,speed in [('vp_m_s',6000),('vs_m_s',3464)]:
                np.testing.assert_array_equal(a[name],np.where(mask,speed*(1-fraction),speed).astype('float32'))
            check(np.all(a['density_kg_m3']==2700),'unexpected density')
    refs=receipts(run/'units/resolution_analysis')
    for name in ('resolution_ladder.csv','resolution_by_source.csv'):
        add(name,run/'analysis'/name,refs[name])
    add('review.csv',root/REVIEW)
    add('F05.csv',root/FIG/'F05_resolution_ladder.csv')
    add('prior.csv',root/FIG/'prior_evidence/resolution_ladder.csv')
    # Exclude the original absolute user path in source_protocol.
    subset={k:cfg[k] for k in ('source','physics','time','sources','scale_radii_m','amplitudes')}
    subset.update(original_config_sha256=conf_hash,original_run=RUN)
    files['settings.json']=json.dumps(subset,ensure_ascii=False,indent=2).encode()
    files['checksums.json']=json.dumps({k:sha(v) for k,v in files.items()},indent=2).encode()
    with zipfile.ZipFile(INPUT,'w') as z:
        for name,buf in files.items():
            item=zipfile.ZipInfo(name,date_time=(2026,12,8,0,0,0))
            item.compress_type=zipfile.ZIP_STORED if name.endswith('.npz') else zipfile.ZIP_DEFLATED
            z.writestr(item,buf)
    dump_csv(HERE/'scale_inputs.csv',source_rows)


def trace_rows():
    """Compute each numerator and denominator separately using original samples."""
    import numpy as np
    with zipfile.ZipFile(INPUT) as z:
        for name,digest in json.loads(z.read('checksums.json')).items():
            check(sha(z.read(name))==digest,'archive member mismatch: '+name)
        geometry=json.loads(z.read('geometry.json'))
        refs={name:load_csv(z.read(name)) for name in z.namelist() if name.endswith('.csv')}
        sy=[s for s in geometry['sources'] if s['source_id'] in SOURCES]
        rx=geometry['receivers']
        check([s['source_id'] for s in sy]==SOURCES and [r['receiver_id'] for r in rx]==RECEIVERS,'geometry order')
        def xy(p):
            return p['x_m'],p['depth_m']
        t0=np.array([[math.dist(xy(s),xy(r))/6000+.75 for r in rx] for s in sy])
        waves={}
        for mid in IDS:
            with np.load(io.BytesIO(z.read(mid+'.npz')),allow_pickle=False) as q:
                x=q['waveforms_enz_m_s'].astype(float)
                check(q['source_ids'].tolist()==SOURCES and x.shape==(4,12,3,3001)
                      and np.isfinite(x).all() and not x[:,:,0,:].any(),'invalid '+mid)
                waves[mid]=x
                if mid=='M0':
                    np.testing.assert_allclose(q['diagnostic_p_time_s'],t0,rtol=0,atol=1e-12)
    p=np.rint(t0*100).astype(int)
    check(p.min()>=20 and p.max()+90<=3001,'P window out of range')
    def rms(x):
        return math.sqrt(float(np.mean(x*x)))
    rows=[]
    for i,s in enumerate(SOURCES):
        for j,rec in enumerate(RECEIVERS):
            centre=int(p[i,j])
            m0=waves['M0'][i,j]
            noise=.05*rms(m0[:,centre-20:centre+20])
            check(noise>1e-30,'invalid M0 reference')
            for r in RADII:
                w={a:waves[f'SPARC_r{r:04d}_a{a:02d}'][i,j] for a in (7,9)}
                w[0]=m0
                for hi,lo in PAIRS:
                    y=w[hi]-w[lo]
                    for window,segment in [('full',y),('P',y[:,centre-10:centre+90])]:
                        d=rms(segment)
                        rows.append(dict(window=window,high_pct=hi,low_pct=lo,radius_m=r,source=s,
                                         receiver=rec,p_index_0based=centre,diff_rms_m_s=d,
                                         reference_noise_m_s=noise,ratio=d/noise))
    return rows,refs


def aggregate(groups):
    if len(groups)!=4 or any(len(g)!=12 for g in groups):
        raise ValueError('need 4 sources x 12 stations')
    med=[median(v) for v in groups]
    frac=[sum(q>2 for q in v)/12 for v in groups]
    a,b=median(med),median(frac)
    return dict(median_ratio=a,min_source_median=min(med),max_source_median=max(med),
                median_fraction_gt2=b,pass_ratio=a>=2,pass_fraction=b>=.5,
                pass_both=a>=2 and b>=.5)


def summarize(rows):
    samples={}
    check(len(rows)==2016,'need 2016 trace comparisons')
    for v in rows:
        key=(v['window'],int(v['high_pct']),int(v['low_pct']),int(v['radius_m']),v['source'],v['receiver'])
        d,n=float(v['diff_rms_m_s']),float(v['reference_noise_m_s'])
        check(key not in samples and n>0 and d>=0 and math.isfinite(n+d),'invalid or repeated trace')
        check(math.isclose(d/n,float(v['ratio']),rel_tol=1e-12),'ratio mismatch')
        samples[key]=(d/n,d)
    source_rows,totals,first=[],[],[]
    for window in WINDOWS:
        for hi,lo in PAIRS:
            series=[]
            for r in RADII:
                header=dict(window=window,high_pct=hi,low_pct=lo,radius_m=r,
                            numerator_samples=3001 if window=='full' else 100,
                            original_design=window=='full' and (hi,lo)==(9,7))
                groups=[]
                for s in SOURCES:
                    records=[samples[window,hi,lo,r,s,k] for k in RECEIVERS]
                    ratios,diff=zip(*records)
                    groups.append(ratios)
                    source_rows.append(dict(**header,source=s,median_diff_rms_m_s=median(diff),
                                            median_ratio=median(ratios),fraction_gt2=sum(x>2 for x in ratios)/12))
                series.append(dict(**header,**aggregate(groups)))
            hit=next((v for v in series if v['pass_both']),None)
            check(hit is not None,'no qualifying radius, check the input versions')
            first.append(hit.copy())
            totals.extend(dict(**v,first_passing_radius_m=hit['radius_m']) for v in series)
    return source_rows,totals,first


def verify(refs,source_rows,totals):
    def close(x,y):
        check(math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-14),f'value mismatch {x} vs {y}')
    key=lambda r:(r['window'],r['high_pct'],r['low_pct'],r['radius_m'])
    all_rows={key(r):r for r in totals}
    labels={(str(h)+'% 对 '+(str(l)+'%' if l else 'M0')):(h,l) for h,l in PAIRS}
    review=set()
    for v in refs['review.csv']:
        k=({'全窗':'full','P窗':'P'}[v['分子窗']],*labels[v['对比']],int(v['半径_m']))
        review.add(k)
        q=all_rows[k]
        for a,b in [('median_ratio','差噪比跨源中位数'),('min_source_median','源中位数最小值'),
                    ('max_source_median','源中位数最大值'),('median_fraction_gt2','超2记录比例跨源中位数'),
                    ('first_passing_radius_m','首次达标半径_m'),('numerator_samples','分子样点数')]:
            close(q[a],v[b])
        for a,b in [('pass_both','双判据达标'),('pass_ratio','比值中位数至少2'),
                    ('pass_fraction','比例中位数至少0.5'),('original_design','原实验')]:
            check(str(q[a])==v[b],'review flag differs')
    check(len(review)==len(refs['review.csv'])==42,'incomplete review')
    for name in ('resolution_ladder.csv','F05.csv','prior.csv'):
        check(len(refs[name])==7,'incomplete ladder')
        for r,v in zip(RADII,refs[name]):
            close(r,float(v['radius_km'])*1000 if 'radius_km' in v else v['radius_m'])
            q=all_rows['full',9,7,r]
            for a,b in [('median_ratio','median_difference_to_noise'),('min_source_median','min_source_median'),
                        ('max_source_median','max_source_median'),('median_fraction_gt2','median_fraction_records_ratio_gt2')]:
                if b in v:
                    close(q[a],v[b])
            check(str(q['pass_both'])==v['detectable'],'original criterion differs')
    source={(v['radius_m'],v['source']):v for v in source_rows if v['original_design']}
    check(len(refs['resolution_by_source.csv'])==len(source)==28,'incomplete original source table')
    for v in refs['resolution_by_source.csv']:
        q=source[int(float(v['radius_m'])),v['source_id']]
        for a,b in [('median_ratio','median_difference_to_noise'),('median_diff_rms_m_s','median_difference_rms'),
                    ('fraction_gt2','fraction_records_ratio_gt2')]:
            close(q[a],v[b])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    arg=ap.add_mutually_exclusive_group()
    arg.add_argument('--collect',action='store_true',help='refresh input archive using the original project')
    arg.add_argument('--from-traces',action='store_true',help='aggregate the per-trace table without NumPy')
    ap.add_argument('--output',type=Path,default=HERE)
    args=ap.parse_args()
    output=args.output
    output.mkdir(exist_ok=True,parents=True)
    if args.collect:
        collect(HERE.parents[1])
    if args.from_traces:
        rows=load_csv((HERE/'scale_traces.csv').read_bytes())
    else:
        rows,refs=trace_rows()
    s,t,f=summarize(rows)
    if not args.from_traces:
        verify(refs,s,t)
        print('Verified archived per-source results (28), 3 original ladders (7 each) and review (42).')
        dump_csv(output/'scale_traces.csv',rows)
    for name,arr in [('scale_by_source.csv',s),('scale_ladder.csv',t),('scale_first_pass.csv',f)]:
        dump_csv(output/name,arr)
    for row in f:
        print(row['window'],row['high_pct'],row['low_pct'],row['radius_m'],row['median_ratio'],row['median_fraction_gt2'])


if __name__=='__main__':
    main()
