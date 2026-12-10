"""Construct prospectively selected paired observations without fitting a network."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.signal import periodogram
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'revision_20261208'), str(HERE.parent/'calibration')]
import adapt
from calibrated_wave_features import reference_samples, summarize, band_power

ARM = ('host','s','adj','wrong','fixed_s','fixed_adj','self')
DATA = HERE/'data'
FIT = HERE/'fits'
FORMS = ('s','adj','wrong')
AIDX = np.arange(96).reshape(8,12)[::2].ravel()
BIDX = np.arange(96).reshape(8,12)[1::2].ravel()
TAPER = np.ones(41)
TAPER[:6] = .5*(1-np.cos(np.pi*np.arange(6)/5))
TAPER[-6:] = TAPER[:6][::-1]
TAPER = TAPER.astype('f4')
K = np.arange(-20,21)

def write(path,rows):
    if not rows:
        raise ValueError(path)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def select(t):
    p=reference_samples(t,np.zeros_like(t,dtype='i4'))
    ok = p[0,::2]==p[1,::2]
    chosen=[]
    for a,allowed in enumerate(ok):
        possible=list(np.flatnonzero(allowed))
        for anchor in [3,8]:
            if not possible:
                break
            j=min(possible,key=lambda r:(abs(r-anchor),r))
            chosen.append(12*a+j)
            possible.remove(j)
    return ok,np.array(chosen)

def wrong_donors(chosen):
    # Enumerate source cyclically, preserving within-source slot where available.
    result=[]
    for i in chosen:
        group=i//12
        slot=list(chosen[chosen//12==group]).index(i)
        for q in range(1,4):
            alt=chosen[chosen//12==(group+q)%4]
            if len(alt):
                result.append(alt[slot%len(alt)])
                break
        else:
            raise ValueError('No out-of-source mismatch is available')
    return np.array(result)

def raw_hybrid(d,host,arm):
    x=d['raw'][host,AIDX].copy()
    if arm=='host':
        return x
    if arm=='self':
        for i,c in zip(d['chosen'],d['centers'],strict=True):
            q=x[i,:,c-20:c+21]
            q+=TAPER*(q-q)
        return x
    form=arm.removeprefix('fixed_')
    for i,c,delta in zip(d['chosen'],d['centers']-(60 if form=='adj' else 0),
                         d['deltas'][host,FORMS.index(form)],strict=True):
        x[i,:,c-20:c+21]+=delta
    return x

def geom(r,z):
    rows=[]
    sel_rows=[]
    mids=[f'X{r}{z}{c}' for c in [1,2]]
    obs=[adapt.inputs(mid) for mid in mids]
    times=np.array([v[2] for v in obs])
    ok,chosen=select(times)
    donors=wrong_donors(chosen)
    bypath={i:j for j,i in enumerate(chosen)}
    for i in range(48):
        sel_rows.append(dict(geometry=f'X{r}{z}',radius_index=r,depth_index=z,source_idx=2*(i//12)+1,
            receiver_idx=i%12+1,equal_label=int(ok.ravel()[i]),selected=int(i in chosen)))
    for rep in range(2):
        key=f'X{r}{z}|paired-v12|noise{rep}'
        rendered=[adapt.windows(raw,shift,t+.0025,adapt.reference()[0],key,10.) for raw,shift,t,_,_ in obs]
        for item in ['noise','offsets']:
            np.testing.assert_array_equal(rendered[0][item],rendered[1][item])
        picks=np.array([v['picks'].ravel() for v in rendered])
        for j in range(2):
            np.testing.assert_array_equal(picks[j],reference_samples(times[j],rendered[j]['offsets']).ravel())
        np.testing.assert_array_equal(picks[0,AIDX[chosen]],picks[1,AIDX[chosen]])
        raw=np.array([v['waves'].reshape(96,3,6000) for v in rendered])
        offs=rendered[0]['offsets'].ravel()
        s=(.75+(times.mean(0)-.75)*6000/3464).ravel()
        ctr=reference_samples(s,offs)[AIDX[chosen]]
        assert np.all(ctr-80>picks[0,AIDX[chosen]]+10) and np.all(ctr+20<offs[AIDX[chosen]]+800)
        delta=np.empty((2,3,len(chosen),3,41),'f4')
        for j in range(2):
            for f in [0,1]:
                tcenter=ctr-(60 if f==1 else 0)
                for k,(i,c) in enumerate(zip(chosen,tcenter,strict=True)):
                    path=AIDX[i]
                    win=slice(c-20,c+21)
                    delta[j,f,k]=(raw[1-j,path,:,win]-raw[j,path,:,win])*TAPER
            for k,d in enumerate(donors):
                mismatch=delta[j,0,bypath[d]]
                v=np.linalg.norm(mismatch.astype(float))
                scale=np.linalg.norm(delta[j,0,k].astype(float))/v if v>0 else 0.
                delta[j,2,k]=mismatch*scale
        d=dict(raw=raw,picks=picks,offsets=offs,chosen=chosen,donors=donors,centers=ctr,deltas=delta,
               wave_hash=np.array([v[3] for v in obs]),label_hash=np.array([v[4] for v in obs]))
        xa=np.empty((2,4,2417))
        for host in range(2):
            np.testing.assert_array_equal(raw_hybrid(d,host,'self'),raw[host,AIDX])
            for f,form in enumerate(('host',*FORMS)):
                wave=raw_hybrid(d,host,form)
                xa[host,f]=summarize(wave,picks[host,AIDX])
        assert np.isfinite(xa).all()
        d['xa']=xa
        out=DATA/f'X{r}{z}_{rep}.npz'
        # Raw arrays are stored losslessly; deflation is wasteful for shared white noise.
        with out.with_suffix('.tmp').open('wb') as h:
            np.savez(h,**d)
        out.with_suffix('.tmp').replace(out)
    return sel_rows

def audit(row,host,alt,centers,picks,chosen):
    result=[]
    for k,(i,c) in enumerate(zip(chosen,centers,strict=True)):
        diff=(alt[i]-host[i]).astype(float)
        p=picks[i]
        inside=diff[:,c-20:c+21]
        energy=float(np.linalg.norm(inside))
        outer=float(np.sqrt(np.sum(diff[:,:c-20]**2)+np.sum(diff[:,c+21:]**2)))
        freq,psd=periodogram(inside,100.,window='boxcar',detrend=False,nfft=512,axis=-1)
        noise=adapt.reference()[0].ravel()[AIDX[i]]
        result.append(dict(**row,source=2*(i//12)+1,receiver=i%12+1,center=int(c),reference_P=int(p),
            path_noise_rms=float(noise),in_l2=energy,out_l2=outer,out_l2_fraction=outer/max(np.hypot(outer,energy),1e-30),
            p_diff_rms=float(np.sqrt((diff[:,p-20:p+50]**2).mean())),
            seam_delta=float(abs(inside[:,[0,-1]]).max()),seam_gradient=float(abs(np.diff(inside[:,[0,1,-2,-1]],axis=-1)[:,[0,2]]).max()),
            **{f'band_{lo}_{hi}':float(band_power(freq,psd.sum(0),lo,hi)) for lo,hi in [(1,3),(3,8),(8,15)]}))
    return result

if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    allrows=[]
    for r,z in np.ndindex(6,4):
        allrows+=geom(r,z)
        print(f'X{r}{z}',flush=True)
    write(HERE/'selection.csv',allrows)
    status=dict(count=len(list(DATA.glob('X*.npz'))),selected=sum(v['selected'] for v in allrows),
                source_hash=adapt.sha256_file(__file__),protocol_sha256=adapt.sha256_file(HERE/'protocol.md'),
                supplement_sha256=adapt.sha256_file(HERE/'protocol_addendum.md'))
    adapt.atomic_json(DATA/'complete.json',status)
