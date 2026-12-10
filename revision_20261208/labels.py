"""Geometric P labels for the continuous circular inclusion specified by the generator.

All spatial arguments to fermat() are in km. Speeds are km/s. The time reference
is the source moment peak, not the start of the Ricker function or a picked onset.
The reference model is continuous. Staircase FD media and bandlimited records
are checked separately. Run this file to write per-medium labels, then --audit
to reproduce the numerical and waveform checks.
"""
from pathlib import Path
import csv
import math
import json
import argparse
import numpy as np
from math import sin, sqrt, hypot, asin, acos, atan2, pi, dist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "labels"
OLD = ROOT / "assets/synthetic/cloud_continuous"
NEW = HERE / "new_media"
WAVES = ROOT / "runs/cloud_continuous_data_20261115/waveforms"
G = json.loads((ROOT/"assets/synthetic/geometry.json").read_text(encoding="utf-8-sig"))
SX, RX = [[(row["x_m"]/1000,row["depth_m"]/1000) for row in G[key]]
          for key in ("sources","receivers")]
IDS, RID = [[i[k] for i in G[g]] for k,g in (("source_id","sources"),("receiver_id","receivers"))]
V0, PEAK, FS = 6., .75, 100.
D = np.array([[dist(a,b) for b in RX] for a in SX])


def _in_station(a,b,r,phi,k):
    # One endpoint outside, one at or inside the disk. Any interior chord
    # before the last entry can be rotated next to the terminal interior leg
    # and shortened by the triangle inequality. Thus one entry angle suffices.
    alpha = acos(r/a)
    tangent = sqrt(a*a-r*r)
    def f(t):
        ext = hypot(a-r,2*sqrt(a*r)*sin(.5*t)) if t<alpha else tangent+r*(t-alpha)
        return ext+k*hypot(r-b,2*sqrt(r*b)*sin(.5*(phi-t)))
    if b == 0 or phi == 0:
        return f(0)
    grid = np.linspace(0,phi,2049)
    values = np.where(grid<alpha, np.hypot(a-r,2*sqrt(a*r)*np.sin(.5*grid)),
                      tangent+r*(grid-alpha))+k*np.hypot(r-b,2*sqrt(r*b)*np.sin(.5*(phi-grid)))
    # Refine all sampled minima and endpoints, including the tangent transition.
    seeds = np.flatnonzero((values[1:-1]<=values[:-2])&(values[1:-1]<=values[2:]))+1
    best = min(f(0),f(phi),f(min(phi,alpha)))
    for j in [0,*seeds,len(grid)-1]:
        lo,hi = grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]
        for _ in range(62):
            left,right = (2*lo+hi)/3,(lo+2*hi)/3
            if f(left) < f(right):
                hi=right
            else:
                lo=left
        best = min(best,f((lo+hi)/2))
    return best


def _outer(a,b,r,phi,k):
    # A shortest path is either tangent-arc-tangent or has one interior chord.
    # Merging chords shortens them. For fixed contacts, chord cost is concave
    # in its angular span, and arc cost is linear, so a mixture cannot improve.
    qa,qb = r/a,r/b
    alpha,beta = acos(qa),acos(qb)
    rim = sqrt(a*a-r*r)+sqrt(b*b-r*r)+r*(phi-alpha-beta)
    # For a fixed total exterior angle the two exterior lengths are convex
    # on the visible arcs. Equal angular derivatives define u=sin(incidence).
    # A stationary chord solves F(u)=0. The sign of d(cost)/du is -sign(F).
    # F'(u)*sqrt(1-u²) increases, so F has at most one minimum.
    def F(u):
        return 2*asin(u)-asin(qa*u)-asin(qb*u)+2*acos(u/k)-phi
    def derivative_sign(u):
        return 2-sqrt(max(0.,1-u*u))*(qa/sqrt(1-(qa*u)**2)+qb/sqrt(1-(qb*u)**2)
                                           +2/sqrt(k*k-u*u))
    lo,hi = 0.,1.
    for _ in range(55):
        u=(lo+hi)/2
        if u==1 or derivative_sign(u)>0:
            hi=u
        else:
            lo=u
    turn=(lo+hi)/2
    if F(turn)>0:
        return rim
    lo,hi = 0.,turn
    for _ in range(55):
        u=(lo+hi)/2
        if F(u)>0:
            lo=u
        else:
            hi=u
    u=(lo+hi)/2
    sa,sb=asin(u)-asin(qa*u),asin(u)-asin(qb*u)
    chord = (hypot(a-r,2*sqrt(a*r)*sin(.5*sa)) + hypot(b-r,2*sqrt(b*r)*sin(.5*sb))
             +2*r*k*sin(.5*(phi-sa-sb)))
    return min(rim,chord)


def fermat(s,t,c,r,contrast):
    """First geometrical travel time, seconds, no source delay.

    Domain is a single slow disk with at least one endpoint strictly outside.
    Contrast is the positive percentage reduction from 6 km/s.
    """
    if not 0<=contrast<100 or not r>=0:
        raise ValueError("invalid radius or contrast")
    if r==0:
        return dist(s,t)/V0
    a,b=dist(s,c),dist(t,c)
    if max(a,b)<=r:
        raise ValueError("at least one endpoint must be outside the disk")
    x,z=s[0]-c[0],s[1]-c[1]
    y,w=t[0]-c[0],t[1]-c[1]
    phi=atan2(abs(x*w-y*z),x*y+z*w)
    k=1/(1-contrast/100)
    if b>a:
        a,b=b,a
    if b<=r:
        return _in_station(a,b,r,phi,k)/V0
    if phi <= acos(r/a)+acos(r/b):
        return dist(s,t)/V0
    return _outer(a,b,r,phi,k)/V0


def travel_times(item):
    center=(item.get("center_x_km",12.),item["depth_km"])
    return np.array([[fermat(s,t,center,item["radius_km"],item["vp_contrast_percent"])
                      for t in RX] for s in SX],dtype=np.float64)


def p_times(item):
    """S01..S08 by R01..R12 in simulation seconds, including the 0.75 s peak."""
    return PEAK+travel_times(item)


def media(folder):
    return json.loads((folder/"manifest.json").read_text(encoding="utf-8-sig"))["media"]


def write_labels(folder):
    OUT.mkdir(exist_ok=True)
    with np.load(WAVES/"N00.npz",allow_pickle=False) as f:
        shift=f["shift_samples"]
        assert f["source_ids"].tolist()==IDS and f["receiver_ids"].tolist()==RID
    items=media(folder)
    for item in items:
        mid=item["medium_id"]
        wavefile=(WAVES if folder==OLD else folder/"waveforms")/(mid+".npz")
        if wavefile.exists():
            with np.load(wavefile,allow_pickle=False) as f:
                assert np.array_equal(shift,f["shift_samples"])
                assert f["source_ids"].tolist()==IDS and f["receiver_ids"].tolist()==RID
        tt=travel_times(item)
        assert np.all(tt>=D/V0-1e-12) and np.all(tt<=D/(V0*(1-item["vp_contrast_percent"]/100))+1e-12)
        p=tt+PEAK
        tmp=OUT/(mid+".tmp.npz")
        np.savez(tmp, medium_id=mid, p_time_s=p, travel_time_s=tt,
                 p_samples_60=np.rint(p*FS).astype(np.int32)+shift, shift_samples=shift,
                 source_ids=IDS,receiver_ids=RID,source_peak_s=PEAK, sampling_rate_hz=FS)
        tmp.replace(OUT/(mid+".npz"))
    print(folder.name,len(items),"media",len(items)*D.size,"times",flush=True)




def boundary_check(s,t,c,r,contrast,n):
    """Independent upper bound using exhaustive boundary node pairs and edges.

    Uses a closest-point test on the actual source-receiver segment, then
    Cartesian lengths and arc edges. No Snell stationary-point code is reused.
    n intervals subdivide the smaller central angle between the two endpoints.
    """
    if not r or dist(s,t)==0:
        return dist(s,t)/V0
    x,y=np.array(s,float)-c,np.array(t,float)-c
    d=y-x
    if np.linalg.norm(x+np.clip(-x@d/(d@d),0,1)*d)>=r:
        return dist(s,t)/V0
    v=V0*(1-contrast/100)
    a,b=math.hypot(*x),math.hypot(*y)
    if b>a:
        x,y,a,b=y,x,b,a
    start,end=atan2(x[1],x[0]),atan2(y[1],y[0])
    span=(end-start+pi)%(2*pi)-pi
    theta=np.linspace(0,span,n+1)
    nodes=r*np.column_stack((np.cos(start+theta),np.sin(start+theta)))
    def outside(w,rad,da):
        visible=nodes@w>=r*r
        return np.where(visible,np.linalg.norm(nodes-w,axis=1),
                        sqrt(rad*rad-r*r)+r*(da-acos(r/rad)))/V0
    left=outside(x,a,abs(theta))
    if b<=r:
        return float(np.min(left+np.linalg.norm(nodes-y,axis=1)/v))
    right=outside(y,b,abs(span-theta))
    # Chord/arc expense depends only on node separation, so a Toeplitz view
    # is sufficient to evaluate every pair, including a shared contact.
    edge=np.minimum(np.linalg.norm(nodes-nodes[0],axis=1)/v,r*np.abs(theta)/V0)
    pair=np.lib.stride_tricks.sliding_window_view(np.r_[edge[:0:-1],edge],n+1)[:,::-1]
    return float(np.min(left[:,None]+pair+right[None,:]))


def onset(window):
    """Linearly interpolated first 5%-of-vector-peak crossing in clean P window."""
    amp=np.linalg.norm(window,axis=-2)
    cutoff=.05*amp.max(axis=-1)
    i=(amp>=cutoff[...,None]).argmax(-1)
    if np.any(i==0):
        raise ValueError("onset window starts too late or trace is zero")
    def take(j):
        return np.take_along_axis(amp,j[...,None],axis=-1)[...,0]
    return i-1+(cutoff-take(i-1))/(take(i)-take(i-1))


def lags(ref,y):
    """Subsample two-component normalized cross-correlation in a common window.

    Input contains [-0.8,0.8] s around the rounded background reference label.
    Correlate the central [-0.4,+0.4] s with shifts from -0.15 to +0.25 s.
    """
    x=ref[...,40:121]
    norm=np.linalg.norm(x,axis=(-2,-1))
    corr=[]
    for shift in range(-15,26):
        z=y[...,40+shift:121+shift]
        num=np.sum(x*z,axis=(-2,-1))
        den=norm*np.linalg.norm(z,axis=(-2,-1))
        corr.append(np.divide(num,den,out=np.zeros_like(num),where=den>0))
    corr=np.stack(corr,axis=-1)
    idx=corr.argmax(-1)
    j=idx.clip(1,39)
    p,q,r=[np.take_along_axis(corr,(j+o)[...,None],axis=-1)[...,0] for o in (-1,0,1)]
    frac=np.divide((p-r)/2,p-2*q+r,out=np.zeros_like(q),where=(q>p)&(q>r))
    return idx-15+np.where((idx==0)|(idx==40),0,frac)


def wave_window(path):
    with np.load(path,allow_pickle=False) as f:
        origin=f["shift_samples"]+np.rint(FS*(D/V0+PEAK)).astype(int)
        idx=origin[:,:,None,None]+np.arange(-80,81)
        w=np.take_along_axis(f["waveforms_enz60_clean"][:,:,1:],idx,axis=-1)
        return w.astype(float)


def summary(x):
    x=np.asarray(x,float).ravel()
    return dict(n=int(x.size),n_over_5ms=int((abs(x)>5).sum()),
                n_over_10ms=int((abs(x)>10).sum()),mean=float(x.mean()),
                median=float(np.median(x)),median_abs=float(np.median(abs(x))),
                p90_abs=float(np.percentile(abs(x),90)),p95_abs=float(np.percentile(abs(x),95)),
                max_abs=float(abs(x).max()),min=float(x.min()),max=float(x.max()))


def table(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare_pair(low_id,high_id,p_low,p_high):
    """Compare at fixed geometry in continuous seconds and at nearest sample."""
    diff_ms=1000*(p_high-p_low)
    assert np.min(diff_ms)>=-1e-7
    diff_samples=np.rint(FS*p_high)-np.rint(FS*p_low)
    return dict(low_id=low_id,high_id=high_id,n_paths=int(diff_ms.size),
                n_different_times=int((diff_ms>1e-7).sum()),
                n_different_samples=int((diff_samples!=0).sum()),
                n_at_least_10ms=int((diff_ms>=10).sum()),max_delay_ms=float(diff_ms.max()))


def matched_contrasts(by_id,cohort):
    pairs=[]
    agg={}
    for a,b in [(0,1),(1,2),(0,2)]:
        prev=len(pairs)
        for mid in sorted(by_id):
            if mid.startswith("N") or not mid.endswith(str(a)):
                continue
            other=mid[:-1]+str(b)
            pairs.append(compare_pair(mid,other,by_id[mid],by_id[other]))
        sub=pairs[prev:]
        assert len(sub)==24
        agg[f"{(2,5,9)[a]}_to_{(2,5,9)[b]}_pct"]=dict(
            n_groups=len(sub),n_identical_sample_groups=sum(not p["n_different_samples"] for p in sub),
            **{key:sum(p[key] for p in sub) for key in ("n_paths","n_different_times","n_different_samples",
                                                         "n_at_least_10ms")})
    table(cohort+"_contrast_pairs.csv",pairs)
    return agg


def audit(folder):
    cohort="original" if folder==OLD else "shifted"
    source_dir=WAVES if folder==OLD else NEW/"waveforms"
    items=media(folder)
    base=D/V0
    ref=wave_window(WAVES/"N00.npz")
    # Use a fixed [-.60,+.45] s window for onset, away from S and the coda.
    first=onset(ref[...,20:126])+20
    ref_bias=(first-80+np.rint(FS*(base+PEAK))-FS*(base+PEAK))*1000/FS
    metrics=dict(time_reference="geometric travel time plus 0.75 s Ricker moment peak",
                 scope="continuous disk, not a claim of exact finite-frequency onset",
                 unit="ms",cohort=cohort,n_media=len(items),
                 background_onset_minus_peak_reference=summary(ref_bias))
    rows,paths,by_id=[],[],{}
    for m in items:
        mid=m["medium_id"]
        radius=m["radius_km"]
        ctr=(m["center_x_km"],m["depth_km"])
        contrast=m["vp_contrast_percent"]
        with np.load(folder/m["path"]) as mat:
            vs=mat["vp_m_s"]
            mask=((mat["x_m"][None,:].astype(float)-1000*(ctr[0] or 0))**2+
                  (mat["depth_m"][:,None].astype(float)-1000*(ctr[1] or 0))**2<=(radius*1000)**2)
            assert np.array_equal(vs,np.where(mask,6000*(1-contrast/100),6000).astype(np.float32))
            assert np.array_equal(mask,mat["low_velocity_mask"])
        with np.load(OUT/(mid+".npz")) as f:
            tt=f["travel_time_s"]
            assert np.allclose(tt,travel_times(m),rtol=0,atol=1e-13)
            quant=1000*((f["p_samples_60"]-f["shift_samples"])/FS-f["p_time_s"])
        by_id[mid]=tt+PEAK
        paths.append(dict(medium_id=mid,distance_sum_km=D[2].sum(),time_sum_s=tt[2].sum(),
                          path_speed_km_s=D[2].sum()/tt[2].sum(),vmin_km_s=V0*(1-contrast/100),
                          vmax_km_s=V0))
        ext=source_dir/(mid+".npz")
        wav=wave_window(ext)
        obs=(onset(wav[...,20:126])+20-first)*1000/FS
        lag=lags(ref,wav)*1000/FS
        if folder==OLD:
            with np.load(ext) as f:
                old_time=f["diagnostic_p_samples_60"]/FS-PEAK
                prior=(old_time-base)*1000
                paths[-1].update(old_path_speed_km_s=D[2].sum()/old_time[2].sum())
        # The cell-centre staircase lies between the two concentric disks
        # with radius R ± h/sqrt(2). Monotonicity bounds its eikonal time.
        ras={}
        for h in (100,50,25):
            dr=h/1000/sqrt(2) if radius else 0
            a,b=[travel_times(dict(m,radius_km=radius+sign*dr)) for sign in (-1,1)]
            assert np.all(a<=tt+1e-12) and np.all(tt<=b+1e-12)
            ras[h]=1000*np.maximum(tt-a,b-tt)
        near=1000*(travel_times(dict(m,vp_contrast_percent=1e-6))-base)
        zero=1000*(travel_times(dict(m,vp_contrast_percent=0))-base)
        for i,s in enumerate(SX):
            for j,t in enumerate(RX):
                delta=(tt[i,j]-base[i,j])*1000
                checks={f"boundary_{n}_minus_ref_ms":1000*(boundary_check(s,t,ctr,radius,contrast,n)-tt[i,j])
                        for n in (32,128,512)}
                row=dict(medium_id=mid,source_id=IDS[i],receiver_id=RID[j],
                         azimuth_from_up_deg=math.degrees(atan2(t[0]-s[0],s[1]-t[1])),
                         inside_receiver=int(radius>0 and dist(t,ctr)<radius),
                         travel_time_s=tt[i,j],p_time_s=tt[i,j]+PEAK,
                         delay_ms=delta,rounding_ms=quant[i,j],zero_ms=zero[i,j],near_zero_ms=near[i,j],
                         **checks,**{f"raster_bound_{h}_ms":ras[h][i,j] for h in ras})
                if folder==OLD:
                    row.update(prior_delay_ms=prior[i,j],prior_minus_ref_ms=prior[i,j]-delta)
                row.update(onset_delay_ms=obs[i,j],
                           onset_residual_ms=obs[i,j]-delta,
                           corr_delay_ms=lag[i,j],
                           corr_residual_ms=lag[i,j]-delta)
                rows.append(row)
    table(cohort+"_traces.csv",rows)
    table(cohort+"_s03_paths.csv",paths)
    metrics["contrast_pairs"]=matched_contrasts(by_id,cohort)
    metrics["n_waveform_rows"]=len(rows)
    metrics["n_correlation_search_limits"]=int(sum(v["corr_delay_ms"] in (-150.,250.) for v in rows))
    metrics["n_positive_delays"]=int(sum(v["delay_ms"]>1e-7 for v in rows))
    metrics["diagnostic_settings"]=dict(
        near_zero_contrast_percent=1e-6,travel_time_equality_tolerance_ms=1e-7,
        direction="signed angle to upward vertical, north positive",
        waveform="clean orthogonal N,Z components. Windows centred on rounded homogeneous P reference.",
        onset="first linearly interpolated 5% vector-amplitude crossing in [-0.60,+0.45] s",
        corr="normalized N,Z correlation in [-0.40,+0.40] s, [-0.15,+0.25] s lags, parabolic refinement",
        residual="delay relative to N00 at same source/receiver minus geometrical delay",
        raster="max absolute deviation envelope from two continuous disks R +/- h/sqrt(2); no FD convergence claim",
        boundary="exhaustive boundary contact pairs, minor central angle discretized in n intervals")
    anomalous=[v for v in rows if not v["medium_id"].startswith("N")]
    for label,rr in [("all",rows),("anomaly",anomalous),
                     ("affected",[v for v in rows if v["delay_ms"]>1e-7]),
                     ("inside",[v for v in rows if v["inside_receiver"]]),
                     ("C000",[v for v in rows if v["medium_id"]=="C000"]),
                     ("C002",[v for v in rows if v["medium_id"]=="C002"])]:
        if rr:
            metrics[label]={k:summary([v[k] for v in rr])
                            for k in rr[0] if k.endswith("_ms")}
    directions=[]
    for low in range(-75,75,15):
        subset=[r for r in anomalous if low<=r["azimuth_from_up_deg"]<low+15]
        for key in ("near_zero_ms","zero_ms","boundary_512_minus_ref_ms","prior_minus_ref_ms",
                    "corr_residual_ms","onset_residual_ms"):
            values=[r[key] for r in subset if key in r]
            if values:
                directions.append(dict(low_deg=low,high_deg=low+15,metric=key,**summary(values)))
    table(cohort+"_directions.csv",directions)
    tmp=OUT/(cohort+"_audit.tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(metrics,f,ensure_ascii=False,indent=2,allow_nan=False)
    for k in ("zero_ms","near_zero_ms","rounding_ms","boundary_512_minus_ref_ms"):
        print(cohort,k,metrics["all"][k],flush=True)
    assert metrics["all"]["zero_ms"]["max_abs"]<1e-7
    assert metrics["all"]["near_zero_ms"]["max_abs"]<1e-4
    assert metrics["all"]["rounding_ms"]["max_abs"]<=5+1e-10
    assert metrics["all"]["boundary_512_minus_ref_ms"]["min"]>=-1e-7
    assert metrics["all"]["boundary_512_minus_ref_ms"]["max_abs"]<.1
    tmp.replace(OUT/(cohort+"_audit.json"))
    return metrics


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--cohort",choices=["both","original","shifted"],default="both")
    args=parser.parse_args()
    for folder in (OLD,NEW):
        if folder==NEW and args.cohort=="original" or folder==OLD and args.cohort=="shifted":
            continue
        if folder==NEW and args.cohort=="both" and not (NEW/"manifest.json").exists():
            continue
        write_labels(folder)
        if args.audit:
            audit(folder)
