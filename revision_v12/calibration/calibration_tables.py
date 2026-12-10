"""Descriptive summary tables and plot-source arrays; imported by run_calibration."""
import csv
from pathlib import Path
import numpy as np

def tables(here, ids, ph, power, ref_t, qa):
    from run_calibration import ARCHIVE, SX, RX, BANDS, CLOCKS, RULES, write_csv
    from labels import summary
    pairstats, mirrors, residuals, bands, effects, labels = [], [], [], [], [], []
    for prefix,sl in (("C",slice(0,72)),("X",slice(72,144))):
        t=ph["p_time_s"][sl].reshape(6,4,3,8,12)
        mirror=t[:,:,:,::2]-t[:,:,:,1::2][:,:,:,::-1,::-1]
        for clock in CLOCKS:
            ix=ph["reference_index_"+clock][sl].reshape(t.shape)
            same=ix[:,:,:,::2]==ix[:,:,:,1::2][:,:,:,::-1,::-1]
            mirrors.append(dict(cohort=prefix,clock=clock,n_pairs=mirror.size,
                same_time_within_1ns=int((abs(mirror)<1e-9).sum()),same_sample=int(same.sum()),
                max_abs_time_difference_ms=float(1000*np.abs(mirror).max())))
            old_ix=ph["reference_index_array"][sl]
            curr_ix=ph["reference_index_"+clock][sl]
            geom=ph["geom_delay_ms"][sl]
            s=ph["s_time_s"][sl]
            labels.append(dict(cohort=prefix,clock=clock,n_paths=geom.size,changed_one_sample=int((curr_ix!=old_ix).sum()),
                P_ref_min_s=float(t.min()),P_ref_max_s=float(t.max()),S_minus_P_min_s=float((s-t.reshape(s.shape)).min()),
                S_minus_P_max_s=float((s-t.reshape(s.shape)).max()),
                max_abs_quantization_ms=float(np.abs(ph["quantization_ms_"+clock][sl]).max()),
                shape_reaches_800=int((curr_ix+600>=800).sum()),shape_reaches_noise_only_1000=int((curr_ix+600>=1000).sum()),
                post_350_contains_attenuated_sample=int((curr_ix+399>800).sum()),post_Welch_256_contains_attenuated_sample=int((curr_ix+305>800).sum()),
                pure_S_plus_500ms_reaches_fade=int((s+.5>=8-.0025).sum())))
            for a,b in ((0,1),(1,2),(0,2)):
                for i in range(6):
                    for j in range(4):
                        n=ix[i,j,b]-ix[i,j,a]
                        td=(t[i,j,b]-t[i,j,a])*1000
                        assert n.min()>=0 and td.min()>=-1e-7
                        pairstats.append(dict(cohort=prefix,clock=clock,
                            low_medium=f"{prefix}{i}{j}{a}",high_medium=f"{prefix}{i}{j}{b}",
                            radius_km=(.4,.6,.9,1.2,1.8,2.6)[i],depth_km=(3,5,7,9)[j],
                            low_contrast_pct=(2,5,9)[a],high_contrast_pct=(2,5,9)[b],
                            equal_absolute_simulation_indices=int((n==0).sum()),equal_A_indices=int((n[::2]==0).sum()),
                            equal_B_indices=int((n[1::2]==0).sum()),all_96_same_index=int((n==0).all()),
                            continuous_delay_positive=int((td>1e-7).sum()),max_continuous_delay_ms=float(td.max())))
            for gp,select in (("all",np.ones(geom.shape,bool)),("zero",geom<=1e-7),("nonzero",geom>1e-7)):
                for typ in ("onset","corr"):
                    diff=ph[typ+"_delay_ms_"+clock][sl]-geom
                    residuals.append(dict(cohort=prefix,clock=clock,group=gp,method=typ,**summary(diff[select])))
        for q,clock in enumerate(CLOCKS):
            for w,window in enumerate(("P","post")):
                for r,rule in enumerate(RULES):
                    for b,(lo,hi) in enumerate(BANDS):
                        c,n,m=np.moveaxis(power[sl,:,:,q,:,w,r,b],3,0)
                        assert np.all(c>0) and np.all(n>0) and np.all(m>0)
                        ratio=n/c
                        bands.append(dict(cohort=prefix,clock=clock,window=window,integration=rule,
                          band_low_hz=lo,band_high_hz=hi,n_paths=c.size,
                          n_noise_gt_clean=int((n>c).sum()),median_pathwise_noise_over_clean=float(np.median(ratio)),
                          p05_pathwise_noise_over_clean=float(np.quantile(ratio,.05)),p95_pathwise_noise_over_clean=float(np.quantile(ratio,.95)),
                          median_clean_power=float(np.median(c)),median_noise_power=float(np.median(n)),median_observed_power=float(np.median(m))))
    write_csv("window_clock_counts.csv",labels)
    write_csv("matched_labels.csv",pairstats)
    write_csv("mirror_geometry.csv",mirrors)
    write_csv("onset_corr_residuals.csv",residuals)
    write_csv("band_noise_signal.csv",bands)
    fig=[]
    with (ARCHIVE/"labels/example_S03_R09.csv").open(encoding="utf-8-sig",newline="") as file:
        for r in csv.DictReader(file):
            n=len(fig)
            p=float(r["P_5"])
            assert p==float(r["P_9"])
            s=.75+(p-.75)*6000/3464
            phys=n/100-.0025
            fig.append(dict(sample=n,time_array_s=n/100,time_velocity_s=phys,relative_P_velocity_s=phys-p,
                P_s=p,S_s=s,N00_P_s=float(r["P_N"]),C321_Z_mm_s=float(r["C321_mm_s"]),
                C322_Z_mm_s=float(r["C322_mm_s"]),C322_minus_C321_Z_mm_s=float(r["residual_mm_s"])))
    write_csv("figure3_trace.csv",fig)
    peak=max(fig,key=lambda v:abs(v["C322_minus_C321_Z_mm_s"]))
    qa["figure3"]={**peak,"peak_minus_S_ms":1000*(peak["time_velocity_s"]-peak["S_s"])}
    # Shortest external tangent/arc/tangent candidate in the vertical section.
    sxy=np.array(SX[2])
    rxy=np.array(RX[8])
    center=np.array([12.,7.])
    radius=1.2
    dist=np.linalg.norm([sxy-center,rxy-center],axis=1)
    theta=np.arctan2([sxy[1]-center[1],rxy[1]-center[1]],[sxy[0]-center[0],rxy[0]-center[0]])
    sweep=(theta[1]-theta[0]+np.pi)%(2*np.pi)-np.pi
    sign=np.sign(sweep)
    first=theta[0]+sign*np.arccos(radius/dist[0])
    last=theta[0]+sweep-sign*np.arccos(radius/dist[1])
    extent=(last-first)*sign
    assert extent>0
    ray_length=np.sqrt(dist**2-radius**2).sum()+extent*radius
    np.testing.assert_allclose(ray_length/6+.75,peak["P_s"],rtol=0,atol=1e-13)
    angles=np.linspace(first,last,65)
    contact=center+radius*np.column_stack([np.cos(angles),np.sin(angles)])
    path=np.vstack([sxy,contact,rxy])
    write_csv("figure3_geometric_path.csv",[dict(point=j,x_km=v[0],depth_km=v[1],
        kind="source" if j==0 else "receiver" if j==len(path)-1 else "disk_boundary") for j,v in enumerate(path)])
    qa["figure3"]["geometric_path_length_km"]=float(ray_length)
    qa["figure3"]["tangent_arc_tangent_time_s_excluding_source"]=float(ray_length/6)

