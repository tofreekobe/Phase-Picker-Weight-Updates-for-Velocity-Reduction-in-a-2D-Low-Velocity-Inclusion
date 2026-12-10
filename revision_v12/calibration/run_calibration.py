"""Reproduce the original and calibrated A/B controls using archived clean waveforms.

Run with the archived revision_20261208/.runtime/python.exe. All standardized
kernel columns are fitted on the 72 centered media. No picker is trained here.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import scipy
from scipy.signal import welch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "revision_20261208"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ARCHIVE))
from calibrated_wave_features import (BANDS, attributes, band_power, centered_window,
                                     normalized, reference_samples)
from labels import D, SX, RX, onset, lags, summary

FS = 100.
IDS = [f"{prefix}{i}{j}{k}" for prefix in "CX" for i in range(6) for j in range(4) for k in range(3)]
CLOCKS = ("array", "velocity")
RULES = ("grid", "edges")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, value):
    path = HERE/name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def save(name, **arrays):
    path = HERE/name
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def write_csv(name, rows):
    path = HERE/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read(mid):
    wave_dir = ARCHIVE/"new_media/waveforms" if mid.startswith("X") else ROOT/"runs/cloud_continuous_data_20261115/waveforms"
    wave = wave_dir/f"{mid}.npz"
    lab = ARCHIVE/"labels"/f"{mid}.npz"
    digest = sha(wave)
    assert digest == json.loads(wave.with_suffix(".json").read_text(encoding="utf-8-sig"))["sha256"]
    with np.load(wave) as z, np.load(lab) as t:
        for item in (z,t):
            assert item["source_ids"].tolist() == [f"S{i:02d}" for i in range(1,9)]
            assert item["receiver_ids"].tolist() == [f"R{i:02d}" for i in range(1,13)]
        shift = z["shift_samples"]
        p = t["p_time_s"]
        np.testing.assert_array_equal(shift,t["shift_samples"])
        np.testing.assert_array_equal(reference_samples(p,shift,"array"), t["p_samples_60"])
        np.testing.assert_array_equal(t["travel_time_s"]+.75,p)
        return z["waveforms_enz60_clean"], shift, p, digest, sha(lab)


def rng(key):
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
    return np.random.default_rng(seed)


def observations(raw, shift, scale, mid):
    clean = np.zeros((8,12,3,3001), dtype=np.float32)
    noise = np.empty_like(clean)
    offsets = np.empty((8,12), int)
    taper = .5*(1+np.cos(np.pi*np.arange(200)/200))
    for i,j in np.ndindex(8,12):
        key = f"20261208|{mid}|S{i+1:02d}|R{j+1:02d}"
        start = int(rng("offset|"+key).integers(500,1701))
        offsets[i,j] = start
        noise[i,j] = (rng("noise|"+key).standard_normal((3,6000),dtype=np.float32)*np.float32(scale[i,j]))[:,:3001]
        begin = shift[i,j]
        signal = clean[i,j,:,start:start+1000]
        signal[:] = raw[i,j,:,begin:begin+1000]
        signal[:,800:] *= taper
    return clean, noise, offsets


def clean_window(raw, orig, uniform_time, clock):
    n = reference_samples(uniform_time, orig, clock)
    return np.take_along_axis(raw[:,:,1:], n[:,:,None,None]+np.arange(-80,81), axis=-1).astype(float)


def powers(w, picks):
    rows = []
    for lo,hi in ((-20,50),(50,400)):
        a = centered_window(w,picks,lo,hi)
        n = a.shape[-1]
        f,y = welch(a,fs=FS,window="hann",nperseg=min(256,n),noverlap=min(128,n//2),detrend="constant",axis=-1)
        density = y.sum(axis=1)
        rows.append(np.stack([np.stack([band_power(f,density,x,z,rule) for x,z in BANDS],axis=-1)
                                     for rule in RULES],axis=-2))
    return np.stack(rows,axis=1).reshape(8,12,2,2,3)


def gram(x):
    out = np.zeros((len(x),72),dtype=float)
    for i in range(0,x.shape[1],2048):
        block = x[:,i:i+2048]
        sd = block[:72].std(0)
        z = (block-block[:72].mean(0))/np.where(sd>1e-13,sd,1.)
        out += z @ z[:72].T
    return out


def main():
    raw, shift, ref_t, wh0, lh0 = read("N00")
    np.testing.assert_allclose(ref_t,.75+D/6.,rtol=0,atol=1e-14)
    k0 = reference_samples(ref_t,shift,"array")
    win = np.take_along_axis(raw,k0[:,:,None,None]+np.arange(-20,20),axis=-1)
    scale = .05*np.sqrt((win.astype(float)**2).mean((2,3)))
    refs = {clock:clean_window(raw,shift,ref_t,clock) for clock in CLOCKS}
    ref_onsets = {clock:onset(w[...,20:126])+20 for clock,w in refs.items()}
    uniform = []
    for n in range(1000):
        uniform.append(dict(sample=n,time_array_s=n/FS,time_velocity_s=n/FS-.0025,
            moment_Ricker_unit=(1-2*(np.pi*2*(n/FS-.75))**2)*np.exp(-(np.pi*2*(n/FS-.75))**2),
            N00_S03_R09_N_m_s=float(raw[2,8,1,shift[2,8]+n]),N00_S03_R09_Z_m_s=float(raw[2,8,2,shift[2,8]+n]),
            reference_P_s=ref_t[2,8],reference_S_s=.75+(ref_t[2,8]-.75)*6000/3464))
    write_csv("uniform_trace.csv", uniform)
    qa = {"noise_scale_sha256_float64_C_bytes":hashlib.sha256(scale.tobytes()).hexdigest(),
          "N00_waveform_sha256":wh0,"N00_labels_sha256":lh0,
          "N00_onset_minus_Ppeak_ms":{},"flat_PSD":{},"input_sha256":{},"archive_max_abs":{}}
    for clock in CLOCKS:
        origin = reference_samples(ref_t,0,clock)
        physical = (origin+ref_onsets[clock]-80)/FS-(.0025 if clock=="velocity" else 0)
        qa["N00_onset_minus_Ppeak_ms"][clock] = summary(1000*(physical-ref_t))
    for size in (70,256):
        f = np.fft.rfftfreq(size,.01)
        qa["flat_PSD"][str(size)] = {rule:[float(band_power(f,np.ones_like(f),x,z,rule)) for x,z in BANDS] for rule in RULES}
        np.testing.assert_allclose(qa["flat_PSD"][str(size)]["edges"],[2,5,7],rtol=0,atol=1e-14)
    def check(name,x,y,tol):
        np.testing.assert_allclose(x,y,rtol=0,atol=tol,err_msg=name)
        qa["archive_max_abs"][name] = max(qa["archive_max_abs"].get(name,0),float(np.max(np.abs(x-y))))
    features, physical, kernels, record = {}, {}, {}, {}
    rows=[]; archive_onset={}; archive_corr={}
    for cname in ("original","shifted"):
        with (ARCHIVE/"labels"/f"{cname}_traces.csv").open(encoding="utf-8-sig",newline="") as file:
            for r in csv.DictReader(file):
                key=(r["medium_id"],r["source_id"],r["receiver_id"])
                archive_onset[key]=float(r["onset_delay_ms"])
                archive_corr[key]=float(r["corr_delay_ms"])
    spectra=np.empty((144,8,12,2,3,2,2,3),dtype=float)
    # Keep all path identities for the ordered control. Mmaps are discarded after the Gram is made.
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        for clock in CLOCKS:
            record[clock]=np.memmap(Path(temp)/(clock+".dat"),"float64",mode="w+",shape=(144,48*3*801))
        for im,mid in enumerate(IDS):
            raw,shift,t,wh,lh=read(mid)
            qa["input_sha256"][mid]=dict(wave=wh,label=lh)
            clean,noise,offset=observations(raw,shift,scale,mid)
            w=clean+noise
            geom=(t-ref_t)*1000
            s=.75+(t-.75)*6000/3464
            obs={"p_time_s":t,"s_time_s":s,"offsets":offset,"geom_delay_ms":geom}
            frow={}
            for q,clock in enumerate(CLOCKS):
                p=reference_samples(t,offset,clock)
                index=p-offset
                obs["reference_index_"+clock]=index
                obs["quantization_ms_"+clock]=1000*(index/FS-(.0025 if clock=="velocity" else 0)-t)
                assert np.max(np.abs(obs["quantization_ms_"+clock]))<=5+1e-10
                cw=clean_window(raw,shift,ref_t,clock)
                obs["onset_delay_ms_"+clock]=(onset(cw[...,20:126])+20-ref_onsets[clock])*10
                obs["corr_delay_ms_"+clock]=lags(refs[clock],cw)*10
                f=attributes(w,p,RULES)
                normalized_w=normalized(w,p).reshape(8,12,3,801)
                record[clock][im]=normalized_w[::2].ravel()
                for side,sel in (("A",slice(None,None,2)),("B",slice(1,None,2))):
                    namesuf=side+"_"+clock
                    frow["Tpick_"+namesuf]=(index[sel]/FS-(.0025 if clock=="velocity" else 0)).ravel()
                    frow["Tindex_"+namesuf]=(index[sel]/FS).ravel()
                    for rule in RULES:
                        feat=f[rule].reshape(8,12,14)[sel].reshape(-1,14)
                        key=namesuf+"_"+rule
                        frow["X_"+key]=np.r_[np.nanmedian(feat,axis=0),normalized_w[sel].mean((0,1)).ravel()]
                        if side=="A":
                            frow["ordered_"+key]=np.r_[feat.ravel(),frow["Tpick_"+namesuf]]
                for part,inp in enumerate((clean,noise,w)):
                    spectra[im,:,:,q,part]=powers(inp,p)
                for mode,rule in enumerate(RULES):
                    recovered=np.log10(np.maximum(spectra[im,:,:,q,2,:,mode,:],1e-30)).reshape(96,6)
                    check("noisy_band_columns_vs_reextracted",recovered,f[rule][:,4:10],1e-12)
            change=obs["reference_index_velocity"]-obs["reference_index_array"]
            assert np.isin(change,[0,1]).all()
            U=normalized(w,offset+200).reshape(8,12,3,801)
            for side,sel in (("A",slice(None,None,2)),("B",slice(1,None,2))):
                frow["T_"+side]=t[sel].ravel()
                frow["U_"+side]=U[sel].mean((0,1)).ravel()
            with np.load(ARCHIVE/"adapt/eqtransformer"/(mid+".npz")) as z:
                check("offsets",offset,z["offsets"],0)
                check("noise_scale",scale,z["noise_scale"],0)
                for side in "AB":
                    for key,old in (("X_"+side+"_array_grid","X_"+side),("T_"+side,"T_"+side),("U_"+side,"U_"+side),("Tpick_"+side+"_array","Tpick_"+side)):
                        check("legacy_"+old,frow[key],z[old],1e-10)
            for i,j in np.ndindex(8,12):
                key=(mid,f"S{i+1:02d}",f"R{j+1:02d}")
                row=dict(medium_id=mid,source_id=key[1],receiver_id=key[2],source_set="AB"[i%2],
                         source_x_km=SX[i][0],source_z_km=SX[i][1],receiver_x_km=RX[j][0],receiver_z_km=RX[j][1])
                row.update({k:v[i,j] for k,v in obs.items()})
                rows.append(row)
            keys=[(mid,f"S{i+1:02d}",f"R{j+1:02d}") for i,j in np.ndindex(8,12)]
            check("original_onset_delay_ms",obs["onset_delay_ms_array"].ravel(),[archive_onset[k] for k in keys],1e-9)
            check("original_corr_delay_ms",obs["corr_delay_ms_array"].ravel(),[archive_corr[k] for k in keys],1e-9)
            for k,v in obs.items():
                physical.setdefault(k,[]).append(v)
            for k,v in frow.items():
                features.setdefault(k,[]).append(v)
            if (im+1)%12==0: print("Media",im+1,"of",len(IDS),flush=True)
        for clock in CLOCKS:
            kernels["record_K_"+clock]=gram(record[clock])
            record[clock]._mmap.close()
            for rule in RULES:
                k="ordered_A_"+clock+"_"+rule
                kernels["measures_K_"+clock+"_"+rule]=gram(np.array(features.pop(k)))
        del record
    ff={k:np.array(v) for k,v in features.items()}
    ph={k:np.array(v) for k,v in physical.items()}
    with np.load(ARCHIVE/"record_features/kernels.npz") as z:
        np.testing.assert_array_equal(z["ids"],IDS)
        check("legacy_X_in_record_kernel",ff["X_A_array_grid"],z["X"],1e-10)
        check("original_record_kernel",kernels["record_K_array"],z["record_K"],1e-6)
        check("original_measures_kernel",kernels["measures_K_array_grid"],z["measures_K"],1e-6)
    save("features.npz",ids=IDS,**ff)
    save("kernels.npz",ids=IDS,**kernels)
    save("physical.npz",ids=IDS,source_positions_km=SX,receiver_positions_km=RX,background_p_s=ref_t,noise_scale=scale,**ph)
    save("spectra.npz",ids=IDS,axes=np.array(["medium","source","receiver","clock","component_type","window","integration","band"]),
         clocks=CLOCKS,component_types=["clean","noise","noisy"],windows=["P","post"],rules=RULES,bands=BANDS,power=spectra)
    write_csv("physical_paths.csv",rows)
    import calibration_tables
    calibration_tables.tables(HERE,IDS,ph,spectra,ref_t,qa)
    dump("qa.json",qa)
    print("Verified and saved calibrated controls, spectra, geometry, physical checks, and figure data.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

