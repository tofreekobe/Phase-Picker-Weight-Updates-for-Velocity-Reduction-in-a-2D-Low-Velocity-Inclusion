"""Matched external disk cohort and batched 2-D P-SV simulations.

Run "python new_media.py run --device cuda" from this directory. "media" writes
only material arrays. "audit" checks the existing cohort and the PML sensitivity.
"verify" rechecks the generated file hashes, all waveforms and the geometry.
No observation noise, arrival labels, cropping, model fitting or scoring here.
"""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"code/src"), str(ROOT/"code/scripts")]
from seisstruct import physics
import prepare_cloud_waveforms as wave
import materialize_cloud_continuous_media as mat

OUT = HERE / "new_media"
OLD = ROOT / "assets/synthetic/cloud_continuous"
ARCHIVE = ROOT / "runs" / wave.OUTPUT_RUN / "waveforms"
GEOM_PATH = ROOT / "assets/synthetic/geometry.json"
BASE_PATH = ROOT / "configs/synthetic_v4.json"
OLD_MANIFEST = OLD / "manifest.json"
MANIFEST = OUT / "manifest.json"
GEOM = json.loads(GEOM_PATH.read_text(encoding="utf8"))
CONFIG = wave.simulation_config(json.loads(BASE_PATH.read_text(encoding="utf8")))
RECEIVERS = [r["receiver_id"] for r in GEOM["receivers"]]
ALIGNMENT_MAX_TRACE_L2 = 1e-3


def design():
    old = {v["medium_id"]: v for v in json.loads(OLD_MANIFEST.read_text(encoding="utf8"))["media"]}
    for i, rad in enumerate(mat.RADII_KM):
        for j, depth in enumerate(mat.DEPTHS_KM):
            x = 10. if (i+j) % 2 == 0 else 14.
            if rad >= min(x, 24-x, depth, 16-depth):
                raise ValueError("External disk clips the model boundary")
            for k, contrast in enumerate(mat.CONTRASTS_PERCENT):
                cid, xid = f"C{i}{j}{k}", f"X{i}{j}{k}"
                past = old[cid]
                if (past["radius_km"], past["depth_km"], past["vp_contrast_percent"],
                    past["center_x_km"]) != (rad, depth, contrast, 12.):
                    raise ValueError(f"Archived disk differs from design: {cid}")
                yield dict(past, medium_id=xid, paired_id=cid, paired_sha256=past["sha256"],
                           sha256=None, path=xid+"_si.npz", group_role="external",
                           center_x_km=x, centroid_x_km=x, offset_x_km=x-12.,
                           geometry_group=xid[:3])


def shifted(item):
    path = OLD / (item["paired_id"]+"_si.npz")
    if wave.sha256(path) != item["paired_sha256"]:
        raise ValueError(f"Original material hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    shift = int(item["offset_x_km"] * 1000 / mat.DX)
    for key, value in a.items():
        if value.ndim == 2:
            a[key] = np.roll(value, shift, axis=1)
    mask = ((a["x_m"][None, :].astype(float)-item["center_x_km"]*1000)**2 +
            (a["depth_m"][:, None].astype(float)-item["depth_km"]*1000)**2
            <= (item["radius_km"]*1000)**2)
    if not np.array_equal(mask, a["low_velocity_mask"]) or mask.sum() != item["n_anomaly_cells"]:
        raise ValueError("Invalid translated mask")
    for key, bg in (("vp_m_s",mat.VP_BACKGROUND), ("vs_m_s",mat.VS_BACKGROUND)):
        expected = np.where(mask, bg*(1-item["vp_contrast_percent"]/100),bg).astype(np.float32)
        if not np.array_equal(a[key],expected):
            raise ValueError(f"Invalid shifted {key}")
    if not np.all(a["density_kg_m3"] == mat.DENSITY):
        raise ValueError("Invalid density")
    return a


def materialize():
    OUT.mkdir(parents=True,exist_ok=True)
    items = list(design())
    for it in items:
        dest = OUT / it["path"]
        physics._write_npz(dest, shifted(it))
        it["sha256"] = wave.sha256(dest)
    if len(set(v["sha256"] for v in items)) != 72:
        raise ValueError("Non-unique external materials")
    source = json.loads(OLD_MANIFEST.read_text(encoding="utf8"))
    manifest = dict(schema_version=1, generator_version="shifted-paired-disks-v1",
                    source_manifest_sha256=wave.sha256(OLD_MANIFEST), grid=source["grid"],
                    design=dict(n_anomaly_media=72, n_null_media=0, n_geometry_groups=24,
                                offset_x_km=[-2.,2.], n_per_side=36,
                                rule="zero-based (radius_index + depth_index) even: x = 10 km, odd: x = 14 km",
                                group_fold="copied from paired archived model for traceability only",
                                scope="external location and noise transfer on a fixed, matched parameter grid"),
                    media=items)
    if MANIFEST.exists() and json.loads(MANIFEST.read_text(encoding="utf8")) != manifest:
        raise ValueError("Existing external manifest differs")
    if not MANIFEST.exists():
        wave.write_json(MANIFEST, manifest)
    print(f"Matched {len(items)} disks in {MANIFEST.name}",flush=True)
    return items


def record(raw):
    if raw.shape != (8,12,3,6001) or not np.isfinite(raw).all() or raw[:,:,0].any():
        raise ValueError("Invalid ENZ output")
    clean, shifts = [], []
    for source, values in zip(wave.SOURCE_IDS,raw):
        # The old utility computes shifts from IDs only. Discard the dummy picks.
        a, _, offset = wave._shift_to_native(values, np.zeros(12), source, RECEIVERS)
        clean.append(a)
        shifts.append(offset)
    return dict(waveforms_enz60_clean=np.array(clean),shift_samples=np.array(shifts),
                source_ids=np.array(wave.SOURCE_IDS),receiver_ids=np.array(RECEIVERS),
                train_source_ids=np.array(wave.TRAIN_SOURCE_IDS),
                validation_source_ids=np.array(wave.VALIDATION_SOURCE_IDS))


def error_stats(reference, candidate):
    ref = np.asarray(reference,dtype=np.float64)
    diff = np.asarray(candidate,dtype=np.float64) - ref
    norm = np.sqrt(np.sum(ref**2,axis=(-2,-1)))
    if np.any(norm == 0) or not np.isfinite(diff).all():
        raise ValueError("Degenerate waveform in comparison")
    ratio = np.sqrt(np.sum(diff**2,axis=(-2,-1))) / norm
    return dict(global_relative_l2=float(np.sqrt(np.sum(diff**2)/np.sum(ref**2))),
                median_trace_relative_l2=float(np.median(ratio)),
                p95_trace_relative_l2=float(np.quantile(ratio,.95)),
                max_trace_relative_l2=float(np.max(ratio)),
                max_abs_m_s=float(np.max(np.abs(diff))),
                reference_rms_m_s=float(np.sqrt(np.mean(ref**2))),
                difference_rms_m_s=float(np.sqrt(np.mean(diff**2))))


def forward(mid, device, pml):
    """Batch the 8 shots of one medium. Match physics.simulate, omitting Dijkstra."""
    import torch
    import deepwave
    from scipy.signal import resample_poly
    mat_path = MANIFEST if mid.startswith("X") else OLD_MANIFEST
    med = physics.load_medium(ROOT, mid, mat_path.relative_to(ROOT))
    src, phys, clock = (CONFIG[key] for key in ("source","physics","time"))
    dx = phys["grid_spacing_m"]
    dt = clock["initial_forward_dt_s"]
    fs = clock["output_sampling_rate_hz"]
    if (dx, dt, fs, clock["duration_s"], phys["accuracy"], phys["pml_width_cells"],
        phys["free_surface"], phys["intrinsic_attenuation"], phys["boundary"]) != (
            100., .005, 100., 60., 4, 20, False, False, ["pml"]*4):
        raise ValueError("The original simulation configuration changed")
    if tuple(s["source_id"] for s in GEOM["sources"]) != wave.SOURCE_IDS:
        raise ValueError("Source order mismatch")
    def grid(rows):
        return (np.array([[r["depth_m"],r["x_m"]] for r in rows])-dx/2)/dx
    def tensor(a):
        return torch.as_tensor(np.asarray(a),device=device,dtype=torch.float32)
    loc, weights = zip(*(physics.couple_sources(src["moment_tensor_yx_per_length_n"], coords, dx)
                         for coords in grid(GEOM["sources"])))
    sources = tensor(loc)
    receivers = tensor(grid(GEOM["receivers"])).unsqueeze(0).repeat(8,1,1)
    freq = src["main_frequency_hz"]
    t = torch.arange(12001,device=device,dtype=torch.float32)*dt
    a = (torch.pi*freq*(t-src["peak_time_s"])).square()
    w = (1-2*a)*torch.exp(-a)
    amps = tensor(weights)
    with torch.no_grad():
        result = deepwave.elastic(*(tensor(med[key]) for key in ("lambda_pa","mu_pa","buoyancy_m3_kg")), dx,dt,
            source_amplitudes_y=amps[:,:,0,None]*w, source_locations_y=sources,
            source_amplitudes_x=amps[:,:,1,None]*w, source_locations_x=sources,
            receiver_locations_x=receivers, receiver_locations_y=receivers,
            pml_width=pml, pml_freq=freq, accuracy=phys["accuracy"],
            max_vel=float(med["vp_m_s"].max()), check_output_finite=True).as_dict()
    vx = result["receiver_amplitudes_x"].cpu().numpy()
    vy = result["receiver_amplitudes_y"].cpu().numpy()
    return resample_poly(np.stack([np.zeros_like(vx), vx, -vy],axis=2),1,2,axis=-1).astype(np.float32)


def audit(device):
    import torch
    import deepwave
    import scipy
    torch.set_num_threads(8 if device == "cpu" else 1)
    started = time.monotonic()
    out = dict(device=device, torch=torch.__version__, deepwave=deepwave.__version__,
               scipy=scipy.__version__, numpy=np.__version__, threshold_max_trace_relative_l2=ALIGNMENT_MAX_TRACE_L2,
               hardware=torch.cuda.get_device_name(0) if device=="cuda" else "CPU",
               scope="8 sources x 12 receivers per archived medium. ENZ including E=0. PML error uses 20-cell reference; windows relative to unshifted simulation origin.",
               media={})
    for mid in ("N00","C000","C532"):
        path = ARCHIVE / f"{mid}.npz"
        if wave.sha256(path) != json.loads(path.with_suffix(".json").read_text(encoding="utf8"))["sha256"]:
            raise ValueError(f"Archived waveform hash mismatch: {mid}")
        raw = forward(mid,device,20)
        rec = record(raw)
        with np.load(path) as f:
            for key in ("shift_samples","source_ids","receiver_ids","train_source_ids","validation_source_ids"):
                np.testing.assert_array_equal(rec[key],f[key])
            agreement = error_stats(f["waveforms_enz60_clean"],rec["waveforms_enz60_clean"])
        print(mid,"archive",agreement,flush=True)
        if agreement["max_trace_relative_l2"] > ALIGNMENT_MAX_TRACE_L2:
            raise ValueError("Archive reproduction outside tolerance")
        wider = forward(mid,device,40)
        windows = {}
        for start,stop in ((0,8),(0,10),(8,10),(10,20),(20,40),(0,40)):
            k = slice(start*100,stop*100)
            windows[f"{start}-{stop}s"] = error_stats(raw[...,k],wider[...,k])
        fade = np.ones(1000)
        fade[800:] = 0.5*(1+np.cos(np.pi*np.arange(200)/200))
        windows["0-10s_cosine8-10"] = error_stats(raw[...,:1000]*fade,wider[...,:1000]*fade)
        out["media"][mid] = dict(archived_sha256=wave.sha256(path),alignment=agreement,pml20_vs_40=windows)
        print(mid, "PML 0-10",windows["0-10s"],"elapsed",time.monotonic()-started,flush=True)
    out["elapsed_s"] = time.monotonic()-started
    wave.write_json(OUT / "numerical_audit.json",out)
    return out


def provenance():
    return {str(p.relative_to(ROOT).as_posix()): wave.sha256(p)
            for p in (Path(__file__).resolve(), Path(physics.__file__), Path(mat.__file__),
                      Path(wave.__file__), BASE_PATH, GEOM_PATH, OLD_MANIFEST, MANIFEST,
                      HERE / "protocol.json")}


def generate(device):
    started = time.monotonic()
    items = materialize()
    audit(device)
    folder = OUT / "waveforms"
    folder.mkdir(exist_ok=True)
    sources = provenance()
    wave.write_json(OUT / "inputs.json",sources)
    for i, it in enumerate(items,1):
        mid = it["medium_id"]
        dest = folder / f"{mid}.npz"
        receipt = dest.with_suffix(".json")
        if dest.exists() and receipt.exists():
            previous = json.loads(receipt.read_text(encoding="utf8"))
            if (previous["sha256"] != wave.sha256(dest) or previous["material_sha256"] != it["sha256"]
                    or previous["inputs"] != sources or previous["device"] != device):
                raise ValueError(f"Cannot resume changed run: {mid}")
            print(i, mid, "verified existing waveform",flush=True)
            continue
        t = time.monotonic()
        array = record(forward(mid,device,20))
        wave.atomic_npz(dest,**array)
        elapsed = time.monotonic()-t
        wave.write_json(receipt,dict(medium_id=mid, material_sha256=it["sha256"],
                       sha256=wave.sha256(dest), device=device, inputs=sources,
                       elapsed_seconds=elapsed, sampling_rate_hz=100, samples_60=6000,
                       component_order="ENZ", unit="m/s", noise=None, p_labels=None,
                       purpose="controlled relative comparison", scientific_validation_passed=False))
        print(i, mid, round(elapsed,2), "s",flush=True)
    verify()
    print("Completed in", round(time.monotonic()-started,2),"s",flush=True)


def verify():
    source = provenance()
    rows = json.loads(MANIFEST.read_text(encoding="utf8"))["media"]
    shifts = np.load(ARCHIVE/"C000.npz",allow_pickle=False)["shift_samples"]
    hashes, traces = set(),0
    checks = json.loads((OUT/"numerical_audit.json").read_text(encoding="utf8"))
    if set(checks["media"]) != {"C000","C532","N00"} or any(
       v["alignment"]["max_trace_relative_l2"] > ALIGNMENT_MAX_TRACE_L2
       for v in checks["media"].values()):
        raise ValueError("Missing alignment or excessive numerical error")
    files = {}
    for row, expect in zip(rows, design(),strict=True):
        mid = row["medium_id"]
        path = OUT/"waveforms"/f"{mid}.npz"
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        sha = wave.sha256(path)
        expect["sha256"] = wave.sha256(OUT/expect["path"])
        if (row != expect or receipt["material_sha256"] != row["sha256"]
                or receipt["medium_id"] != mid or receipt["sha256"] != sha
                or receipt["inputs"] != source or sha in hashes):
            raise ValueError(f"File, metadata or provenance mismatch: {mid}")
        with np.load(path,allow_pickle=False) as d:
            a = d["waveforms_enz60_clean"]
            if (a.shape != (8,12,3,6000) or a.dtype != np.float32 or not np.isfinite(a).all()
                or a[:,:,0].any() or not np.all(np.max(np.abs(a[:,:,1:]),axis=(2,3))>0)):
                raise ValueError(f"Invalid clean waveform: {mid}")
            np.testing.assert_array_equal(d["shift_samples"],shifts)
            np.testing.assert_array_equal(d["source_ids"],wave.SOURCE_IDS)
            np.testing.assert_array_equal(d["receiver_ids"],RECEIVERS)
            np.testing.assert_array_equal(d["train_source_ids"],wave.TRAIN_SOURCE_IDS)
            np.testing.assert_array_equal(d["validation_source_ids"],wave.VALIDATION_SOURCE_IDS)
            for i,j in np.ndindex(shifts.shape):
                if a[i,j,:,:shifts[i,j]].any():
                    raise ValueError("Nonzero pre-roll")
        hashes.add(sha)
        traces += 96
        files[mid] = sha
    if len(hashes)!=72 or traces!=6912:
        raise ValueError("External archive incomplete")
    summary = dict(n_media=len(hashes), n_records=traces, n_sources=8,n_receivers=12,
                   n_experiments_per_side=36, n_geometry_groups=24,
                   cell_counts={str(it["radius_km"]):it["n_anomaly_cells"] for it in rows},
                   clean_E_zero=True, finite=True, shape=[8,12,3,6000],
                   inputs=source, waveform_sha256=files)
    wave.write_json(OUT/"verification.json",summary)
    print("Verified",len(hashes),"media and",traces,"traces",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("media","audit","run","verify"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = parser.parse_args()
    if args.action == "media":
        materialize()
    elif args.action == "audit":
        audit(args.device)
    elif args.action == "verify":
        verify()
    else:
        generate(args.device)
