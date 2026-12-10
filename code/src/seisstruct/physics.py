"""Controlled P-SV inputs. Numerical implementation is not scientific acceptance.

Arrays are [depth_down, north]; positions in public APIs are [north, depth].
Moment-source recipe: https://ausargeo.com/deepwave/example_moment_tensor
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.signal import resample_poly


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_sha(config: dict) -> str:
    selected = {k: config[k] for k in ('physics', 'source', 'time')}
    return hashlib.sha256(json.dumps(selected, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_medium(root: Path, medium_id: str, manifest_path: str | None = None) -> dict:
    """Load immutable SI arrays, checking a declared hash when available."""
    root = Path(root).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', medium_id):
        raise ValueError('Invalid medium identifier')
    path = root / 'assets/synthetic' / f'{medium_id}_si.npz'
    if manifest_path is not None:
        manifest = (root / manifest_path).resolve()
        if not manifest.is_relative_to(root) or not manifest.is_file():
            raise ValueError('Medium manifest is missing or outside the project')
        manifest_data = json.loads(manifest.read_text(encoding='utf-8'))
        declared_media = manifest_data.get('media', [])
        if not declared_media and 'pairs' in manifest_data:
            for pair in manifest_data['pairs']:
                for family in ('C', 'F'):
                    entry = pair[family]
                    declared_media.append({
                        'medium_id': f"{pair['pair_id']}_{family}",
                        'path': entry['path'],
                        'sha256': entry['file_sha256'],
                    })
        declared = next((item for item in declared_media if item.get('medium_id') == medium_id), None)
        if declared is None:
            raise ValueError(f'Medium not declared in requested manifest: {medium_id}')
        declared_name = declared.get('path', path.name)
        if Path(declared_name).name != declared_name:
            raise ValueError('Manifest medium path must be a local filename')
        path = (manifest.parent / declared_name).resolve()
        if not path.is_relative_to(manifest.parent):
            raise ValueError('Manifest medium path escapes its collection')
        if declared.get('sha256') != _sha(path):
            raise ValueError(f'Input hash mismatch: {medium_id}')
        with np.load(path, allow_pickle=False) as archive:
            arrays = {k: archive[k].copy() for k in archive.files}
        vp, vs, rho = (np.asarray(arrays[k], dtype=np.float32)
                       for k in ('vp_m_s', 'vs_m_s', 'density_kg_m3'))
        if vp.ndim != 2 or vp.shape != vs.shape or vp.shape != rho.shape:
            raise ValueError('Material arrays must have the same 2-D shape')
        if not all(np.isfinite(a).all() for a in (vp, vs, rho)):
            raise ValueError('Non-finite material')
        if np.any(rho <= 0) or np.any(vp <= 0) or np.any(vs <= 0) or np.any(vp**2 <= 4/3*vs**2):
            raise ValueError('Need positive density, shear and bulk modulus')
        arrays.update(vp_m_s=vp, vs_m_s=vs, density_kg_m3=rho,
                      lambda_pa=rho*(vp**2-2*vs**2), mu_pa=rho*vs**2,
                      buoyancy_m3_kg=1/rho, medium_id=medium_id,
                      source_path=str(path), source_sha256=_sha(path))
        return arrays
    config_path = root / 'configs/synthetic_v4.json'
    expected_hash = None
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding='utf-8'))
        declared = next((m for m in config['media'] if m['medium_id'] == medium_id), None)
        if declared is not None:
            expected_hash = declared['sha256']
    layout_path = root / 'assets/synthetic/layout_manifest.json'
    if expected_hash is None and layout_path.exists():
        layouts = json.loads(layout_path.read_text(encoding='utf-8'))
        for pair in layouts['pairs']:
            for kind in ('C','F'):
                if pair[kind]['path'] == path.name:
                    expected_hash = pair[kind]['file_sha256']
    if expected_hash is None and (config_path.exists() or layout_path.exists()):
        raise ValueError(f'Medium not declared in an input manifest: {medium_id}')
    if expected_hash is not None and _sha(path) != expected_hash:
        raise ValueError(f'Input hash mismatch: {medium_id}')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    vp, vs, rho = (np.asarray(arrays[k], dtype=np.float32)
                   for k in ('vp_m_s', 'vs_m_s', 'density_kg_m3'))
    if vp.ndim != 2 or vp.shape != vs.shape or vp.shape != rho.shape:
        raise ValueError('Material arrays must have the same 2-D shape')
    if not all(np.isfinite(a).all() for a in (vp, vs, rho)):
        raise ValueError('Non-finite material')
    if np.any(rho <= 0) or np.any(vp <= 0) or np.any(vs <= 0) or np.any(vp**2 <= 4/3*vs**2):
        raise ValueError('Need positive density, shear and bulk modulus')
    arrays.update(vp_m_s=vp, vs_m_s=vs, density_kg_m3=rho,
                  lambda_pa=rho*(vp**2-2*vs**2), mu_pa=rho*vs**2,
                  buoyancy_m3_kg=1/rho, medium_id=medium_id,
                  source_path=str(path), source_sha256=_sha(path))
    return arrays


def travel_times(vp, spacing, source_xz_m, receiver_xz_m) -> np.ndarray:
    """Diagnostic travel times; exact constant media, 8-neighbour Dijkstra otherwise.

    This is NOT a fast-marching solver. Heterogeneous times have grid-direction
    and endpoint discretisation bias and must not be used as validated P labels.
    Grid origin is the centre of the first cell, at [spacing/2, spacing/2].
    """
    vp = np.asarray(vp, dtype=float)
    source = np.asarray(source_xz_m, dtype=float)
    rec = np.asarray(receiver_xz_m, dtype=float)
    dx = float(spacing)
    if vp.ndim != 2 or min(vp.shape) < 2 or not np.isfinite(vp).all() or np.any(vp <= 0):
        raise ValueError('vp must be a finite positive 2-D grid')
    if not np.isfinite(dx) or dx <= 0 or source.shape != (2,) or rec.ndim != 2 or rec.shape[1] != 2:
        raise ValueError('Invalid grid spacing or x,z geometry')
    coords = np.vstack([source[None, :], rec])
    lower = np.array([dx/2, dx/2])
    upper = np.array([vp.shape[1]*dx-dx/2, vp.shape[0]*dx-dx/2])
    if not np.isfinite(coords).all() or np.any(coords < lower) or np.any(coords > upper):
        raise ValueError('Source and receivers must lie within the cell-centre grid')
    if np.all(vp == vp.flat[0]):
        return np.linalg.norm(rec-source, axis=1)/vp.flat[0]

    def endpoints(point):
        gx, gz = (point-dx/2)/dx
        for z in sorted({int(np.floor(gz)), int(np.ceil(gz))}):
            for x in sorted({int(np.floor(gx)), int(np.ceil(gx))}):
                distance = np.hypot((x+.5)*dx-point[0], (z+.5)*dx-point[1])
                yield z, x, distance/vp[z, x]

    times = np.full(vp.shape, np.inf)
    queue = []
    for z, x, cost in endpoints(source):
        times[z, x] = cost
        heapq.heappush(queue, (cost, z, x))
    offsets = [(a, b, dx*np.hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while queue:
        current, z, x = heapq.heappop(queue)
        if current != times[z, x]:
            continue
        for dz, dx_i, distance in offsets:
            zz, xx = z+dz, x+dx_i
            if 0 <= zz < vp.shape[0] and 0 <= xx < vp.shape[1]:
                candidate = current + distance*.5*(1/vp[z, x]+1/vp[zz, xx])
                if candidate < times[zz, xx]:
                    times[zz, xx] = candidate
                    heapq.heappush(queue, (candidate, zz, xx))
    return np.array([0. if np.array_equal(p,source) else
                     min(times[z, x]+cost for z, x, cost in endpoints(p)) for p in rec])


def double_couple_moment(dip_deg: float, moment_per_length_n: float) -> np.ndarray:
    """In-plane double couple, (Down,North), strike=90 deg and rake=90 deg.

    The 2-D line-source moment is moment per out-of-plane length, in N,
    not a finite 3-D earthquake moment in N m. It is not converted to Mw.
    """
    dip, amplitude = float(dip_deg), float(moment_per_length_n)
    if not 0 <= dip <= 90 or not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError('Dip must be [0,90], moment per length positive')
    a = math.radians(2*dip)
    return amplitude*np.array([[math.sin(a), -math.cos(a)], [-math.cos(a), -math.sin(a)]])


def couple_sources(moment_tensor_yx, source_yx_grid, spacing):
    """Return physical float grid locations and [source, y/x] force densities.

    Four opposite couples approximate -div(M delta); positive force is on
    the positive offset side. Scale includes lever arm and 2-D cell area.
    Deepwave handles the velocity half-cell staggering for float locations.
    """
    moment = np.asarray(moment_tensor_yx, dtype=float)
    position = np.asarray(source_yx_grid, dtype=float)
    dx = float(spacing)
    if moment.shape != (2, 2) or position.shape != (2,) or not np.isfinite(moment).all() or not np.isfinite(position).all() or not np.isfinite(dx) or dx <= 0:
        raise ValueError('Invalid moment tensor, position or spacing')
    scale = max(float(np.abs(moment).max()), 1.)
    if not np.allclose(moment, moment.T, rtol=0, atol=1e-10*scale) or abs(np.trace(moment)) > 1e-10*scale or np.linalg.norm(moment) == 0:
        raise ValueError('An in-plane double couple must be nonzero, symmetric and trace-free')
    offsets = np.array([[.5, 0], [-.5, 0], [0, .5], [0, -.5]])
    weights = np.array([[moment[0,0], moment[1,0]], [-moment[0,0], -moment[1,0]],
                        [moment[0,1], moment[1,1]], [-moment[0,1], -moment[1,1]]])/dx**3
    return position+offsets, weights


def simulate(root, medium_id, source_id, config, device='cpu') -> dict:
    """One complete source, no implicit file writes or mid-wavefield restart.

    Explicit calibration mode is allowed before scientific acceptance. Science
    mode needs an acceptance JSON bound to this source/physics/time configuration
    and this implementation hash. The current diagnostic times remain labelled.
    """
    root = Path(root)
    purpose = config.get('purpose')
    if purpose not in ('calibration', 'science'):
        raise ValueError('Set explicit purpose=calibration or science')
    receipt = None
    if purpose == 'science':
        receipt_path = config.get('acceptance_receipt')
        if not receipt_path:
            raise ValueError('Scientific use requires a stage-3 acceptance receipt')
        receipt = json.loads((root/receipt_path).read_text(encoding='utf-8'))
        if (receipt.get('status') != 'accepted' or receipt.get('configuration_sha256') != _config_sha(config)
                or receipt.get('implementation_sha256') != _sha(Path(__file__))
                or not all(receipt.get('checks', {}).get(k) is True for k in
                           ('source_sign_and_scale','radiation','time_reference','grid_convergence','boundary_window'))):
            raise ValueError('Scientific acceptance receipt is incomplete or for another configuration')
    import torch
    import deepwave
    medium = load_medium(root, medium_id, manifest_path=config.get('medium_manifest'))
    physics, source_cfg, time_cfg = (config[k] for k in ('physics','source','time'))
    dx = float(physics['grid_spacing_m'])
    if (any(physics.get(k, False) for k in ('free_surface','intrinsic_attenuation'))
            or physics.get('dimension',2)!=2 or physics.get('waves','P-SV')!='P-SV'
            or physics.get('boundary',['pml']*4)!=['pml']*4):
        raise ValueError('V1 supports all-PML isotropic elastic P-SV, no free surface or intrinsic Q')
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError('Grid spacing must be finite and positive')
    if 'model_shape_yx' in physics and list(physics['model_shape_yx'])!=list(medium['vp_m_s'].shape):
        raise ValueError('Declared and actual material grid shapes differ')
    for key,length in (('x_m',medium['vp_m_s'].shape[1]),('depth_m',medium['vp_m_s'].shape[0])):
        expected_coordinates=(np.arange(length)+.5)*dx
        if key not in medium or medium[key].shape!=(length,) or not np.allclose(medium[key],expected_coordinates,rtol=0,atol=1e-6):
            raise ValueError('Cell-centre coordinates or spacing differ from material arrays; regenerate the grid')
    geometry_path = root/config.get('geometry_path','assets/synthetic/geometry.json')
    geometry_hash = _sha(geometry_path)
    if receipt is not None and (receipt.get('geometry_sha256')!=geometry_hash
            or receipt.get('medium_sha256',{}).get(medium_id)!=medium['source_sha256']):
        raise ValueError('Scientific acceptance receipt is not bound to this medium and geometry')
    geometry = json.loads(geometry_path.read_text(encoding='utf-8'))
    source = next((s for s in geometry['sources'] if s['source_id'] == source_id), None)
    if source is None:
        raise ValueError(f'Unknown source {source_id}')
    if 'moment_tensor_yx_per_length_n' not in source_cfg:
        raise ValueError('Source orientation/amplitude not frozen: supply moment_tensor_yx_per_length_n')
    moment = np.array(source_cfg['moment_tensor_yx_per_length_n'], dtype=float)
    source_yx = (np.array([source['depth_m'],source['x_m']])-dx/2)/dx
    loc, weights = couple_sources(moment, source_yx, dx)
    if np.any(loc < 4) or np.any(loc >= np.array(medium['vp_m_s'].shape)-4):
        raise ValueError('Source couples need interpolation support inside the physical model')
    receivers = geometry['receivers']
    if not receivers:
        raise ValueError('At least one receiver is required')
    receiver_xz = np.array([[r['x_m'], r['depth_m']] for r in receivers], dtype=float)
    propagation_time = travel_times(medium['vp_m_s'],dx,[source['x_m'],source['depth_m']],receiver_xz)
    receiver_yx = (receiver_xz[:,::-1]-dx/2)/dx
    frequency = float(source_cfg['main_frequency_hz'])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Source frequency must be finite and positive')
    peak_time = float(source_cfg.get('peak_time_s',1.5/frequency))
    duration, dt, fs = float(time_cfg['duration_s']), float(time_cfg['initial_forward_dt_s']), float(time_cfg['output_sampling_rate_hz'])
    if not np.isfinite([dt,fs,duration,peak_time]).all() or dt <= 0 or fs <= 0 or duration <= 0 or not 0 <= peak_time < duration:
        raise ValueError('Positive frequency/time settings required')
    if fs*dt > 1+1e-12:
        raise ValueError('Output upsampling is unsupported; use output rate <= requested forward rate')
    nt = round(duration/dt)+1
    if not np.isclose((nt-1)*dt,duration) or not np.isclose(round(duration*fs),duration*fs):
        raise ValueError('Duration must be an integer number of both requested and output intervals')
    t = torch.arange(nt,device=device,dtype=torch.float32)*dt
    a = (torch.pi*frequency*(t-peak_time)).square()
    wavelet = (1-2*a)*torch.exp(-a)  # moment(t), not moment rate
    locations = torch.tensor(loc[None],device=device,dtype=torch.float32)
    recv_locations = torch.tensor(receiver_yx[None].copy(),device=device,dtype=torch.float32)
    amps = torch.tensor(weights,device=device,dtype=torch.float32)
    max_vel = float(medium['vp_m_s'].max())
    inner_dt, ratio = deepwave.discretisation.cfl_condition_n([dx,dx],dt,max_vel)
    tensors = [torch.as_tensor(medium[k],device=device) for k in ('lambda_pa','mu_pa','buoyancy_m3_kg')]
    with torch.no_grad():
        out = deepwave.elastic(*tensors,dx,dt,
            source_amplitudes_y=amps[:,0][None,:,None]*wavelet[None,None,:],
            source_locations_y=locations,
            source_amplitudes_x=amps[:,1][None,:,None]*wavelet[None,None,:],
            source_locations_x=locations,
            receiver_locations_y=recv_locations,receiver_locations_x=recv_locations,
            pml_width=physics.get('pml_width_cells',20),pml_freq=frequency,
            accuracy=physics.get('accuracy',4),max_vel=max_vel,check_output_finite=True)
    values=out.as_dict()
    vy=values['receiver_amplitudes_y'][0].cpu().numpy()
    vx=values['receiver_amplitudes_x'][0].cpu().numpy()
    waveforms=np.stack([np.zeros_like(vx),vx,-vy],axis=1)
    fraction=Fraction(str(fs*dt)).limit_denominator(100000)
    if fraction != 1:
        waveforms=resample_poly(waveforms,fraction.numerator,fraction.denominator,axis=-1)
    expected=round(duration*fs)+1
    if waveforms.shape[-1] != expected or not np.isfinite(waveforms).all():
        raise ValueError('Unexpected output length or non-finite output')
    return {'waveform_enz_m_s':waveforms.astype(np.float32),
            'time_s':np.arange(expected)/fs,
            'diagnostic_p_time_s':propagation_time+peak_time,
            'source_time_s':np.arange(nt)*dt,'source_moment_wavelet':wavelet.cpu().numpy(),
            'metadata':{'medium_id':medium_id,'source_id':source_id,'source_group':source.get('group'),
                        'receiver_ids':[r['receiver_id'] for r in receivers],
                        'medium_sha256':medium['source_sha256'],'geometry_sha256':geometry_hash,
                        'configuration_sha256':_config_sha(config),'implementation_sha256':_sha(Path(__file__)),
                        'purpose':purpose,'scientific_validation_passed':purpose=='science',
                        'acceptance_scope':'waveform_numerics_only' if purpose=='science' else 'none',
                        'structure_inference_validated':False,
                        'units':'m/s','components':'ENZ; E=0,N=vx,Z=-vy; no SH',
                        'sampling_rate_hz':fs,'requested_dt_s':dt,'solver_inner_dt_s':inner_dt,'solver_step_ratio':ratio,
                        'moment_tensor_yx_per_length_n':moment.tolist(),'moment_time_function':'Ricker moment, not moment rate',
                        'moment_peak_time_s':peak_time,'label_status':'diagnostic_not_validated',
                        'travel_time_method':'homogeneous_analytic' if np.all(medium['vp_m_s']==medium['vp_m_s'].flat[0]) else '8-neighbour_Dijkstra_not_FMM',
                        'source_reference':'https://ausargeo.com/deepwave/example_moment_tensor'}}


def _write_npz(path, arrays):
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k],a) for k,a in arrays.items()):
                raise FileExistsError(f'Existing layout differs: {path}')
        return
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def _connected_mask(rng):
    mask=np.zeros((160,240),bool);mask[59:61,119:121]=True
    allowed=np.zeros_like(mask);allowed[20:100,50:190]=True
    structure=np.array([[0,1,0],[1,1,1],[0,1,0]])
    while mask.sum()<960:
        frontier=binary_dilation(mask,structure=structure)&~mask&allowed
        candidates=np.argwhere(frontier)
        z,x=candidates[int(rng.integers(len(candidates)))]
        mask[z,x]=True;mask[119-z,239-x]=True
    return mask


def _fragmented_mask(rng):
    mask=np.zeros((160,240),bool)
    accepted=0
    for attempt in range(20000):
        h,w=((5,16),(8,10),(10,8),(16,5))[int(rng.integers(4))]
        z=int(rng.integers(12,51-h));x=int(rng.integers(40,200-w))
        candidate=np.zeros_like(mask)
        candidate[z:z+h,x:x+w]=True
        zz,xx=120-z-h,240-x-w
        candidate[zz:zz+h,xx:xx+w]=True
        if candidate.sum()!=160 or np.any(binary_dilation(mask,np.ones((3,3)))&candidate):
            continue
        if label(candidate,np.ones((3,3)))[1]!=2:
            continue
        mask|=candidate;accepted+=1
        if accepted==6:
            return mask
    raise RuntimeError('Could not place separated fragment pairs; no constraints relaxed')


def generate_layout_pairs(out_dir: Path, n_pairs: int = 12, seed: int = 1101) -> dict:
    """New seeded layouts, paired exact area/centroid/histogram, atomic files.

    These are independent draws within a restricted inversion-symmetric family,
    not arbitrary Earth structures or sufficient statistical power by decree.
    """
    out_dir=Path(out_dir)
    if not isinstance(n_pairs,int) or n_pairs<4 or n_pairs%2:
        raise ValueError('Use an even number of at least 4 independent pairs')
    config={'generator_version':'symmetric-growth-and-separated-blocks-v1','n_pairs':n_pairs,'seed':int(seed)}
    manifest_path=out_dir/'layout_manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['generation_config']!=config:
            raise ValueError('Immutable layout collection already has another configuration')
        for pair in previous['pairs']:
            for kind in ('C','F'):
                if _sha(out_dir/pair[kind]['path']) != pair[kind]['file_sha256']:
                    raise ValueError('Stored layout hash mismatch')
        return previous
    out_dir.mkdir(parents=True,exist_ok=True)
    pairs=[];seen=set()
    for i in range(n_pairs):
        child_seed=int(np.random.SeedSequence([seed,i]).generate_state(1)[0])
        rng=np.random.default_rng(child_seed)
        pair={'pair_id':f'P{i+1:03d}','seed':child_seed,'split':'discovery' if i<n_pairs//2 else 'confirmation'}
        masks={'C':_connected_mask(rng),'F':_fragmented_mask(rng)}
        for kind,mask in masks.items():
            centre=np.argwhere(mask).mean(0)
            components=label(mask,np.ones((3,3)))[1]
            if mask.sum()!=960 or not np.array_equal(centre,[59.5,119.5]) or components!=(1 if kind=='C' else 12):
                raise RuntimeError('Layout constraint failure')
            content_hash=hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
            if content_hash in seen:
                raise RuntimeError('Repeated geometry; do not count it as an independent layout')
            seen.add(content_hash)
            arrays={'low_velocity_mask':mask,'vp_m_s':np.where(mask,5520,6000).astype(np.float32),
                    'vs_m_s':np.where(mask,3464*.92,3464).astype(np.float32),
                    'density_kg_m3':np.full(mask.shape,2700,np.float32),
                    'x_m':np.arange(240)*100.+50.,'depth_m':np.arange(160)*100.+50.}
            path=out_dir/f'{pair["pair_id"]}_{kind}_si.npz'
            _write_npz(path,arrays)
            pair[kind]={'path':path.name,'file_sha256':_sha(path),'content_sha256':content_hash,
                        'low_velocity_cells':960,'low_velocity_area_m2':9600000,
                        'centroid_xz_m':[12000.,6000.],'components_8connected':int(components)}
        pairs.append(pair)
    manifest={'generation_config':config,'pairs':pairs,'scientific_validation_passed':False,
              'limitations':['Inversion-symmetric generator only','C/F differ in multiple geometric properties',
                             'Independent draws do not guarantee statistical power','No waveforms or weights generated']}
    tmp=manifest_path.with_suffix('.json.partial')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,manifest_path)
    return manifest
