"""Corrected, restartable A-only fine-tuning and paired B diagnostics.

Run from this directory with .runtime/python.exe -X utf8 adapt.py --ids C000.
The model never receives source times, labels, offsets or medium identifiers.
All offsets and noise are drawn once, independently of training seed and family.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('SEISBENCH_CACHE_ROOT', str(ROOT / '.cache/seisbench'))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = [str(ROOT / 'code/src'), str(ROOT / 'code/scripts')]

import numpy as np
import torch
from obspy.signal.filter import bandpass
from seisstruct.models import load_model, p_loss, prepare_input, trainable_parameters
from seisstruct.necessity import (aggregate_physical_features, aligned_wave_shape,
    transparent_waveform_features, weight_block_features)
from seisstruct.runtime import set_determinism, atomic_json, atomic_npz, sha256_file
from run_cloud_adaptation import eqtransformer_weight_features, SEEDS, BATCH_SIZE, LEARNING_RATE

OLD = ROOT / 'runs/cloud_continuous_data_20261115/waveforms'
SOURCES = [f'S{i:02d}' for i in range(1, 9)]
RECEIVERS = [f'R{i:02d}' for i in range(1, 13)]
A, B = slice(0,8,2), slice(1,8,2)


def seed64(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')


def windows(raw, shift, times, scale, mid, cutoff):
    """Re-embed clean signals relative to the simulation origin, then add noise."""
    if raw.shape != (8,12,3,6000) or any(a.shape != (8,12) for a in (shift,times,scale)):
        raise ValueError('Expected eight sources and twelve ordered receivers')
    if not np.isfinite(times).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid times or noise scale')
    noise = np.empty_like(raw)
    offsets = np.empty((8,12), np.int32)
    signal = np.zeros_like(raw)
    for i, j in np.ndindex(8,12):
        key = f'20261208|{mid}|{SOURCES[i]}|{RECEIVERS[j]}'
        start = int(np.random.default_rng(seed64('offset|'+key)).integers(500,1701))
        offsets[i,j] = start
        rng = np.random.default_rng(seed64('noise|'+key))
        noise[i,j] = rng.standard_normal((3,6000), dtype=np.float32) * np.float32(scale[i,j])
        old = int(shift[i,j])
        n = min(6000-max(old,start), round(100*cutoff) if cutoff is not None else 6000)
        if not (0 <= old < 6000 and n >= 1000):
            raise ValueError('Invalid simulation length')
        part = signal[i,j,:,start:start+n]
        part[:] = raw[i,j,:,old:old+n]
        if cutoff is not None:
            part[:,-200:] *= .5*(1+np.cos(np.pi*np.arange(200)/200))
    picks = offsets + np.rint(times*100).astype(np.int32)
    if np.any(picks < 700) or np.any(picks+600+200 > 3000):
        raise ValueError('Arrival outside predetermined shared observation support')
    return dict(waves=signal+noise, noise=noise, picks=picks, offsets=offsets)


def move(x, shifts):
    """Paired translation including the noise realization; no signal wraps in the main run."""
    return np.stack([np.roll(a, int(b), axis=-1) for a,b in zip(x, shifts, strict=True)])


def empirical_template(train, samples):
    # Weighted-BCE population optimum with position as its only predictor.
    y = np.exp(-.5*((np.arange(samples)[None,:]-train[:,None])/10.)**2).mean(0)
    return 10*y/(1+9*y)


def score(prob, picks):
    if not np.isfinite(prob).all() or prob.shape[0] != len(picks):
        raise ValueError('Invalid predictions')
    err = np.abs(prob.argmax(-1) - picks)/100.
    target = np.exp(-.5*((np.arange(prob.shape[1])[None,:]-picks[:,None])/10.)**2)
    q = np.clip(prob.astype(float),1e-7,1-1e-7)
    return dict(med_s=float(np.median(err)), p90_s=float(np.quantile(err,.90)),
                mae_s=float(np.mean(err)), miss_0p5s=float((err>.5).mean()),
                loss=float((-10*target*np.log(q)-(1-target)*np.log1p(-q)).mean()))


def shift_score(normal, moved, shifts):
    diff = moved.argmax(-1) - normal.argmax(-1)
    return dict(med_resid_s=float(np.median(np.abs(diff-shifts))/100),
                slope=float((diff@shifts)/(shifts@shifts)))


def preprocess(model, raw):
    # Batched ObsPy filtering is identical to the registered per-trace implementation.
    if model.filter_args is not None:
        if tuple(model.filter_args) != ('bandpass',):
            raise ValueError('Unexpected filter')
        raw = bandpass(raw, df=100., **model.filter_kwargs)
    data = np.ascontiguousarray(raw[:, ['ENZ'.index(c) for c in model.component_order]], dtype=np.float32)
    x = torch.as_tensor(data, device=next(model.parameters()).device)
    x = model.annotate_batch_pre(x, model.default_args)
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite model input')
    return x


def predict(model, x, features=True):
    """Only the shared and P branches are needed; preserve parent eval mode."""
    if model._seisstruct_contract['name'] == 'eqtransformer':
        y = model.bi_lstm_stack(model.res_cnn_stack(model.encoder(x)))
        y = model.transformer_d(model.transformer_d0(y)[0])[0]
        z = model.pick_lstms[0](y.permute(2,0,1))[0]
        z = model.pick_attentions[0](model.dropout(z).permute(1,2,0))[0]
        p = torch.sigmoid(model.pick_convs[0](model.pick_decoders[0](z))).squeeze(1)
    elif features:
        captured = []
        handle = model.down_branch[4][1].register_forward_hook(lambda m, inp, out: captured.append(out))
        try:
            p = model(x)[:,1]
            y = captured[0]
        finally:
            handle.remove()
    else:
        p = model(x)[:,1]
    f = torch.cat([y.mean(-1), y.std(-1, unbiased=False)], 1) if features else None
    return p, f


def loss_from_probability(prob, pos):
    samples = torch.arange(prob.shape[-1], device=prob.device)
    target = torch.exp(-.5*((samples[None,:]-pos[:,None].float())/10.)**2)
    p = prob.clamp(1e-7,1-1e-7)
    return (-10*target*torch.log(p)-(1-target)*torch.log1p(-p)).mean()


class Engine:
    """Capture static operations once, resetting *all* fitted state between runs."""
    def __init__(self, arch, device, graph=True):
        set_determinism(SEEDS[0])
        self.arch, self.device = arch, device
        self.model = load_model(ROOT, arch, device)
        self.names, params = zip(*trainable_parameters(self.model))
        self.base = {n:p.detach().clone() for n,p in self.model.state_dict().items()}
        self.base_cpu = {n:p.cpu() for n,p in self.base.items()}
        self.use_graph = graph and device.startswith('cuda')
        self.opt = torch.optim.Adam(params, lr=LEARNING_RATE, fused=device.startswith('cuda'),
                                    capturable=self.use_graph)
        self.train_graph = self.eval_graph = None
        self.samples = self.model.in_samples
        if self.use_graph:
            self.capture()

    def reset(self):
        self.model.load_state_dict(self.base)
        for state in self.opt.state.values():
            for value in state.values():
                value.zero_()

    def step(self, x, p):
        self.opt.zero_grad(set_to_none=True)
        loss = loss_from_probability(predict(self.model, x, False)[0], p)
        loss.backward()
        self.opt.step()
        return loss.detach()

    def capture(self):
        self.tx = torch.randn(BATCH_SIZE,3,self.samples, device=self.device)
        self.tp = torch.full((BATCH_SIZE,), 1000, device=self.device, dtype=torch.long)
        self.vx = torch.randn(48,3,self.samples, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step(self.tx, self.tp)
                with torch.no_grad():
                    predict(self.model, self.vx)
        torch.cuda.current_stream().wait_stream(stream)
        self.train_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.train_graph):
            self.tloss = self.step(self.tx, self.tp)
        self.eval_graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.eval_graph):
            self.vp, self.vf = predict(self.model, self.vx)
        self.reset()

    @torch.no_grad()
    def infer(self, x):
        if self.use_graph:
            self.vx.copy_(x)
            self.eval_graph.replay()
            p, f = self.vp, self.vf
        else:
            p, f = predict(self.model, x)
        return p.cpu().numpy().copy(), np.median(f.cpu().numpy(), axis=0)

    def fit(self, x, picks, seed, steps):
        self.reset()
        rng = np.random.default_rng(seed)
        batches = np.concatenate([rng.permutation(len(x)) for _ in range(
            (BATCH_SIZE*steps+len(x)-1)//len(x))])[:steps*BATCH_SIZE].reshape(steps,BATCH_SIZE)
        history = torch.empty(steps,device=self.device)
        for i, idx in enumerate(torch.as_tensor(batches, device=self.device)):
            if self.use_graph:
                self.tx.copy_(x[idx])
                self.tp.copy_(picks[idx])
                self.train_graph.replay()
                history[i] = self.tloss
            else:
                history[i] = self.step(x[idx], picks[idx])
        history = history.cpu().numpy()
        if not np.isfinite(history).all():
            raise FloatingPointError('Nonfinite training trajectory')
        return history

    def export(self):
        now = {n:p.cpu() for n,p in self.model.state_dict().items()}
        w = (weight_block_features(self.base_cpu, now) if self.arch=='phasenet' else
             eqtransformer_weight_features(self.base_cpu, now, self.names))
        if not np.isfinite(w).all():
            raise FloatingPointError('Nonfinite fitted weights')
        return dict(parameter_names=np.array(self.names), weight_features=w,
                    **{f'delta_{i:02d}': (now[n]-self.base_cpu[n]).numpy()
                       for i,n in enumerate(self.names)})


def inputs(mid):
    wave = (HERE/'new_media/waveforms' if mid.startswith('X') else OLD)/(mid+'.npz')
    labels = HERE/'labels'/(mid+'.npz')
    digest = sha256_file(wave)
    receipt = json.loads(wave.with_suffix('.json').read_text(encoding='utf-8-sig'))
    if digest != receipt['sha256']:
        raise ValueError(f'Waveform hash mismatch for {mid}')
    with np.load(wave, allow_pickle=False) as obs, np.load(labels, allow_pickle=False) as lab:
        if any(f['source_ids'].tolist()!=SOURCES or f['receiver_ids'].tolist()!=RECEIVERS
               for f in (lab,obs)):
            raise ValueError('Source or receiver order changed')
        if str(lab['medium_id'])!=mid or not np.array_equal(lab['shift_samples'], obs['shift_samples']):
            raise ValueError('Label/waveform mismatch')
        return (obs['waveforms_enz60_clean'], obs['shift_samples'], lab['p_time_s'],
                digest, sha256_file(labels))


@lru_cache(maxsize=1)
def reference():
    raw, shift, times, wh, lh = inputs('N00')
    p = shift+np.rint(times*100).astype(int)
    scale = np.empty_like(times)
    for i,j in np.ndindex(8,12):
        win = raw[i,j,:,p[i,j]-20:p[i,j]+20]
        scale[i,j] = .05*np.sqrt(np.mean(win.astype(float)**2))
    return scale, wh, lh


def observations(mid, raw, shift, times, cutoff=10.):
    data = windows(raw, shift, times, reference()[0], mid, cutoff)
    arrays = dict(offsets=data['offsets'], noise_scale=reference()[0],
                  source_ids=np.array(SOURCES), receiver_ids=np.array(RECEIVERS))
    for name, row in [('A',A),('B',B)]:
        waves = data['waves'][row,:,:,:3001]
        p = data['picks'][row]
        feat = aggregate_physical_features(transparent_waveform_features(waves,p))
        arrays['X_'+name] = np.r_[feat, aligned_wave_shape(waves,p)]
        # Reuse the shape implementation for a fixed [0,8] s source-origin window.
        arrays['U_'+name] = aligned_wave_shape(waves, data['offsets'][row]+200)
        arrays['T_'+name] = times[row].flatten()
        arrays['Tpick_'+name] = (p-data['offsets'][row]).flatten()/100.
        arrays['picks_'+name] = p.flatten()
    return data, arrays


@lru_cache(maxsize=None)
def projection(arch, name, n, profile):
    prefix = 'full-weight-projection-v1' if profile is None else f'v08-reader-sensitivity|{profile}'
    rng = np.random.default_rng(seed64(f'{prefix}|{arch}|{name}'))
    d = min(4,n)
    return rng.standard_normal((n,d), dtype=np.float32)/np.sqrt(d)


def projected(arch, state):
    rows = [[] for _ in range(6)]
    for i,name in enumerate(state['parameter_names']):
        v = state[f'delta_{i:02d}'].reshape(-1)
        norm = float(np.linalg.norm(v))
        direction = v/norm if norm>1e-30 else np.zeros_like(v)
        for row, profile in zip(rows, [None,0,1,2,3,4]):
            row.extend(projection(arch,str(name),len(v),profile).T@direction)
            row.append(np.log1p(norm))
    return np.asarray(rows)


def run(engine, mid, out, seeds=SEEDS, steps=60, control='main'):
    started = time.monotonic()
    arch = engine.arch
    folder = out/arch
    receipt, payload = folder/(mid+'.json'),folder/(mid+'.npz')
    raw, shift, times, wh, lh = inputs(mid)
    spec = dict(medium_id=mid, architecture=arch, steps=steps, seeds=list(seeds),
                batch_size=BATCH_SIZE, lr=LEARNING_RATE, control=control,
                waveform_sha256=wh, labels_sha256=lh, reference_sha256=list(reference()[1:]),
                parent_sha256=engine.model._seisstruct_contract['weight_sha256'],
                script_sha256=sha256_file(__file__), torch=str(torch.__version__), numpy=np.__version__,
                device=engine.device, cuda_graph=engine.use_graph)
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding='utf8'))
        if old['spec'] != spec:
            raise ValueError(f'Refusing to mix run identities in {folder}/{mid}')
        if (old['features_sha256']==sha256_file(payload) and all(
                sha256_file(folder/rel)==digest for rel,digest in old['delta_sha256'].items())):
            return old
        raise ValueError(f'Corrupt run in {folder}/{mid}')
    data, arrays = observations(mid, raw, shift, times, None if control=='late' else 10.)
    if control=='oldlabels':
        with np.load(OLD/(mid+'.npz')) as legacy:
            old_times = legacy['diagnostic_p_samples_60']
            arrays['picks_A'] = (np.rint(old_times[A]).astype(np.int32)+data['offsets'][A]).flatten()
    arrays['seeds'] = np.asarray(seeds)
    width = engine.samples
    def wave(name, row):
        return data[name][row,:,:,:width].reshape(48,3,width)
    xa, xb = wave('noise' if control=='noise' else 'waves',A), wave('waves',B)
    # Random assignment of 24 positive and 24 negative translations on B.
    shifts = np.random.default_rng(seed64('move|20261208|'+mid)).permutation(np.repeat([-200,200],24))
    arrays['shifts_B'] = shifts
    train = preprocess(engine.model, xa)
    train_pos = torch.as_tensor(arrays['picks_A'], device=engine.device, dtype=torch.long)
    val = {k:preprocess(engine.model,x) for k,x in
           [('normal',xb), ('shift',move(xb,shifts)), ('noise',wave('noise',B))]}
    truth = arrays['picks_B']
    template = empirical_template(arrays['picks_A'],width)
    ten = np.exp(-.5*((np.arange(width)-1000)/10.)**2)
    controls = {}
    for key, curve in [('position',template),('constant10',ten)]:
        controls[key] = score(np.broadcast_to(curve,(48,width)),truth)
        controls[key]['index'] = int(curve.argmax())
    engine.reset()
    arrays['F_A'] = engine.infer(train)[1]
    metrics, hashes, blocks, profiles, histories = [], {}, [], [], []
    preds = {name:[] for name in val}
    peaks = {name:[] for name in val}
    for seed in [None,*seeds]:
        if seed is not None:
            histories.append(engine.fit(train,train_pos,seed,steps))
            state = engine.export()
            rel = f'deltas/{mid}_{seed}.npz'
            atomic_npz(folder/rel, **state)
            hashes[rel] = sha256_file(folder/rel)
            blocks.append(state['weight_features'])
            profiles.append(projected(arch,state))
        diag = dict(seed=seed)
        probabilities = {}
        for key, x in val.items():
            prob, f = engine.infer(x)
            if seed is None and key=='normal':
                arrays['F_B'] = f
            probabilities[key] = prob
            preds[key].append(prob.argmax(-1))
            peaks[key].append(prob.max(-1))
            diag[key] = score(prob, truth+shifts if key=='shift' else truth)
        diag['translation'] = shift_score(probabilities['normal'], probabilities['shift'], shifts)
        metrics.append(diag)
    for key in val:
        arrays['pred_'+key] = np.array(preds[key])
        arrays['peak_'+key] = np.array(peaks[key])
    arrays.update(W=np.array(blocks), P=np.array(profiles)[:,0,:],
                  P_alt=np.array(profiles)[:,1:,:], history=np.array(histories))
    if any(not np.isfinite(v).all() for v in arrays.values() if v.dtype.kind=='f'):
        raise FloatingPointError('Invalid feature values')
    atomic_npz(payload, **arrays)
    result = dict(spec=spec, features_sha256=sha256_file(payload), delta_sha256=hashes,
                  elapsed_s=time.monotonic()-started, controls=controls, validation=metrics)
    atomic_json(receipt, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch', nargs='+', choices=['phasenet','eqtransformer'],
                   default=['phasenet','eqtransformer'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--eager', action='store_true')
    p.add_argument('--ids', nargs='+')
    p.add_argument('--sets', choices=['C','N','X'], nargs='+', default=['C'])
    p.add_argument('--controls', nargs='+', default=['main'],
                   choices=['main','late','noise','oldlabels'])
    p.add_argument('--out', default='adapt')
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = p.parse_args()
    out = (HERE/args.out).resolve()
    if not out.is_relative_to(HERE/'adapt'):
        raise ValueError('Keep all generated results under adapt/')
    if (args.steps!=60 or tuple(args.seeds)!=SEEDS) and out==HERE/'adapt':
        raise ValueError('Keep pilot experiments outside the locked run')
    ids = args.ids or [f.stem for k in args.sets for f in sorted((HERE/'labels').glob(k+'???.npz' if k!='N' else 'N??.npz'))]
    if not ids or any(not (HERE/'labels'/(mid+'.npz')).exists() for mid in ids):
        raise ValueError('Missing or empty medium selection')
    torch.set_num_threads(1)
    for arch in args.arch:
        engine = Engine(arch,args.device,graph=not args.eager)
        for mid in ids:
            for control in args.controls:
                dest = out if control=='main' else out/'controls'/control
                res = run(engine,mid,dest,args.seeds,args.steps,control)
                print(arch, mid, control, round(res['elapsed_s'],3),
                      [round(v['normal']['med_s'],3) for v in res['validation']], flush=True)
        del engine


if __name__=='__main__':
    main()
