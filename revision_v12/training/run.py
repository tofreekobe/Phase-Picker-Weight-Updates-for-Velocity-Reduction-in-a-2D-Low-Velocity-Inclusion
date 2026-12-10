"""Physical-clock A-only adaptation. Run with the original embedded Python runtime."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = ROOT / 'revision_20261208'
sys.path.insert(0, str(REV))
import adapt
import numpy as np
import torch

CLOCK = 0.0025
ARCHS = ('phasenet', 'eqtransformer')
IDS = [f'{prefix}{r}{z}{c}' for prefix in 'CX' for r in range(6) for z in range(4) for c in range(3)]


def work(engine, mid):
    tic = time.monotonic()
    arch = engine.arch
    folder = HERE / arch
    target = folder / f'{mid}.npz'
    receipt = target.with_suffix('.json')
    frozen = REV / 'adapt' / arch / target.name
    old_receipt = json.loads(frozen.with_suffix('.json').read_text(encoding='utf8'))
    spec = dict(medium_id=mid, architecture=arch, clock_shift_s=CLOCK, steps=60,
                seeds=list(adapt.SEEDS), lr=adapt.LEARNING_RATE, batch_size=adapt.BATCH_SIZE,
                old_features_sha256=old_receipt['features_sha256'], adapter_sha256=adapt.sha256_file(adapt.__file__),
                runner_sha256=adapt.sha256_file(__file__), parent_sha256=engine.model._seisstruct_contract['weight_sha256'],
                torch=str(torch.__version__), numpy=np.__version__, cuda_graph=engine.use_graph)
    if receipt.exists():
        rec = json.loads(receipt.read_text(encoding='utf8'))
        if rec['spec'] != spec or adapt.sha256_file(target) != rec['features_sha256']:
            raise ValueError(f'Run identity or digest mismatch for {arch}/{mid}')
        return
    assert adapt.sha256_file(frozen) == spec['old_features_sha256']
    raw, shift, times, wh, lh = adapt.inputs(mid)
    assert wh == old_receipt['spec']['waveform_sha256'] and lh == old_receipt['spec']['labels_sha256']
    assert spec['parent_sha256'] == old_receipt['spec']['parent_sha256']
    assert spec['adapter_sha256'] == old_receipt['spec']['script_sha256']
    data = adapt.windows(raw, shift, times + CLOCK, adapt.reference()[0], mid, 10.)
    expected = data['offsets'] + np.rint((times + CLOCK) * 100).astype(np.int32)
    np.testing.assert_array_equal(data['picks'], expected)
    arrays = dict(offsets=data['offsets'], noise_scale=adapt.reference()[0], seeds=np.array(adapt.SEEDS),
                  source_ids=np.array(adapt.SOURCES), receiver_ids=np.array(adapt.RECEIVERS))
    for name, row in [('A', adapt.A), ('B', adapt.B)]:
        waves = data['waves'][row,:,:,:3001]
        picks = expected[row]
        arrays['picks_'+name] = picks.flatten()
        arrays['T_'+name] = times[row].flatten()
        arrays['Tpick_'+name] = (picks - data['offsets'][row]).flatten()/100.
        props = adapt.aggregate_physical_features(adapt.transparent_waveform_features(waves, picks))
        arrays['X_'+name] = np.r_[props, adapt.aligned_wave_shape(waves,picks)]
        arrays['U_'+name] = adapt.aligned_wave_shape(waves,data['offsets'][row]+200)
    width = engine.samples
    def record(key, row):
        return data[key][row,:,:,:width].reshape(48,3,width)
    xb = record('waves', adapt.B)
    rng = np.random.default_rng(adapt.seed64('move|20261208|'+mid))
    shifts = rng.permutation(np.repeat([-200,200],24))
    arrays['shifts_B'] = shifts
    a = adapt.preprocess(engine.model, record('waves',adapt.A))
    b = {k:adapt.preprocess(engine.model,v) for k,v in [
        ('normal', xb), ('shift', adapt.move(xb, shifts)), ('noise', record('noise', adapt.B))]}
    p = torch.as_tensor(arrays['picks_A'],device=engine.device,dtype=torch.long)
    truth = arrays['picks_B']
    engine.reset()
    arrays['F_A'] = engine.infer(a)[1]
    metrics, blocks, projections, histories = [], [], [], []
    indices, peaks = {k:[] for k in b}, {k:[] for k in b}
    near = []
    for seed in (None, *adapt.SEEDS):
        if seed is not None:
            histories.append(engine.fit(a,p,seed,60))
            state = engine.export()
            blocks.append(state['weight_features'])
            projections.append(adapt.projected(arch,state))
        diag = dict(seed=seed)
        probabilities = {}
        for key, x in b.items():
            prob, f = engine.infer(x)
            idx = prob.argmax(axis=-1)
            indices[key].append(idx)
            peaks[key].append(prob[np.arange(len(idx)),idx])
            if key == 'normal':
                near.append(prob[np.arange(len(truth))[:,None],truth[:,None]+np.arange(-10,11)].max(axis=1))
                if seed is None:
                    arrays['F_B'] = f
            probabilities[key] = prob
            diag[key] = adapt.score(prob, truth+shifts if key=='shift' else truth)
        diag['translation'] = adapt.shift_score(probabilities['normal'], probabilities['shift'], shifts)
        metrics.append(diag)
    for key in b:
        arrays['pred_'+key], arrays['peak_'+key] = np.array(indices[key]), np.array(peaks[key])
    profiles = np.asarray(projections)
    arrays.update(W=np.array(blocks), P=profiles[:,0,:], P_alt=profiles[:,1:,:], history=np.array(histories),
                  p_score_within_100ms=np.asarray(near))
    with np.load(frozen, allow_pickle=False) as prev:
        for key in ('seeds','shifts_B','offsets','noise_scale','T_A','T_B','U_A','U_B','source_ids','receiver_ids'):
            np.testing.assert_array_equal(arrays[key], prev[key], err_msg=key)
        fdiff = {k:float(np.max(np.abs(arrays[k]-prev[k]))) for k in ('F_A','F_B')}
        parent_peaks = {k:int((arrays['pred_'+k][0] != prev['pred_'+k][0]).sum()) for k in b}
        advance = np.r_[arrays['picks_A']-prev['picks_A'], arrays['picks_B']-prev['picks_B']]
    if np.any((advance != 0) & (advance != 1)) or not all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind=='f'):
        raise ValueError(f'Invalid corrected labels or features: {mid}')
    controls = {}
    for key,curve in [('position', adapt.empirical_template(arrays['picks_A'],width)),
                      ('constant10', np.exp(-.5*((np.arange(width)-1000)/10.)**2))]:
        controls[key] = adapt.score(np.broadcast_to(curve,(48,width)), truth)
        controls[key]['index'] = int(curve.argmax())
    adapt.atomic_npz(target, **arrays)
    rec = dict(spec=spec, waveform_sha256=wh, label_sha256=lh, reference_sha256=list(adapt.reference()[1:]),
               features_sha256=adapt.sha256_file(target), frozen_max_abs_difference=fdiff,
               parent_peak_changes=parent_peaks, n_shifted_plus_one=int(advance.sum()),
               n_shifted_plus_one_A=int(advance[:48].sum()), n_shifted_plus_one_B=int(advance[48:].sum()),
               controls=controls, validation=metrics, elapsed_s=round(time.monotonic()-tic,3))
    adapt.atomic_json(receipt, rec)
    print(arch,mid,rec['elapsed_s'],fdiff,parent_peaks,flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--arch',required=True,choices=ARCHS)
    args.add_argument('--ids',nargs='+',choices=IDS)
    options = args.parse_args()
    torch.set_num_threads(1)
    eng = adapt.Engine(options.arch, 'cuda', graph=True)
    for mid in options.ids or IDS:
        work(eng, mid)

