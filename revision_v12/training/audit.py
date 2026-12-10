"""Verify all 288 medium-family receipts; compile same-GPU paired B diagnostics."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run import ARCHS, CLOCK, IDS, REV, adapt, np
from seisstruct.runtime import atomic_bytes

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write_csv(path,rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path,buffer.getvalue().encode('utf-8-sig'))

def distribution(indices, truth, loss):
    diff = (indices - truth[:,None,:]) / 100.
    return dict(median_s=float(np.median(abs(diff))),p90_s=float(np.quantile(abs(diff),.9)),
                mae_s=float(np.mean(abs(diff))),signed_mean_s=float(np.mean(diff)),
                miss_gt_0p5=float(np.mean(abs(diff)>.5)),mean_point_loss=float(np.mean(loss)))

def audit(archs):
    medium_rows, summary, relative = [], [], []
    calibration = HERE.parent/'calibration/features.npz'
    calibration_max = {'X_A_velocity_grid':0.,'X_B_velocity_grid':0.}
    calibrated = None
    if calibration.exists():
        with np.load(calibration,allow_pickle=False) as z:
            calibrated={k:z[k] for k in (*calibration_max,'ids','Tindex_A_velocity','Tindex_B_velocity','Tpick_A_velocity','Tpick_B_velocity')}
    spectral_checked = False
    for arch in archs:
        for cohort in 'CX':
            collected = {k:[] for k in ['truth','continuous','full','masked','full_loss','masked_loss','shifts','pred_shift','noise_peak','near','noise_loss','template','constant']}
            label_changes = 0
            for mid in (m for m in IDS if m[0]==cohort):
                main = HERE/arch/(mid+'.npz')
                native = HERE/'edge'/arch/main.name
                head = read(main.with_suffix('.json'))
                edge = read(native.with_suffix('.json'))
                identity = head['spec']
                old = read((REV/'adapt'/arch/main.name).with_suffix('.json'))
                assert identity['parent_sha256']==old['spec']['parent_sha256']
                assert identity['steps']==60 and tuple(identity['seeds'])==tuple(adapt.SEEDS)
                assert identity['clock_shift_s']==CLOCK and identity['cuda_graph']
                assert adapt.sha256_file(main)==head['features_sha256']==edge['main_features_sha256']
                assert adapt.sha256_file(native)==edge['edge_scores_sha256']
                assert identity['runner_sha256']==adapt.sha256_file(HERE/'run.py')
                assert edge['edges_script_sha256']==adapt.sha256_file(HERE/'run_with_edges.py')
                assert identity['adapter_sha256']==adapt.sha256_file(adapt.__file__)
                assert dict.fromkeys(['F_A','F_B'],0.)==head['frozen_max_abs_difference']
                assert all(v==0 for v in head['parent_peak_changes'].values())
                with np.load(main,allow_pickle=False) as d, np.load(native,allow_pickle=False) as e, np.load(REV/'labels'/main.name,allow_pickle=False) as labels:
                    continuous = labels['p_time_s']
                    offset = d['offsets']
                    ep = offset + np.rint(100*(continuous+CLOCK)).astype(int)
                    op = offset + np.rint(100*continuous).astype(int)
                    np.testing.assert_array_equal(d['picks_A'].reshape(4,12),ep[::2])
                    np.testing.assert_array_equal(d['picks_B'].reshape(4,12),ep[1::2])
                    np.testing.assert_array_equal(d['picks_B'],e['picks_B'])
                    np.testing.assert_array_equal(d['pred_normal'],e['pred_full'])
                    assert d['history'].shape==(3,60) and np.isfinite(d['history']).all()
                    assert d['P'].shape==(3,295 if arch=='eqtransformer' else 95)
                    assert d['P_alt'].shape==(3,5,d['P'].shape[-1])
                    assert e['pred_masked'].shape==(4,48)
                    w = e['margin_samples'].item()
                    assert np.all(e['pred_masked']>=w) and np.all(e['pred_masked']<((6000 if arch=='eqtransformer' else 3001)-w))
                    move = int((ep-op).sum())
                    assert np.all((ep-op==0)|(ep-op==1)) and move==head['n_shifted_plus_one']
                    label_changes += move
                    if calibrated is not None and all(k in calibrated for k in (*calibration_max,'ids')):
                        pos = list(calibrated['ids']).index(mid)
                        for key in calibration_max:
                            raw_key = key[:3]
                            error = np.max(np.abs(calibrated[key][pos]-d[raw_key]))
                            np.testing.assert_allclose(calibrated[key][pos],d[raw_key],rtol=1.e-9,atol=1.e-9)
                            calibration_max[key]=max(calibration_max[key],float(error))
                        for q in ('A','B'):
                            np.testing.assert_array_equal(calibrated['Tindex_'+q+'_velocity'][pos],d['Tpick_'+q])
                            np.testing.assert_array_equal(calibrated['Tpick_'+q+'_velocity'][pos],d['Tpick_'+q]-CLOCK)
                        spectral_checked = True
                    items = dict(truth=e['picks_B'],continuous=100.*(continuous[1::2]+CLOCK).flatten()+offset[1::2].flatten(),
                                 full=e['pred_full'],masked=e['pred_masked'],
                                 full_loss=[v['full']['loss'] for v in edge['validation']],
                                 masked_loss=[v['masked']['loss'] for v in edge['validation']],
                                 shifts=d['shifts_B'],pred_shift=d['pred_shift'],noise_peak=d['pred_noise'],
                                 near=d['p_score_within_100ms'],noise_loss=[v['noise']['loss'] for v in head['validation']],
                                 template=float(head['controls']['position']['index']),
                                 constant=float(head['controls']['constant10']['index']))
                    for i,v in enumerate(head['validation']):
                        assert abs(items['full_loss'][i]-v['normal']['loss'])<1e-12
                        np.testing.assert_allclose(np.median(abs(e['pred_masked'][i]-e['picks_B']))/100.,edge['validation'][i]['masked']['med_s'])
                    for k,v in items.items():
                        collected[k].append(v)
                    medium_rows.append(dict(architecture=arch,medium=mid,clock_advance_A=head['n_shifted_plus_one_A'],
                        clock_advance_B=head['n_shifted_plus_one_B'],parent_F_A_change=head['frozen_max_abs_difference']['F_A'],
                        parent_F_B_change=head['frozen_max_abs_difference']['F_B'],features_sha256=head['features_sha256'],edge_sha256=edge['edge_scores_sha256']))
            assert label_changes=={'C':2476,'X':2439}[cohort]
            r={k:np.asarray(v) for k,v in collected.items()}
            for name,sl in [('parent',slice(0,1)),('adapted',slice(1,4))]:
                for bound in ('full','masked'):
                    metrics=distribution(r[bound][:,sl],r['truth'],r[bound+'_loss'][:,sl])
                    precise=distribution(r[bound][:,sl],r['continuous'],r[bound+'_loss'][:,sl])
                    summary.append(dict(architecture=arch,cohort=cohort,model=name,window=bound,
                        records=r['truth'].size,repeats=r[bound][:,sl].shape[1],**metrics,
                        continuous_median_s=precise['median_s'],continuous_mae_s=precise['mae_s']))
                dist = r['pred_shift'][:,sl] - r['full'][:,sl]
                shift = np.broadcast_to(r['shifts'][:,None,:],dist.shape)
                relative.append(dict(architecture=arch,cohort=cohort,model=name,
                     translation_slope=float(np.sum(dist*shift)/np.sum(shift*shift)),
                     translation_median_absolute_residual_s=float(np.median(np.abs(dist-shift))/100),
                     noise_gt_0p5=float((np.abs(r['noise_peak'][:,sl]-r['truth'][:,None])>50).mean()),
                     mean_p_score_within_100ms=float(r['near'][:,sl].mean()),
                     mean_noise_loss=float(np.mean(r['noise_loss'][:,sl]))))
            for kind in ('template','constant'):
                error=r[kind][:,None]-r['truth']
                losses=[read((HERE/arch/(mid+'.json')))['controls']['position' if kind=='template' else 'constant10']['loss']
                        for mid in IDS if mid[0]==cohort]
                summary.append(dict(architecture=arch,cohort=cohort,model=kind,window='full',records=error.size,repeats=1,
                       **distribution(r[kind][:,None,None],r['truth'],losses),
                       continuous_median_s=float(np.median(np.abs(r[kind][:,None]-r['continuous']))/100),
                       continuous_mae_s=float(np.mean(np.abs(r[kind][:,None]-r['continuous']))/100)))
    stem = '' if len(archs)==2 else '_'+archs[0]
    write_csv(HERE/('paired_B'+stem+'.csv'),summary)
    write_csv(HERE/('translation_noise'+stem+'.csv'),relative)
    write_csv(HERE/('medium_receipts'+stem+'.csv'),medium_rows)
    report=dict(architectures=list(archs),medium_family_pairs=len(medium_rows),adaptation_fits=3*len(medium_rows),
         calibrated_grid_spectral_crosscheck=spectral_checked,
         calibration_max_abs_difference=calibration_max if spectral_checked else None,
         clock_plusone_per_cohort={'C':2476,'X':2439},max_frozen_change=0,
         all_native_scores_computed_on_same_gpu_forward=True,
         source_sha256={n:adapt.sha256_file(HERE/n) for n in ['run.py','run_with_edges.py','audit.py']})
    adapt.atomic_json(HERE/('quality'+stem+'.json'),report)
    print(report,flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--arch',nargs='+',choices=ARCHS,default=ARCHS)
    audit(args.parse_args().arch)

