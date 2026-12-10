"""Main grid with paired full-window and native-blinding scores, single GPU backend.

From phase_structure_v4 run revision_20261208/.runtime/python.exe -X utf8 -u
revision_v12/training/run_with_edges.py --arch all. Each native score is taken
from the same forward pass as its corresponding archived full-window score.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run
from run import adapt, np, torch

class PairedScores:
    def __init__(self, engine):
        self.engine = engine
        left,right = engine.model._seisstruct_contract['blinding_samples']
        deployed = engine.model.default_args.get('blinding', engine.model._annotate_args['blinding'][1])
        if [left,right] != list(deployed) or left != right:
            raise ValueError(f'Unexpected model annotation mask {deployed}')
        self.margin = left

    def __getattr__(self,key):
        return getattr(self.engine,key)

    def begin(self):
        self.count = 0
        self.normal = []

    def infer(self,x):
        result = self.engine.infer(x)
        if self.count in (1,4,7,10):
            self.normal.append(result[0])
        self.count += 1
        return result

    def save(self, target, payload, receipt):
        if self.count != 13 or len(self.normal) != 4:
            raise ValueError('The original inference order has changed')
        w = self.margin
        with np.load(target, allow_pickle=False) as data:
            truth = data['picks_B']
            full = data['pred_normal']
        assert min(truth)>=w and max(truth)<self.engine.samples-w
        stats = []
        masked = []
        maximum = []
        for i,prob in enumerate(self.normal):
            np.testing.assert_array_equal(prob.argmax(-1), full[i])
            cut = prob[:,w:-w]
            index = cut.argmax(-1)
            masked.append(index+w)
            maximum.append(cut[np.arange(len(truth)),index])
            stats.append(dict(full=adapt.score(prob,truth),masked=adapt.score(cut,truth-w)))
        adapt.atomic_npz(payload, picks_B=truth, pred_full=full, pred_masked=np.array(masked),
                         peak_masked=np.array(maximum), margin_samples=np.array(w),
                         seeds=np.array([-1,*adapt.SEEDS]))
        adapt.atomic_json(receipt, dict(medium=target.stem, architecture=self.arch, margin_samples=w,
                           rule='same CUDA forward, mask each end; argmax on eligible samples; masked loss on eligible samples',
                           observations='B, 48 records per medium; rows parent and 3 archived batch orders',
                           main_features_sha256=adapt.sha256_file(target),
                           edge_scores_sha256=adapt.sha256_file(payload), validation=stats,
                           edges_script_sha256=adapt.sha256_file(__file__)))
        self.normal.clear()

def collect(engine, mid):
    target = HERE/engine.arch/(mid+'.npz')
    payload = HERE/'edge'/engine.arch/(mid+'.npz')
    receipt = payload.with_suffix('.json')
    engine.begin()
    if receipt.exists():
        rec = json.loads(receipt.read_text(encoding='utf8'))
        if (rec['main_features_sha256']!=adapt.sha256_file(target)
            or rec['edge_scores_sha256']!=adapt.sha256_file(payload)
            or rec['edges_script_sha256']!=adapt.sha256_file(__file__)):
            raise ValueError(f'Corrupt edge result: {target}')
        run.work(engine,mid)
        return
    if target.with_suffix('.json').exists():
        run.work(engine,mid)
        # Recover edge scores from identically regenerated fits for completed records.
        # Temporary outputs belong to this replay; the original checkpoint stays intact.
        with TemporaryDirectory(prefix='check_',dir=HERE) as transient:
            try:
                run.HERE = Path(transient)
                run.work(engine,mid)
                with np.load(target,allow_pickle=False) as original, np.load(run.HERE/engine.arch/target.name,allow_pickle=False) as replay:
                    assert original.files == replay.files
                    for key in original.files:
                        np.testing.assert_array_equal(original[key],replay[key],err_msg=key)
            finally:
                run.HERE = HERE
    else:
        run.work(engine,mid)
    engine.save(target,payload,receipt)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch',choices=['all',*run.ARCHS],required=True)
    args = parser.parse_args()
    if args.arch=='all':
        for arch in run.ARCHS:
            subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--arch',arch],check=True)
    else:
        torch.set_num_threads(1)
        wrapped = PairedScores(adapt.Engine(args.arch,'cuda',graph=True))
        for mid in run.IDS:
            collect(wrapped,mid)

