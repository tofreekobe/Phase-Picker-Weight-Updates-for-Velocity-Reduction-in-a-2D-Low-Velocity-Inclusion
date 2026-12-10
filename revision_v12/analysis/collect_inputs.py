"""Gather compact arrays for readout replication; no model is fitted here."""
import argparse
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V12 = HERE.parent
OLD = V12.parent / 'revision_20261208'
IDS = [f'{area}{i}{j}{k}' for area in 'CX' for i in range(6) for j in range(4) for k in range(3)]
ARCHS = ('eqtransformer', 'phasenet')
LEGACY_COLUMNS = ['P', 'W', 'F_A', 'F_B', 'seeds', 'X_A', 'X_B', 'Tpick_A', 'T_A', 'U_A']
NEW_COLUMNS = ['P', 'W', 'F_A', 'F_B', 'seeds']


def collect_training(arch, clock):
    path = OLD / 'adapt' if clock == 'array' else V12 / 'training'
    cols = LEGACY_COLUMNS if clock == 'array' else NEW_COLUMNS
    data = {key: [] for key in cols}
    for mid in IDS:
        with np.load(path / arch / (mid + '.npz'), allow_pickle=False) as archive:
            for key in cols:
                data[key].append(archive[key])
    data = {key: np.stack(items) for key, items in data.items()}
    assert np.all(data['seeds'] == data['seeds'][0])
    data['seeds'] = data['seeds'][0]
    assert data['P'].shape == (144, 3, {'eqtransformer': 295, 'phasenet': 95}[arch])
    assert all(np.isfinite(a).all() for a in data.values())
    np.savez_compressed(HERE / f'{arch}_{clock}.npz', ids=IDS, **data)


def legacy_reference():
    data = np.load(OLD / 'record_features/kernels.npz')
    np.testing.assert_array_equal(data['ids'], IDS)
    np.savez_compressed(HERE / 'old_trace_kernels.npz', ids=IDS, record=data['record_K'], measures=data['measures_K'])
    predictions = []
    for arch in ARCHS:
        with (OLD/'results/locked'/arch/'predictions.csv').open(encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                if row['regime'] == 'shift' and row['route'] in ('XA', 'P', 'XA+P'):
                    predictions.append((arch, row['medium'], int(row['seed']), row['route'], float(row['pred_contrast_pp'])))
    with (HERE/'v11_reference.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('arch','medium','seed','route','prediction'))
        writer.writerows(predictions)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--clock', choices=('array','velocity'), required=True)
    parser.add_argument('--arch', choices=ARCHS)
    args = parser.parse_args()
    for family in (args.arch,) if args.arch else ARCHS:
        collect_training(family, args.clock)
    if args.clock == 'array':
        legacy_reference()

