"""Refit the fixed-capacity readouts and recompute paired training-window statistics."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FAMILIES = ("eqtransformer", "phasenet")
SEEDS = ("20261115", "20261116", "20261117")


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def kernel(block, train):
    values = np.asarray(block, dtype=float)
    scale = values[train].std(axis=0)
    normalized = (values - values[train].mean(axis=0)) / np.where(scale > 1e-13, scale, 1.)
    return normalized @ normalized[train].T


def readout(gram, train, target):
    eigenvalues, vectors = np.linalg.eigh(gram[train])
    keep = np.flatnonzero(eigenvalues > max(1e-12, eigenvalues[-1]*1e-12))[-8:]
    scores = gram @ (vectors[:, keep] / np.sqrt(eigenvalues[keep]))
    fit = scores[train]
    intercept = target[train].mean()
    slopes = np.linalg.solve(fit.T @ fit + np.eye(len(keep)), fit.T @ (target[train] - intercept))
    return intercept + scores @ slopes


def stratified_interval(values, side, seed, draws):
    rng = np.random.default_rng(seed)
    # Preserve the original ordering of random draws: draw the whole first stratum, then the second.
    indices = []
    for stratum in sorted(set(side)):
        pool = np.flatnonzero(side == stratum)
        assert len(pool) == 12
        indices.append(rng.choice(pool, (draws, len(pool)), replace=True))
    samples = np.concatenate(indices, axis=1)
    return np.quantile(values[samples].mean(axis=1), [.025, .975]).tolist()


def compare(baseline, candidate, actual, side):
    before = np.abs(baseline - actual)
    after = np.abs(candidate - actual).mean(axis=0)
    delta = (before-after).reshape(24,3).mean(axis=1)
    def correct_order(values):
        return (np.diff(values.reshape(24,3), axis=1)>0).all(axis=1)
    was_ordered = correct_order(baseline)
    now_ordered = correct_order(candidate.mean(axis=0))
    return {"baseline_mae":float(before.mean()),"combined_mae":float(after.mean()),
            "gain":float(delta.mean()),"interval":stratified_interval(delta,side,20261208,4000),
            "geometries_improved":int((delta>0).sum()),
            "strict_order_baseline":int(was_ordered.sum()),"strict_order_combined":int(now_ordered.sum()),
            "ordering_lost":int((was_ordered & ~now_ordered).sum()),"ordering_gained":int((~was_ordered & now_ordered).sum())}


def model_checks():
    with np.load(DATA / "readout_inputs.npz", allow_pickle=False) as file:
        ids = file["medium_id"].tolist()
        expected = [f"{site}{r}{d}{c}" for site in "CX" for r in range(6) for d in range(4) for c in range(3)]
        assert ids == expected
        truth = np.tile([2.,5.,9.],48)
        train = np.arange(72)
        side = np.array([(r+d)%2 for r in range(6) for d in range(4)])
        results = {}
        blocks = {"waveform_summary":file["waveform_summary"],"frozen_phasenet":file["frozen_phasenet"]}
        for arch in FAMILIES:
            updates = file[f"{arch}_updates"]
            weights = [kernel(updates[:,i],train) for i in range(len(SEEDS))]
            for base_name, block in blocks.items():
                base = kernel(block,train)
                baseline = readout(base,train,truth)[72:]
                joint = np.stack([readout(base+w,train,truth)[72:] for w in weights])
                results[f"{base_name}+{arch}"] = compare(baseline,joint,truth[72:],side)
            heldout = [r for r in rows("centered_oof.csv") if r["arch"]==arch]
            assert len(heldout)==72 and len({r["mid"] for r in heldout})==72
            diffs = []
            for fold in range(6):
                selected = [r for r in heldout if int(r["fold"])==fold]
                test = np.array([ids.index(r["mid"]) for r in selected])
                assert len(set(ids[i][:3] for i in test))==4 and len(test)==12
                tr = np.setdiff1d(train,test)
                wave = kernel(blocks["waveform_summary"],tr)
                solo = readout(wave,tr,truth)[test]
                combined = np.stack([readout(wave+kernel(updates[:,i],tr),tr,truth)[test] for i in range(3)])
                np.testing.assert_allclose(solo,[float(r["solo"]) for r in selected],atol=1e-7,rtol=0)
                archived = [[float(r[s]) for r in selected] for s in SEEDS]
                np.testing.assert_allclose(combined,archived,atol=1e-7,rtol=0)
                diffs.extend(np.abs(solo-truth[test])-np.abs(combined-truth[test]).mean(axis=0))
            results[f"centered_oof_{arch}"] = float(np.mean(diffs))
    return results


def window_checks():
    groups = defaultdict(dict)
    centres = {}
    for row in rows("training_windows.csv"):
        key = (row["geometry"],int(row["repetition"]),int(row["host"]),int(row["donor"]))
        assert row["arm"] not in groups[key] and int(row["direction_sign"])==np.sign(key[3]-key[2])
        groups[key][row["arm"]] = float(row["w_only"])
        centres[key[0]] = float(row["center_x_km"])
    assert len(groups)==96 and all(len(v)==8 for v in groups.values())
    contrasts = {"candidate_adjacent":("s","adj"),"candidate_self":("s","self"),"adjacent_self":("adj","self"),
                 "candidate_other_path":("s","wrong"),"fixed_normalization":("fixed_s","fixed_adj")}
    results = {}
    signs = Counter()
    geometries = sorted(centres)
    side = np.array([centres[g] for g in geometries])
    for label,(left,right) in contrasts.items():
        by_geometry = defaultdict(list)
        for (geometry,rep,host,donor),arms in groups.items():
            delta = (arms[left]-arms[right])*np.sign(donor-host)
            by_geometry[geometry].append(delta)
            if label=="candidate_adjacent":
                distance = abs(arms[right]-donor)-abs(arms[left]-donor)
                signs[(int(np.sign(delta)),int(np.sign(distance)))] += 1
        means = np.array([np.mean(by_geometry[g]) for g in geometries])
        assert all(len(by_geometry[g])==4 for g in geometries)
        stats = {"mean":float(means.mean()),"interval_4000":stratified_interval(means,side,20261209,4000),
                 "positive_geometries":int((means>0).sum())}
        if label=="candidate_adjacent":
            stats["interval_200000"] = stratified_interval(means,side,20261209,200000)
            lower = [stratified_interval(means,side,s,4000)[0] for s in range(100)]
            stats["nonpositive_lower_bounds_100_seeds"] = int(np.count_nonzero(np.array(lower)<=0))
        results[label] = stats
    results["directional_sign_vs_distance_gain_sign"] = {f"{d},{a}":signs[d,a] for d,a in [(1,1),(1,-1),(-1,1),(-1,-1)]}
    example = groups[("X02",0,9,5)]
    results["X02_rep0_host9_donor5"] = {"adjacent":example["adj"],"candidate":example["s"]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Optional destination for results (JSON).")
    parser.add_argument("--check",action="store_true",help="Compare with the supplied numerical reference.")
    args = parser.parse_args()
    results = {"readouts":model_checks(),"training_windows":window_checks()}
    if args.check:
        reference = json.loads((HERE / "reference_results.json").read_text(encoding="utf-8"))
        def verify(actual, expected, location):
            if isinstance(expected, dict):
                if actual.keys() != expected.keys():
                    raise ValueError(f"Result keys differ at {location}")
                for key in expected:
                    verify(actual[key], expected[key], location + "/" + key)
            else:
                np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0, err_msg=location)
        verify(results, reference, "results")
    report = json.dumps(results,indent=2,allow_nan=False)
    if args.output:
        args.output.write_text(report+"\n",encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

