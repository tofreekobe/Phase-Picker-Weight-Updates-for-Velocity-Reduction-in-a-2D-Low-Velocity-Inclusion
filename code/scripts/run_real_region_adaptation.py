"""Conservative CEED NC north/south regional adaptation experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import scripts.dataset_io as dataset_io
from seisstruct.models import (
    load_model,
    model_contract,
    p_loss,
    prepare_input,
    trainable_parameters,
)
from seisstruct.necessity import (
    aligned_wave_shape,
    aggregate_physical_features,
    transparent_waveform_features,
    weight_block_features,
)
from seisstruct.runtime import (
    RunStore,
    atomic_bytes,
    atomic_json,
    atomic_npz,
    code_fingerprint,
    set_determinism,
    sha256_file,
)
from seisstruct.sparc import random_pair_labels
REGIONS = ("NC_geographic_north", "NC_geographic_south")
REGION_TARGET = {REGIONS[0]: 0, REGIONS[1]: 1}
MODEL_SEEDS = tuple(20261109 + 101 * index for index in range(8))
TRAIN_STEPS = 200
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
READER_COMPONENTS = 4
READER_ALPHA = 1.0
CONTROL_REPEATS = 500
TEST_CROP_SEED = 20261109 + 7000
SUBSET_FRACTION = 0.75


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def _full_loss(model, prepared: torch.Tensor, picks: np.ndarray, device: str) -> float:
    losses = []
    weights = []
    for start in range(0, len(picks), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(picks))
        with torch.no_grad():
            loss = p_loss(
                model,
                prepared[start:stop].to(device),
                torch.as_tensor(picks[start:stop], dtype=torch.float32, device=device),
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite regional validation loss")
        losses.append(float(loss.detach().cpu()))
        weights.append(stop - start)
    return float(np.average(losses, weights=weights))


def _frozen_representation(model, prepared: torch.Tensor, device: str) -> np.ndarray:
    values = []
    captured = {}

    def hook(_module, _inputs, output):
        captured["value"] = output

    handle = model.down_branch[4][1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            for start in range(0, prepared.shape[0], BATCH_SIZE):
                model(prepared[start:start + BATCH_SIZE].to(device))
                response = captured.pop("value")
                values.append(
                    torch.cat(
                        [
                            response.mean(dim=-1),
                            response.std(dim=-1, unbiased=False),
                        ],
                        dim=1,
                    ).detach().cpu().numpy()
                )
    finally:
        handle.remove()
    return np.concatenate(values, axis=0).mean(axis=0)


def _crop(full_wave: np.ndarray, p_sample: float, seed: int) -> tuple[np.ndarray, int, int]:
    p_sample = float(p_sample)
    npts = 3001
    lo = max(0, int(math.ceil(p_sample - 2200)))
    hi = min(full_wave.shape[1] - npts, int(math.floor(p_sample - 500)))
    if lo > hi:
        raise ValueError("Insufficient context for randomized P crop")
    rng = np.random.default_rng(seed)
    start = int(rng.integers(lo, hi + 1))
    crop = np.asarray(full_wave[:, start:start + npts], dtype=np.float32)
    pick = int(round(p_sample - start))
    if not np.isfinite(crop).all() or not 500 <= pick <= 2200:
        raise ValueError("Invalid regional crop or adjusted P")
    return crop, pick, start


def _load_full_waveforms(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    values = {}
    for row_number, row in rows.iterrows():
        values[str(row.record_id)] = dataset_io.load_waveform(row)
    return values


def _cropped_arrays(
    rows: pd.DataFrame,
    full_waves: dict[str, np.ndarray],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    waves = []
    picks = []
    starts = []
    for row in rows.itertuples(index=False):
        wave, pick, start = _crop(full_waves[row.record_id], row.p_sample, seed)
        waves.append(wave)
        picks.append(pick)
        starts.append(start)
    return np.stack(waves), np.asarray(picks, dtype=np.int64), starts


def _aggregate_wave_features(waves: np.ndarray, picks: np.ndarray) -> np.ndarray:
    waves4 = waves[:, None, :, :]
    picks2 = picks[:, None]
    physical = transparent_waveform_features(waves4, picks2)
    aligned = aligned_wave_shape(waves4, picks2)
    return np.concatenate([aggregate_physical_features(physical), aligned], axis=0)


def _metadata_features(rows: pd.DataFrame, snr_values: np.ndarray) -> np.ndarray:
    values = np.column_stack(
        [
            rows.magnitude.to_numpy(dtype=float),
            rows.distance_km.to_numpy(dtype=float),
            rows.event_depth_km.to_numpy(dtype=float),
            snr_values,
        ]
    )
    return np.concatenate([np.median(values, axis=0), np.std(values, axis=0)], axis=0)


def _sample_seed_subset(
    matched_pool: pd.DataFrame,
    model_seed: int,
    bins: list[str],
) -> pd.DataFrame:
    selected = []
    for cell_index, (cell, group) in enumerate(matched_pool.groupby(bins, sort=True)):
        north = group[group.region == REGIONS[0]]
        south = group[group.region == REGIONS[1]]
        available = min(len(north), len(south))
        if available == 0:
            continue
        take = max(1, int(math.floor(SUBSET_FRACTION * available)))
        state = model_seed + 1000 * cell_index
        selected.append(north.sample(take, random_state=state))
        selected.append(south.sample(take, random_state=state + 500000))
    result = pd.concat(selected, ignore_index=True)
    counts = result.groupby("region").size()
    if counts.get(REGIONS[0], 0) != counts.get(REGIONS[1], 0):
        raise RuntimeError("Per-seed matched subset has unequal regional counts")
    return result


def _fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_components: int,
    ridge_alpha: float,
) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    train = (x_train - mean) / scale
    test = (x_test - mean) / scale
    _, _, vt = np.linalg.svd(train, full_matrices=False)
    components = min(n_components, vt.shape[0], vt.shape[1])
    train = train @ vt[:components].T
    test = test @ vt[:components].T
    projected_mean = train.mean(axis=0)
    projected_scale = train.std(axis=0)
    projected_scale[projected_scale == 0] = 1.0
    train = (train - projected_mean) / projected_scale
    test = (test - projected_mean) / projected_scale
    target = 2.0 * y_train - 1.0
    coefficient = np.linalg.solve(
        train.T @ train + ridge_alpha * np.eye(train.shape[1]),
        train.T @ target,
    )
    return test @ coefficient


def _model_level_cv(
    features: dict[str, np.ndarray],
    labels: np.ndarray,
    seed_pairs: np.ndarray,
    n_components: int = READER_COMPONENTS,
) -> dict:
    predictions = np.full(len(labels), np.nan)
    folds = []
    for held_seed in sorted(set(seed_pairs.tolist())):
        test = seed_pairs == held_seed
        train = ~test
        scores = _fit_predict(
            np.asarray(features["all"])[train],
            labels[train],
            np.asarray(features["all"])[test],
            n_components,
            READER_ALPHA,
        )
        probability = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
        predictions[test] = probability
        predicted = (probability >= 0.5).astype(int)
        folds.append(
            {
                "held_out_seed_pair": int(held_seed),
                "targets": labels[test].tolist(),
                "probabilities": probability.tolist(),
                "correct": (predicted == labels[test]).tolist(),
            }
        )
    predicted = (predictions >= 0.5).astype(int)
    north = labels == 0
    south = labels == 1
    balanced_accuracy = 0.5 * (
        float(np.mean(predicted[north] == labels[north]))
        + float(np.mean(predicted[south] == labels[south]))
    )
    return {
        "balanced_accuracy": balanced_accuracy,
        "probabilities": predictions,
        "targets": labels,
        "folds": folds,
        "n_components": n_components,
        "ridge_alpha": READER_ALPHA,
    }


def _per_record_loss(model, prepared: torch.Tensor, picks: np.ndarray, device: str) -> np.ndarray:
    values = []
    with torch.no_grad():
        for start in range(0, len(picks), BATCH_SIZE):
            batch_x = prepared[start:start + BATCH_SIZE].to(device)
            batch_p = torch.as_tensor(
                picks[start:start + BATCH_SIZE], dtype=torch.float32, device=device
            )
            output = model(batch_x)
            p = output[:, 1, :].clamp(1e-7, 1 - 1e-7)
            target = torch.exp(
                -0.5
                * (
                    (
                        torch.arange(batch_x.shape[-1], device=device)[None, :]
                        - batch_p[:, None]
                    )
                    / 10.0
                )
                ** 2
            )
            loss = -10.0 * target * torch.log(p) - (1.0 - target) * torch.log1p(-p)
            values.append(loss.mean(dim=1).detach().cpu().numpy())
    return np.concatenate(values, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit-run", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    audit_run = root / "runs" / args.audit_run
    audit_path = audit_run / "analysis/record_audit.csv"
    index_path = root / "data/indices/ceed_nc_geographic_matched.csv"
    index = pd.read_csv(index_path, encoding="utf-8-sig")
    audit = pd.read_csv(audit_path, encoding="utf-8-sig")
    merged = index.merge(
        audit[["record_id", "snr_db"]],
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    if merged.snr_db.isna().any():
        raise RuntimeError("Regional index and audit identities do not match")

    train = merged[merged.split == "train"].copy()
    train["magnitude_bin"] = pd.cut(
        train.magnitude, [-10, 0, 1, 2, 3, 4, 10]
    ).astype(str)
    train["distance_km_bin"] = pd.cut(
        train.distance_km, [0, 20, 50, 100, 200, 1000]
    ).astype(str)
    train["event_depth_km_bin"] = pd.cut(
        train.event_depth_km, [-10, 0, 5, 10, 20, 40, 1000]
    ).astype(str)
    train["snr_bin"] = pd.cut(
        train.snr_db, [-100, -5, 0, 10, 20, 30, 100]
    ).astype(str)
    bins = ["magnitude_bin", "distance_km_bin", "event_depth_km_bin", "snr_bin"]
    selected = []
    selection_rows = []
    for cell, group in train.groupby(bins, sort=True):
        north = group[group.region == REGIONS[0]]
        south = group[group.region == REGIONS[1]]
        count = min(len(north), len(south))
        if count == 0:
            continue
        selected_north = north.sample(count, random_state=20261109)
        selected_south = south.sample(count, random_state=20261109)
        selected.extend([selected_north, selected_south])
        selection_rows.append(
            {
                **dict(zip(bins, cell)),
                "north_available": len(north),
                "south_available": len(south),
                "matched_each": count,
            }
        )
    matched_pool = pd.concat(selected, ignore_index=True)
    counts = matched_pool.groupby("region").size().to_dict()
    if counts.get(REGIONS[0], 0) != counts.get(REGIONS[1], 0):
        raise RuntimeError("SNR-matched regional training counts differ")

    validation = merged[merged.split == "validation"].copy()
    test = merged[merged.split == "test"].copy()
    contract = model_contract(root, "phasenet")
    script = Path(__file__).resolve()
    input_paths = [
        index_path,
        audit_path,
        audit_run / "run_manifest.json",
        root / contract["weight_path"],
        root / contract["metadata_path"],
        script,
    ]
    config = {
        "purpose": "S-PARC extension E3B: conservative real-region adaptation",
        "version": "e3b-v1",
        "audit_run": audit_run.name,
        "regions": list(REGIONS),
        "model_seeds": list(MODEL_SEEDS),
        "steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "reader_components": READER_COMPONENTS,
        "reader_alpha": READER_ALPHA,
        "control_repeats": CONTROL_REPEATS,
        "matching_bins": bins,
        "subset_fraction": SUBSET_FRACTION,
        "model_seed_subsets": True,
        "test_crop_seed": TEST_CROP_SEED,
        "input_hashes": {
            str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
            for path in input_paths
        },
    }
    identity = hashlib.sha256(
        json.dumps(
            {"config": config, "src": code_fingerprint(root)},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:10]
    run_id = f"sparc_extension_20261109_e3b_{identity}"
    store = RunStore(root, run_id, config)
    store.status(
        execution="running",
        scope="SNR-matched regional adaptation",
        matched_pool_records_per_region=int(counts[REGIONS[0]]),
    )
    full_waves = _load_full_waveforms(pd.concat([matched_pool, validation], ignore_index=True))
    template = load_model(root, "phasenet", "cpu")
    metric_rows = []
    feature_rows = []
    subset_membership_rows = []
    feature_store = {}

    for model_seed in MODEL_SEEDS:
        feature_store[model_seed] = {}
        seed_subset = _sample_seed_subset(matched_pool, model_seed, bins)
        for region_index, region in enumerate(REGIONS):
            training_rows = seed_subset[seed_subset.region == region].reset_index(drop=True)
            validation_rows = validation[validation.region == region].reset_index(drop=True)
            seed = model_seed + region_index
            for record_id in training_rows.record_id:
                subset_membership_rows.append(
                    {
                        "model_seed": model_seed,
                        "region": region,
                        "record_id": record_id,
                    }
                )
            unit_id = f"adapt_{model_seed}_{region_index}"
            unit = store.path / "units" / f"model_{model_seed}" / region
            if store.unit_complete(unit_id):
                arrays = _load_npz(unit / "adaptation.npz")
                metrics = json.loads(
                    (unit / "metrics.json").read_text(encoding="utf-8")
                )
                feature_store[model_seed][region] = {
                    "B-wave": arrays["wave_features"],
                    "B-frozen": arrays["frozen_representation"],
                    "W-delta": arrays["weight_features"],
                    "Metadata": arrays["metadata_features"],
                }
                metric_rows.append(
                    {
                        "model_seed": model_seed,
                        "crop_seed": seed,
                        "region": region,
                        "n_train": len(training_rows),
                        "n_validation": len(validation_rows),
                        "parent_validation_loss": metrics["parent_validation_loss"],
                        "adapted_validation_loss": metrics["adapted_validation_loss"],
                        "loss_improvement": metrics["loss_improvement"],
                    }
                )
                continue
            train_waves, train_picks, train_starts = _cropped_arrays(
                training_rows, full_waves, seed
            )
            validation_waves, validation_picks, _ = _cropped_arrays(
                validation_rows, full_waves, seed + 10000
            )
            parent = load_model(root, "phasenet", args.device)
            prepared_train = prepare_input(parent, torch.from_numpy(train_waves)).to(args.device)
            prepared_validation = prepare_input(
                parent, torch.from_numpy(validation_waves)
            ).to(args.device)
            frozen = _frozen_representation(parent, prepared_train, args.device)
            parent_loss = _full_loss(parent, prepared_validation, validation_picks, args.device)
            parent_state = {
                name: value.detach().cpu().clone()
                for name, value in parent.state_dict().items()
            }
            del parent
            torch.cuda.empty_cache()

            set_determinism(seed)
            adapted = load_model(root, "phasenet", args.device)
            selected_parameters = trainable_parameters(adapted)
            optimizer = torch.optim.Adam(
                [parameter for _, parameter in selected_parameters], lr=LEARNING_RATE
            )
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(train_picks))
            cursor = 0
            history = []
            started = time.monotonic()
            for step in range(1, TRAIN_STEPS + 1):
                collected = []
                while len(collected) < BATCH_SIZE:
                    if cursor == len(order):
                        order = rng.permutation(len(train_picks))
                        cursor = 0
                    take = min(BATCH_SIZE - len(collected), len(order) - cursor)
                    collected.extend(order[cursor:cursor + take].tolist())
                    cursor += take
                indices = np.asarray(collected, dtype=np.int64)
                optimizer.zero_grad(set_to_none=True)
                loss = p_loss(
                    adapted,
                    prepared_train[indices],
                    torch.as_tensor(
                        train_picks[indices], dtype=torch.float32, device=args.device
                    ),
                )
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite regional loss: {region}/{model_seed}/{step}")
                loss.backward()
                for _, parameter in selected_parameters:
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise RuntimeError(
                            f"Nonfinite regional gradient: {region}/{model_seed}/{step}"
                        )
                optimizer.step()
                history.append({"step": step, "loss": float(loss.detach().cpu())})
            adapted_loss = _full_loss(
                adapted, prepared_validation, validation_picks, args.device
            )
            adapted_state = adapted.state_dict()
            weight_features = weight_block_features(parent_state, adapted_state)
            wave_features = _aggregate_wave_features(train_waves, train_picks)
            metadata_features = _metadata_features(training_rows, training_rows.snr_db.to_numpy())
            feature_store[model_seed][region] = {
                "B-wave": wave_features,
                "B-frozen": frozen,
                "W-delta": weight_features,
                "Metadata": metadata_features,
            }
            feature_rows.append(
                {
                    "model_seed": model_seed,
                    "crop_seed": seed,
                    "region": region,
                    "n_train": len(training_rows),
                    "n_validation": len(validation_rows),
                    "parent_validation_loss": parent_loss,
                    "adapted_validation_loss": adapted_loss,
                    "loss_improvement": parent_loss - adapted_loss,
                }
            )
            names = [name for name, _ in selected_parameters]
            arrays = {
                "weight_features": weight_features,
                "frozen_representation": frozen,
                "wave_features": wave_features,
                "metadata_features": metadata_features,
                "parameter_names": np.asarray(names),
                "training_starts": np.asarray(train_starts),
                "region": np.asarray(region),
                "model_seed": np.asarray(model_seed),
            }
            for index, name in enumerate(names):
                arrays[f"parent_{index:02d}"] = parent_state[name].numpy()
                arrays[f"adapted_{index:02d}"] = adapted_state[name].detach().cpu().numpy()
                arrays[f"delta_{index:02d}"] = (
                    adapted_state[name].detach().cpu() - parent_state[name]
                ).numpy()
            atomic_npz(unit / "adaptation.npz", **arrays)
            metrics = {
                "region": region,
                "model_seed": model_seed,
                "crop_seed": seed,
                "steps": TRAIN_STEPS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "parent_validation_loss": parent_loss,
                "adapted_validation_loss": adapted_loss,
                "loss_improvement": parent_loss - adapted_loss,
                "elapsed_seconds": time.monotonic() - started,
                "history": history,
            }
            atomic_json(unit / "metrics.json", metrics)
            with store.lock():
                store.commit_unit(
                    unit_id,
                    [unit / "adaptation.npz", unit / "metrics.json"],
                    {
                        "region": region,
                        "model_seed": model_seed,
                        "steps": TRAIN_STEPS,
                        "learning_rate": LEARNING_RATE,
                    },
                )
            del adapted, optimizer, prepared_train, prepared_validation
            torch.cuda.empty_cache()

    labels = []
    seed_pair_ids = []
    route_vectors = {route: [] for route in ("B-wave", "B-frozen", "W-delta", "Metadata", "B-wave+W")}
    for seed_index, model_seed in enumerate(MODEL_SEEDS):
        for region_index, region in enumerate(REGIONS):
            features = feature_store[model_seed][region]
            labels.append(REGION_TARGET[region])
            seed_pair_ids.append(seed_index)
            for route in route_vectors:
                if route == "B-wave+W":
                    vector = np.concatenate([features["B-wave"], features["W-delta"]])
                else:
                    vector = features[route]
                route_vectors[route].append(np.asarray(vector, dtype=np.float64))
    labels = np.asarray(labels, dtype=np.int64)
    seed_pair_ids = np.asarray(seed_pair_ids, dtype=np.int64)
    route_results = {}
    route_prediction_rows = []
    control_rows = []
    for route, vectors in route_vectors.items():
        matrix = np.stack(vectors)
        result = _model_level_cv({"all": matrix}, labels, seed_pair_ids)
        route_results[route] = {
            "balanced_accuracy": result["balanced_accuracy"],
            "n_components": result["n_components"],
            "ridge_alpha": result["ridge_alpha"],
        }
        for fold in result["folds"]:
            for region_index, region in enumerate(REGIONS):
                route_prediction_rows.append(
                    {
                        "route": route,
                        "held_out_seed_pair": fold["held_out_seed_pair"],
                        "region": region,
                        "target": REGION_TARGET[region],
                        "probability_south": fold["probabilities"][region_index],
                    }
                )
        controls = []
        for control_seed in range(CONTROL_REPEATS):
            control_labels = random_pair_labels(
                [f"seed-{value}" for value in seed_pair_ids], control_seed
            )
            control = _model_level_cv({"all": matrix}, control_labels, seed_pair_ids)
            controls.append(control["balanced_accuracy"])
        controls = np.asarray(controls, dtype=float)
        route_results[route].update(
            {
                "control_mean": float(controls.mean()),
                "control_q95": float(np.quantile(controls, 0.95)),
                "selectivity": float(result["balanced_accuracy"] - controls.mean()),
            }
        )
        control_rows.append(
            {
                "route": route,
                "true_balanced_accuracy": result["balanced_accuracy"],
                "control_mean": float(controls.mean()),
                "control_q95": float(np.quantile(controls, 0.95)),
                "n_controls": CONTROL_REPEATS,
            }
        )
    write_csv(
        store.path / "analysis/model_metrics.csv",
        feature_rows,
        [
            "model_seed",
            "crop_seed",
            "region",
            "n_train",
            "n_validation",
            "parent_validation_loss",
            "adapted_validation_loss",
            "loss_improvement",
        ],
    )
    write_csv(
        store.path / "analysis/model_level_predictions.csv",
        route_prediction_rows,
        ["route", "held_out_seed_pair", "region", "target", "probability_south"],
    )
    write_csv(
        store.path / "analysis/model_level_controls.csv",
        control_rows,
        ["route", "true_balanced_accuracy", "control_mean", "control_q95", "n_controls"],
    )
    write_csv(
        store.path / "analysis/matched_training_cells.csv",
        selection_rows,
        [
            "magnitude_bin",
            "distance_km_bin",
            "event_depth_km_bin",
            "snr_bin",
            "north_available",
            "south_available",
            "matched_each",
        ],
    )
    write_csv(
        store.path / "analysis/model_training_membership.csv",
        subset_membership_rows,
        ["model_seed", "region", "record_id"],
    )
    atomic_json(
        store.path / "analysis/route_results.json",
        route_results,
    )

    test_protocol = {
        "frozen_before_test": True,
        "test_seed": TEST_CROP_SEED,
        "metric": "mean Gaussian P-label loss; lower is better",
        "comparison": "within-model own-region minus cross-region test-set loss",
        "claim_boundary": "regional consistency, not geological causality",
    }
    atomic_json(store.path / "analysis/test_protocol.json", test_protocol)
    full_waves.update(_load_full_waveforms(test))
    test_arrays = {}
    for region in REGIONS:
        rows = test[test.region == region].reset_index(drop=True)
        waves, picks, starts = _cropped_arrays(rows, full_waves, TEST_CROP_SEED)
        test_arrays[region] = {
            "rows": rows,
            "waves": waves,
            "picks": picks,
            "starts": starts,
        }
    preprocessing_model = load_model(root, "phasenet", "cpu")
    prepared_test = {
        region: prepare_input(
            preprocessing_model,
            torch.from_numpy(test_arrays[region]["waves"]),
        )
        for region in REGIONS
    }
    del preprocessing_model
    test_rows = []
    for model_seed in MODEL_SEEDS:
        for region_index, own_region in enumerate(REGIONS):
            unit = store.path / "units" / f"model_{model_seed}" / own_region / "adaptation.npz"
            arrays = _load_npz(unit)
            model = load_model(root, "phasenet", args.device)
            names = [str(value) for value in arrays["parameter_names"]]
            state = model.state_dict()
            for index, name in enumerate(names):
                state[name] = torch.as_tensor(
                    arrays[f"adapted_{index:02d}"],
                    dtype=state[name].dtype,
                    device=args.device,
                )
            model.load_state_dict(state, strict=True)
            model.eval()
            evaluation = {}
            for test_region in REGIONS:
                payload = test_arrays[test_region]
                losses = _per_record_loss(
                    model,
                    prepared_test[test_region],
                    payload["picks"],
                    args.device,
                )
                evaluation[test_region] = float(losses.mean())
            cross_region = REGIONS[1 - region_index]
            test_rows.append(
                {
                    "model_seed": model_seed,
                    "trained_region": own_region,
                    "test_region_north_loss": evaluation[REGIONS[0]],
                    "test_region_south_loss": evaluation[REGIONS[1]],
                    "own_region_loss": evaluation[own_region],
                    "cross_region_loss": evaluation[cross_region],
                    "cross_minus_own_loss": evaluation[cross_region]
                    - evaluation[own_region],
                }
            )
            del model
            torch.cuda.empty_cache()
    write_csv(
        store.path / "analysis/regional_test_behavior.csv",
        test_rows,
        [
            "model_seed",
            "trained_region",
            "test_region_north_loss",
            "test_region_south_loss",
            "own_region_loss",
            "cross_region_loss",
            "cross_minus_own_loss",
        ],
    )
    behavior_summary = {
        region: {
            "mean_cross_minus_own_loss": float(
                np.mean(
                    [
                        row["cross_minus_own_loss"]
                        for row in test_rows
                        if row["trained_region"] == region
                    ]
                )
            ),
            "seed_values": [
                row["cross_minus_own_loss"]
                for row in test_rows
                if row["trained_region"] == region
            ],
        }
        for region in REGIONS
    }

    figures = plot_region_results(route_results, test_rows, store.path / "figures")
    summary = {
        "run_id": store.path.name,
        "model_seeds": list(MODEL_SEEDS),
        "matched_pool_records_per_region": int(counts[REGIONS[0]]),
        "per_seed_training_records_per_region": sorted(
            {
                int(row["n_train"])
                for row in feature_rows
                if row["region"] == REGIONS[0]
            }
        ),
        "subset_fraction": SUBSET_FRACTION,
        "unmatched_training_records_per_region": 685,
        "route_results": route_results,
        "test_behavior": behavior_summary,
        "claim_boundary": (
            "Geographic north/south is not a geological truth label. The regional "
            "fingerprint experiment tests representation and adaptation behavior "
            "without identifying subsurface structure."
        ),
    }
    atomic_json(store.path / "analysis/summary.json", summary)
    with store.lock():
        store.commit_unit(
            "regional_model_metrics",
            [store.path / "analysis/model_metrics.csv"],
            {"models": len(feature_rows)},
        )
        store.commit_unit(
            "regional_route_analysis",
            [
                store.path / "analysis/model_level_predictions.csv",
                store.path / "analysis/model_level_controls.csv",
                store.path / "analysis/matched_training_cells.csv",
                store.path / "analysis/model_training_membership.csv",
                store.path / "analysis/route_results.json",
            ],
            {"seeds": len(MODEL_SEEDS), "controls": CONTROL_REPEATS},
        )
        store.commit_unit(
            "regional_test_behavior",
            [
                store.path / "analysis/test_protocol.json",
                store.path / "analysis/regional_test_behavior.csv",
                store.path / "analysis/summary.json",
            ],
            {"test_seed": TEST_CROP_SEED},
        )
        store.commit_unit(
            "regional_figures",
            figures,
            {"scope": "regional diagnostic figures"},
        )
        store.status(
            execution="completed",
            acceptance="reviewed_extension",
            models=len(feature_rows),
            matched_pool_records_per_region=int(counts[REGIONS[0]]),
            subset_fraction=SUBSET_FRACTION,
        )
        store.handoff(
            "# E3B handoff\n\n"
            f"- Run: `{store.path.name}`\n"
            f"- Models: {len(feature_rows)}\n"
            f"- SNR/metadata-matched pool per region: {counts[REGIONS[0]]}\n"
            f"- Independent per-seed subset fraction: {SUBSET_FRACTION}\n"
            "- Geographic labels and mostly disjoint stations prevent a geological claim.\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def plot_region_results(route_results: dict, test_rows: list[dict], output: Path) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    routes = ["B-wave", "B-frozen", "W-delta", "Metadata", "B-wave+W"]
    values = [route_results[route]["balanced_accuracy"] for route in routes]
    axes[0].bar(np.arange(len(routes)), values, color=["#2F6B8F", "#72B7B2", "#D17A22", "#8C8C8C", "#5B7F4B"])
    axes[0].axhline(0.5, color="#B64342", lw=0.8, ls=":")
    axes[0].set_xticks(np.arange(len(routes)), routes, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Leave-one-seed-pair balanced accuracy")
    axes[0].set_title("Model-level regional fingerprint", fontsize=7)

    for region, color in zip(REGIONS, ("#2F6B8F", "#A35B66")):
        subset = [row for row in test_rows if row["trained_region"] == region]
        axes[1].scatter(
            [row["own_region_loss"] for row in subset],
            [row["cross_region_loss"] for row in subset],
            color=color,
            label=region.replace("NC_geographic_", ""),
            s=18,
            edgecolors="white",
            linewidths=0.5,
        )
    bounds = [
        min(min(row["own_region_loss"], row["cross_region_loss"]) for row in test_rows),
        max(max(row["own_region_loss"], row["cross_region_loss"]) for row in test_rows),
    ]
    axes[1].plot(bounds, bounds, color="#777777", lw=0.8, ls="--")
    axes[1].set_xlabel("Own-region test P loss")
    axes[1].set_ylabel("Cross-region test P loss")
    axes[1].set_title("Regional behavior consistency", fontsize=7)
    axes[1].legend(frameon=False, fontsize=5.5)
    for axis in axes:
        axis.tick_params(labelsize=5.5)
        axis.spines["right"].set_visible(False)
        axis.spines["top"].set_visible(False)
    paths = []
    for extension, options in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        path = output / f"E3_region_fingerprint.{extension}"
        fig.savefig(path, facecolor="white", **options)
        paths.append(path)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    main()
