"""Run multi-seed P controls and depth-resolved A-layer interventions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from seisstruct.models import (
    load_model,
    model_contract,
    p_loss,
    prepare_input,
    trainable_parameters,
)
from seisstruct.necessity import (
    route_readout,
    weight_block_features,
)
from seisstruct.runtime import (
    RunStore,
    atomic_json,
    atomic_npz,
    atomic_bytes,
    code_fingerprint,
    set_determinism,
    sha256_file,
)
from seisstruct.sparc import (
    mean_absolute_distance,
    phase_probability_with_sites,
    random_pair_labels,
    relative_restoration,
    shifted_activations,
)


SOURCE_RUN = "necessity_20261108_v2_f3e598b66b"
TRAIN_SOURCE_IDS = ("S01", "S03", "S05", "S07")
VALIDATION_SOURCE_INDICES = (1, 3, 5, 7)
PATCH_SHIFTS = (7, 19, 37, 73)
CONTROL_SEEDS = 500
TRAINING_SEEDS = (20261108, 20261110, 20261111)
STEPS = 60
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
READER_COMPONENTS = 8
READER_ALPHA = 1.0

PATCH_SITES = {
    "encoder_shallow": "encoder.1",
    "encoder_deep": "encoder.3",
    "bottleneck": "encoder.4",
    "skip_shallow": "skip.1",
    "skip_deep": "skip.2",
    "decoder_mid": "decoder.1",
    "decoder_final": "decoder.3",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def _full_loss(model, prepared: torch.Tensor, picks: np.ndarray, device: str) -> float:
    values = []
    weights = []
    for start in range(0, len(picks), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(picks))
        batch_x = prepared[start:stop].to(device)
        batch_p = torch.as_tensor(picks[start:stop], dtype=torch.float32, device=device)
        with torch.no_grad():
            value = p_loss(model, batch_x, batch_p)
        if not torch.isfinite(value):
            raise RuntimeError("Nonfinite validation loss")
        values.append(float(value.detach().cpu()))
        weights.append(stop - start)
    return float(np.average(values, weights=weights))


def _load_training_arrays(root: Path, medium_id: str, template_model):
    noise_path = root / "runs" / SOURCE_RUN / "units" / f"noise_{medium_id}" / "noisy_waveforms.npz"
    simulation_path = (
        root / "runs" / SOURCE_RUN / "units" / f"simulate_{medium_id}" / "waveforms.npz"
    )
    with np.load(noise_path, allow_pickle=False) as data:
        waves = data["noisy_waveforms_enz_m_s"]
    with np.load(simulation_path, allow_pickle=False) as data:
        source_ids = [str(value) for value in data["source_ids"]]
        p_samples = data["p_samples"]
    train_indices = np.asarray([source_ids.index(value) for value in TRAIN_SOURCE_IDS])
    train_waves = waves[train_indices].reshape(-1, 3, waves.shape[-1])
    train_picks = p_samples[train_indices].reshape(-1)
    validation_waves = waves[list(VALIDATION_SOURCE_INDICES)].reshape(-1, 3, waves.shape[-1])
    validation_picks = p_samples[list(VALIDATION_SOURCE_INDICES)].reshape(-1)
    prepared_train = prepare_input(
        template_model, torch.from_numpy(train_waves.astype(np.float32))
    )
    prepared_validation = prepare_input(
        template_model, torch.from_numpy(validation_waves.astype(np.float32))
    )
    return prepared_train, train_picks, prepared_validation, validation_picks


def _adaptation_path(root: Path, store: RunStore, seed: int, medium_id: str) -> Path:
    if seed == TRAINING_SEEDS[0]:
        return root / "runs" / SOURCE_RUN / "units" / f"adapt_{medium_id}" / "adaptation.npz"
    return store.path / "units" / f"seed_{seed}" / f"adapt_{medium_id}" / "adaptation.npz"


def _adaptation_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _parent_and_selected(root: Path, device: str):
    parent = load_model(root, "phasenet", device=device)
    selected = trainable_parameters(parent)
    parent_state = {
        name: value.detach().cpu().clone()
        for name, value in parent.state_dict().items()
    }
    return parent, selected, parent_state


def _train_one(
    root: Path,
    store: RunStore,
    seed: int,
    medium_id: str,
    device: str,
    template_model,
) -> dict[str, np.ndarray]:
    unit_id = f"adapt_seed_{seed}_{medium_id}"
    unit = store.path / "units" / f"seed_{seed}" / f"adapt_{medium_id}"
    if store.unit_complete(unit_id):
        return _adaptation_arrays(unit / "adaptation.npz")

    prepared_train, train_picks, prepared_validation, validation_picks = _load_training_arrays(
        root, medium_id, template_model
    )
    set_determinism(seed)
    parent, selected_parent, parent_state = _parent_and_selected(root, device)
    parent_loss = _full_loss(parent, prepared_validation, validation_picks, device)
    del parent, selected_parent

    set_determinism(seed)
    adapted = load_model(root, "phasenet", device=device)
    selected = trainable_parameters(adapted)
    optimizer = torch.optim.Adam(
        [parameter for _, parameter in selected], lr=LEARNING_RATE
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_picks))
    cursor = 0
    history = []
    started = time.monotonic()
    for step in range(1, STEPS + 1):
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
        batch_x = prepared_train[indices].to(device)
        batch_p = torch.as_tensor(train_picks[indices], dtype=torch.float32, device=device)
        loss = p_loss(adapted, batch_x, batch_p)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {seed}/{medium_id}/{step}")
        loss.backward()
        for _, parameter in selected:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Nonfinite gradient for {seed}/{medium_id}/{step}")
        optimizer.step()
        history.append(
            {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "batch_indices": indices.tolist(),
            }
        )
    adapted_loss = _full_loss(adapted, prepared_validation, validation_picks, device)
    adapted_state = adapted.state_dict()
    weight_features = weight_block_features(parent_state, adapted_state)
    names = [name for name, _ in selected]

    arrays = {
        "weight_features": weight_features,
        "parameter_names": np.asarray(names),
        "training_seed": np.asarray(seed),
        "medium_id": np.asarray(medium_id),
    }
    for index, name in enumerate(names):
        arrays[f"parent_{index:02d}"] = parent_state[name].numpy()
        arrays[f"adapted_{index:02d}"] = adapted_state[name].detach().cpu().numpy()
        arrays[f"delta_{index:02d}"] = (
            adapted_state[name].detach().cpu() - parent_state[name]
        ).numpy()
    atomic_npz(unit / "adaptation.npz", **arrays)
    metrics = {
        "training_seed": seed,
        "medium_id": medium_id,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "training_sources": list(TRAIN_SOURCE_IDS),
        "validation_source_indices": list(VALIDATION_SOURCE_INDICES),
        "n_train_records": int(len(train_picks)),
        "n_validation_records": int(len(validation_picks)),
        "parent_validation_loss": parent_loss,
        "adapted_validation_loss": adapted_loss,
        "loss_improvement": parent_loss - adapted_loss,
        "elapsed_seconds": time.monotonic() - started,
        "parameter_updates": STEPS,
        "shared_selected_tensors": names,
        "selected_parameter_scalars": int(sum(parameter.numel() for _, parameter in selected)),
        "history": history,
    }
    atomic_json(unit / "metrics.json", metrics)
    with store.lock():
        store.commit_unit(
            unit_id,
            [unit / "adaptation.npz", unit / "metrics.json"],
            {
                "training_seed": seed,
                "medium_id": medium_id,
                "steps": STEPS,
                "learning_rate": LEARNING_RATE,
            },
        )
    del adapted, optimizer
    torch.cuda.empty_cache()
    return arrays


def collect_seed_features(
    root: Path,
    store: RunStore,
    medium_ids: list[str],
    device: str,
    template_model,
) -> tuple[dict[int, dict[str, dict[str, np.ndarray]]], list[dict]]:
    by_seed = {}
    metric_rows = []
    for seed in TRAINING_SEEDS:
        by_seed[seed] = {}
        for medium_id in medium_ids:
            if seed == TRAINING_SEEDS[0]:
                arrays = _adaptation_arrays(_adaptation_path(root, store, seed, medium_id))
                metrics_path = (
                    root / "runs" / SOURCE_RUN / "units" / f"adapt_{medium_id}" / "metrics.json"
                )
                metrics = load_json(metrics_path)
            else:
                arrays = _train_one(root, store, seed, medium_id, device, template_model)
                metrics = load_json(
                    store.path / "units" / f"seed_{seed}" / f"adapt_{medium_id}" / "metrics.json"
                )
            by_seed[seed][medium_id] = arrays
            metric_rows.append(
                {
                    "training_seed": seed,
                    "medium_id": medium_id,
                    "parent_validation_loss": metrics["parent_validation_loss"],
                    "adapted_validation_loss": metrics["adapted_validation_loss"],
                    "loss_improvement": metrics["loss_improvement"],
                    "elapsed_seconds": metrics["elapsed_seconds"],
                }
            )
    return by_seed, metric_rows


def route_analysis(
    base_features,
    by_seed: dict[int, dict[str, dict[str, np.ndarray]]],
    medium_ids: list[str],
    output: Path,
) -> tuple[list[dict], list[dict], list[dict]]:
    physical = base_features["physical_features"]
    wave = np.concatenate([physical, base_features["wave_shape"]], axis=1)
    frozen = base_features["frozen_representation"]
    labels = base_features["target"].astype(np.int64)
    pairs = base_features["pair_ids"].astype(str)
    splits = base_features["split"].astype(str)
    metrics_rows = []
    prediction_rows = []
    selectivity_rows = []
    control_rows = []
    control_labels = {seed: random_pair_labels(pairs, seed) for seed in range(CONTROL_SEEDS)}

    for training_seed in TRAINING_SEEDS:
        weight = np.stack(
            [by_seed[training_seed][medium_id]["weight_features"] for medium_id in medium_ids]
        )
        routes = {
            "B-wave": wave,
            "B-frozen": frozen,
            "W-delta": weight,
            "B-wave+W": np.concatenate([wave, weight], axis=1),
        }
        primary = {}
        for route, values in routes.items():
            result = route_readout(
                values,
                labels,
                pairs,
                splits,
                n_components=READER_COMPONENTS,
                ridge_alpha=READER_ALPHA,
            )
            primary[route] = result
            for scope, metric_key in (
                ("discovery_cv", "discovery_metrics"),
                ("confirmation", "confirmation_metrics"),
            ):
                metrics_rows.append(
                    {
                        "training_seed": training_seed,
                        "route": route,
                        "scope": scope,
                        **result[metric_key],
                    }
                )
            discovery_indices = np.flatnonzero(splits == "discovery")
            confirmation_indices = np.flatnonzero(splits == "confirmation")
            for indices, probabilities, scope in (
                (
                    discovery_indices,
                    result["discovery_probability"],
                    "discovery_cv",
                ),
                (
                    confirmation_indices,
                    result["confirmation_probability"],
                    "confirmation",
                ),
            ):
                for row_index, probability in zip(indices, probabilities):
                    prediction_rows.append(
                        {
                            "training_seed": training_seed,
                            "route": route,
                            "scope": scope,
                            "medium_id": base_features["medium_ids"][row_index],
                            "pair_id": pairs[row_index],
                            "target": int(labels[row_index]),
                            "probability": float(probability),
                        }
                    )

        for control_seed in range(CONTROL_SEEDS):
            for route, values in routes.items():
                result = route_readout(
                    values,
                    control_labels[control_seed],
                    pairs,
                    splits,
                    n_components=READER_COMPONENTS,
                    ridge_alpha=READER_ALPHA,
                )
                control_rows.append(
                    {
                        "training_seed": training_seed,
                        "control_seed": control_seed,
                        "route": route,
                        "discovery_ba": result["discovery_metrics"]["balanced_accuracy"],
                        "confirmation_ba": result["confirmation_metrics"]["balanced_accuracy"],
                        "confirmation_auc": result["confirmation_metrics"]["auc"],
                    }
                )

        for route, result in primary.items():
            true_value = result["confirmation_metrics"]["balanced_accuracy"]
            route_controls = np.asarray(
                [
                    row["confirmation_ba"]
                    for row in control_rows
                    if row["training_seed"] == training_seed and row["route"] == route
                ]
            )
            selectivity_rows.append(
                {
                    "training_seed": training_seed,
                    "route": route,
                    "true_balanced_accuracy": true_value,
                    "control_mean": float(route_controls.mean()),
                    "control_q95": float(np.quantile(route_controls, 0.95)),
                    "selectivity": float(true_value - route_controls.mean()),
                    "above_q95": bool(true_value > np.quantile(route_controls, 0.95)),
                    "n_controls": CONTROL_SEEDS,
                }
            )
    write_csv(
        output / "route_metrics_by_seed.csv",
        metrics_rows,
        [
            "training_seed",
            "route",
            "scope",
            "balanced_accuracy",
            "auc",
            "brier",
            "log_loss",
        ],
    )
    write_csv(
        output / "route_predictions_by_seed.csv",
        prediction_rows,
        [
            "training_seed",
            "route",
            "scope",
            "medium_id",
            "pair_id",
            "target",
            "probability",
        ],
    )
    write_csv(
        output / "p_controls_by_seed.csv",
        control_rows,
        [
            "training_seed",
            "control_seed",
            "route",
            "discovery_ba",
            "confirmation_ba",
            "confirmation_auc",
        ],
    )
    write_csv(
        output / "p_selectivity_by_seed.csv",
        selectivity_rows,
        [
            "training_seed",
            "route",
            "true_balanced_accuracy",
            "control_mean",
            "control_q95",
            "selectivity",
            "above_q95",
            "n_controls",
        ],
    )
    return metrics_rows, prediction_rows, selectivity_rows


def _load_adapted_model(root: Path, store: RunStore, seed: int, medium_id: str, device: str):
    model = load_model(root, "phasenet", device=device)
    arrays = _adaptation_arrays(_adaptation_path(root, store, seed, medium_id))
    names = [str(value) for value in arrays["parameter_names"]]
    state = model.state_dict()
    for index, name in enumerate(names):
        candidate = torch.as_tensor(
            arrays[f"adapted_{index:02d}"], dtype=state[name].dtype, device=device
        )
        if tuple(candidate.shape) != tuple(state[name].shape):
            raise ValueError(f"Adapted tensor mismatch: {seed}/{medium_id}/{name}")
        state[name] = candidate
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _validation_inputs(root: Path, medium_id: str, template_model) -> torch.Tensor:
    path = root / "runs" / SOURCE_RUN / "units" / f"noise_{medium_id}" / "noisy_waveforms.npz"
    with np.load(path, allow_pickle=False) as data:
        waves = data["noisy_waveforms_enz_m_s"][list(VALIDATION_SOURCE_INDICES)].reshape(
            -1, 3, 3001
        )
    return prepare_input(template_model, torch.from_numpy(waves.astype(np.float32)))


def _bootstrap_mean(
    values: np.ndarray,
    pair_ids: list[str],
    *,
    iterations: int = 4000,
    seed: int = 20261109,
) -> dict:
    values = np.asarray(values, dtype=float)
    pairs = np.asarray(pair_ids, dtype=object)
    unique = np.asarray(sorted(set(pair_ids)), dtype=object)
    rng = np.random.default_rng(seed)
    sampled_means = []
    for _ in range(iterations):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(pairs == pair) for pair in sampled])
        sampled_means.append(float(values[indices].mean()))
    return {
        "mean": float(values.mean()),
        "interval_90": [
            float(np.quantile(sampled_means, 0.05)),
            float(np.quantile(sampled_means, 0.95)),
        ],
        "iterations": iterations,
        "resampling_unit": "whole confirmation pair",
    }


def circuit_analysis(
    root: Path,
    store: RunStore,
    base_features,
    medium_ids: list[str],
    device: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    pairs = base_features["pair_ids"].astype(str)
    splits = base_features["split"].astype(str)
    confirmation_pairs = sorted(set(pairs[splits == "confirmation"]))
    template_model = load_model(root, "phasenet", device)  # preprocessing contract only
    inputs = {
        medium_id: _validation_inputs(root, medium_id, template_model).to(device)
        for medium_id in medium_ids
    }
    del template_model
    torch.cuda.empty_cache()

    rows = []
    summary_rows = []
    for seed in TRAINING_SEEDS:
        models = {
            medium_id: _load_adapted_model(root, store, seed, medium_id, device)
            for medium_id in medium_ids
        }
        for pair_index, pair in enumerate(confirmation_pairs):
            next_pair = confirmation_pairs[(pair_index + 1) % len(confirmation_pairs)]
            for target_family, input_family in (("C", "F"), ("F", "C")):
                target_model_id = f"{pair}_{target_family}"
                base_model_id = f"{pair}_{input_family}"
                input_medium = f"{pair}_{input_family}"
                target_model = models[target_model_id]
                base_model = models[base_model_id]
                cross_model = models[f"{next_pair}_{target_family}"]
                current_input = inputs[input_medium]
                target_probability, target_sites = phase_probability_with_sites(
                    target_model, current_input, capture=True
                )
                base_probability, _ = phase_probability_with_sites(
                    base_model, current_input, capture=True
                )
                _, cross_sites = phase_probability_with_sites(
                    cross_model, current_input, capture=True
                )
                baseline_distance = mean_absolute_distance(
                    target_probability, base_probability
                )
                for site_label, site in PATCH_SITES.items():
                    target_activation = target_sites[site]
                    true_probability, _ = phase_probability_with_sites(
                        base_model, current_input, {site: target_activation}
                    )
                    true_restoration = relative_restoration(
                        target_probability, base_probability, true_probability
                    )
                    shifted_restorations = []
                    for shifted in shifted_activations(target_activation, PATCH_SHIFTS):
                        shifted_probability, _ = phase_probability_with_sites(
                            base_model, current_input, {site: shifted}
                        )
                        shifted_restorations.append(
                            relative_restoration(
                                target_probability,
                                base_probability,
                                shifted_probability,
                            )
                        )
                    cross_probability, _ = phase_probability_with_sites(
                        base_model, current_input, {site: cross_sites[site]}
                    )
                    cross_restoration = relative_restoration(
                        target_probability, base_probability, cross_probability
                    )
                    rows.append(
                        {
                            "training_seed": seed,
                            "site_label": site_label,
                            "site": site,
                            "pair_id": pair,
                            "direction": f"{target_family}->{input_family}",
                            "input_medium": input_medium,
                            "base_probability_distance": baseline_distance,
                            "true_restoration": true_restoration,
                            "shifted_restoration_mean": float(np.mean(shifted_restorations)),
                            "cross_pair_restoration": cross_restoration,
                            "true_minus_shifted": true_restoration
                            - float(np.mean(shifted_restorations)),
                            "true_minus_cross_pair": true_restoration - cross_restoration,
                        }
                    )
        del models
        torch.cuda.empty_cache()

    for seed in TRAINING_SEEDS:
        for site_label in PATCH_SITES:
            subset = [
                row
                for row in rows
                if row["training_seed"] == seed and row["site_label"] == site_label
            ]
            pair_ids = [row["pair_id"] for row in subset]
            true_cross = np.asarray([row["true_minus_cross_pair"] for row in subset])
            true_shift = np.asarray([row["true_minus_shifted"] for row in subset])
            true_mean = float(np.mean([row["true_restoration"] for row in subset]))
            cross_mean = float(np.mean([row["cross_pair_restoration"] for row in subset]))
            shifted_mean = float(np.mean([row["shifted_restoration_mean"] for row in subset]))
            cross_boot = _bootstrap_mean(true_cross, pair_ids)
            shift_boot = _bootstrap_mean(true_shift, pair_ids)
            summary_rows.append(
                {
                    "training_seed": seed,
                    "site_label": site_label,
                    "site": PATCH_SITES[site_label],
                    "n_direction_pair_measurements": len(subset),
                    "mean_true_restoration": true_mean,
                    "mean_shifted_restoration": shifted_mean,
                    "mean_cross_pair_restoration": cross_mean,
                    "mean_true_minus_shifted": float(true_shift.mean()),
                    "true_minus_shifted_ci90_low": shift_boot["interval_90"][0],
                    "true_minus_shifted_ci90_high": shift_boot["interval_90"][1],
                    "mean_true_minus_cross_pair": float(true_cross.mean()),
                    "true_minus_cross_ci90_low": cross_boot["interval_90"][0],
                    "true_minus_cross_ci90_high": cross_boot["interval_90"][1],
                    "specificity_supported": bool(
                        true_mean > 0 and cross_boot["interval_90"][0] > 0
                    ),
                    "time_control_supported": bool(
                        true_mean > 0 and shift_boot["interval_90"][0] > 0
                    ),
                }
            )

    site_stability = []
    for site_label in PATCH_SITES:
        subset = [row for row in summary_rows if row["site_label"] == site_label]
        site_stability.append(
            {
                "site_label": site_label,
                "site": PATCH_SITES[site_label],
                "mean_true_minus_cross_pair": float(
                    np.mean([row["mean_true_minus_cross_pair"] for row in subset])
                ),
                "min_true_minus_cross_ci90_low": float(
                    min(row["true_minus_cross_ci90_low"] for row in subset)
                ),
                "seeds_specificity_supported": int(
                    sum(row["specificity_supported"] for row in subset)
                ),
                "mean_true_minus_shifted": float(
                    np.mean([row["mean_true_minus_shifted"] for row in subset])
                ),
                "min_true_minus_shifted_ci90_low": float(
                    min(row["true_minus_shifted_ci90_low"] for row in subset)
                ),
                "seeds_time_control_supported": int(
                    sum(row["time_control_supported"] for row in subset)
                ),
            }
        )
    return rows, summary_rows, site_stability


def plot_diagnostics(
    predictions: list[dict],
    selectivity: list[dict],
    site_summary: list[dict],
    output: Path,
) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)

    pairs = sorted(
        {
            row["pair_id"]
            for row in predictions
            if row["route"] == "W-delta" and row["scope"] == "confirmation"
        }
    )
    seed_values = sorted({row["training_seed"] for row in predictions})
    matrix = np.full((len(pairs), len(seed_values)), np.nan)
    for row in predictions:
        if row["route"] != "W-delta" or row["scope"] != "confirmation":
            continue
        matrix[pairs.index(row["pair_id"]), seed_values.index(row["training_seed"])] = row[
            "probability"
        ]
    image = axes[0].imshow(matrix, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    axes[0].set_xticks(range(len(seed_values)), [str(value) for value in seed_values])
    axes[0].set_yticks(range(len(pairs)), pairs)
    axes[0].set_xlabel("Adaptation seed")
    axes[0].set_title("W-Δθ: P(F), confirmation pairs", fontsize=7)
    colorbar = fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.03)
    colorbar.ax.tick_params(labelsize=5.5)
    colorbar.set_label("P(F)", fontsize=6)

    for route, marker in (("W-delta", "o"), ("B-wave+W", "s")):
        subset = [row for row in selectivity if row["route"] == route]
        axes[1].plot(
            [row["training_seed"] for row in subset],
            [row["selectivity"] for row in subset],
            marker=marker,
            label=route,
            lw=1,
            ms=4,
        )
    axes[1].axhline(0, color="#777777", lw=0.7, ls=":")
    axes[1].set_xticks(seed_values)
    axes[1].set_xlabel("Adaptation seed")
    axes[1].set_ylabel("True BA − control mean")
    axes[1].set_title("P selectivity across seeds", fontsize=7)
    axes[1].legend(frameon=False, fontsize=5.5)

    labels = list(PATCH_SITES)
    y = np.arange(len(labels))
    for seed_index, seed in enumerate(TRAINING_SEEDS):
        subset = {row["site_label"]: row for row in site_summary if row["training_seed"] == seed}
        estimates = [subset[label]["mean_true_minus_cross_pair"] for label in labels]
        low = [subset[label]["true_minus_cross_ci90_low"] for label in labels]
        high = [subset[label]["true_minus_cross_ci90_high"] for label in labels]
        offset = (seed_index - 1) * 0.16
        for yi, estimate, lo, hi in zip(y, estimates, low, high):
            axes[2].plot([lo, hi], [yi + offset, yi + offset], color="#555555", lw=0.8)
            axes[2].plot(estimate, yi + offset, marker="o", ms=3.5, label=f"seed {seed}" if yi == 0 else None)
    axes[2].axvline(0, color="#B64342", lw=0.7, ls=":")
    axes[2].set_yticks(y, labels)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Same-pair − cross-pair restoration")
    axes[2].set_title("Site-resolved A specificity", fontsize=7)
    axes[2].legend(frameon=False, fontsize=5, loc="lower right")
    for axis in axes:
        axis.tick_params(labelsize=5.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    paths = []
    for extension, options in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        path = output / f"E1_multiseed_circuit.{extension}"
        fig.savefig(path, facecolor="white", **options)
        paths.append(path)
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    feature_path = root / "runs" / SOURCE_RUN / "analysis" / "medium_features.npz"
    source_manifest = root / "runs" / SOURCE_RUN / "run_manifest.json"
    contract = model_contract(root, "phasenet")
    script_path = Path(__file__).resolve()
    input_paths = [
        feature_path,
        source_manifest,
        root / contract["weight_path"],
        root / contract["metadata_path"],
        script_path,
    ]
    config = {
        "purpose": "S-PARC extension E1: multi-seed P controls and depth-resolved A patches",
        "version": "e1-v1",
        "source_run": SOURCE_RUN,
        "training_seeds": list(TRAINING_SEEDS),
        "control_seeds": CONTROL_SEEDS,
        "patch_shifts": list(PATCH_SHIFTS),
        "patch_sites": PATCH_SITES,
        "reader_components": READER_COMPONENTS,
        "reader_alpha": READER_ALPHA,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "input_hashes": {
            str(path.relative_to(root)).replace("\\", "/"): sha256_file(path)
            for path in input_paths
        },
    }
    identity = hashlib.sha256(
        json.dumps(
            {
                "config": config,
                "src": code_fingerprint(root),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:10]
    run_id = f"sparc_extension_20261109_e1_{identity}"
    store = RunStore(root, run_id, config)
    store.status(execution="running", scope="multi-seed P and full-site A")

    with np.load(feature_path, allow_pickle=False) as data:
        base_features = {name: data[name].copy() for name in data.files}
    medium_ids = [str(value) for value in base_features["medium_ids"]]
    template_model = load_model(root, "phasenet", "cpu")
    by_seed, adaptation_rows = collect_seed_features(
        root, store, medium_ids, args.device, template_model
    )
    del template_model
    write_csv(
        store.path / "analysis/adaptation_metrics.csv",
        adaptation_rows,
        [
            "training_seed",
            "medium_id",
            "parent_validation_loss",
            "adapted_validation_loss",
            "loss_improvement",
            "elapsed_seconds",
        ],
    )

    route_metrics, route_predictions, p_selectivity = route_analysis(
        base_features, by_seed, medium_ids, store.path / "analysis"
    )
    patch_rows, patch_summary, site_stability = circuit_analysis(
        root, store, base_features, medium_ids, args.device
    )
    write_csv(
        store.path / "analysis/a_patch_by_site.csv",
        patch_rows,
        [
            "training_seed",
            "site_label",
            "site",
            "pair_id",
            "direction",
            "input_medium",
            "base_probability_distance",
            "true_restoration",
            "shifted_restoration_mean",
            "cross_pair_restoration",
            "true_minus_shifted",
            "true_minus_cross_pair",
        ],
    )
    write_csv(
        store.path / "analysis/a_site_summary.csv",
        patch_summary,
        [
            "training_seed",
            "site_label",
            "site",
            "n_direction_pair_measurements",
            "mean_true_restoration",
            "mean_shifted_restoration",
            "mean_cross_pair_restoration",
            "mean_true_minus_shifted",
            "true_minus_shifted_ci90_low",
            "true_minus_shifted_ci90_high",
            "mean_true_minus_cross_pair",
            "true_minus_cross_ci90_low",
            "true_minus_cross_ci90_high",
            "specificity_supported",
            "time_control_supported",
        ],
    )
    atomic_json(
        store.path / "analysis/site_stability.json",
        {"sites": site_stability, "definition": "all three seeds required for stable support"},
    )

    figures = plot_diagnostics(
        route_predictions,
        p_selectivity,
        patch_summary,
        store.path / "figures",
    )
    summary = {
        "run_id": run_id,
        "training_seeds": list(TRAINING_SEEDS),
        "adaptation_models": len(adaptation_rows),
        "route_metrics": route_metrics,
        "p_selectivity": p_selectivity,
        "patch_sites": PATCH_SITES,
        "site_stability": site_stability,
        "thresholds": {
            "p_random_control": "report true BA against 500 paired-label controls; no p-value claim",
            "a_site_specificity": "mean true > 0 and paired 90% CI lower bound for true−cross > 0",
            "a_time_control": "mean true > 0 and paired 90% CI lower bound for true−shifted > 0",
            "stable_across_seeds": "all three adaptation seeds satisfy the criterion",
        },
    }
    atomic_json(store.path / "analysis/summary.json", summary)

    with store.lock():
        store.commit_unit(
            "adaptation_metrics",
            [store.path / "analysis/adaptation_metrics.csv"],
            {"models": len(adaptation_rows)},
        )
        store.commit_unit(
            "p_multiseed",
            [
                store.path / "analysis/route_metrics_by_seed.csv",
                store.path / "analysis/route_predictions_by_seed.csv",
                store.path / "analysis/p_controls_by_seed.csv",
                store.path / "analysis/p_selectivity_by_seed.csv",
            ],
            {"controls": CONTROL_SEEDS, "seeds": list(TRAINING_SEEDS)},
        )
        store.commit_unit(
            "a_full_site",
            [
                store.path / "analysis/a_patch_by_site.csv",
                store.path / "analysis/a_site_summary.csv",
                store.path / "analysis/site_stability.json",
            ],
            {"patch_sites": PATCH_SITES, "shifts": list(PATCH_SHIFTS)},
        )
        store.commit_unit(
            "e1_figures",
            figures,
            {"scope": "diagnostic only; not yet manuscript-formatted"},
        )
        store.status(
            execution="completed",
            acceptance="reviewed_extension",
            training_seeds=list(TRAINING_SEEDS),
            patch_sites=len(PATCH_SITES),
        )
        store.handoff(
            "# E1 handoff\n\n"
            f"- Run: `{run_id}`\n"
            f"- Adapted models: {len(adaptation_rows)}\n"
            f"- P control seeds: {CONTROL_SEEDS}\n"
            f"- Patch sites: {', '.join(PATCH_SITES.values())}\n"
            "- Read `analysis/summary.json` and `analysis/site_stability.json` before "
            "rewriting any P/A claim.\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
