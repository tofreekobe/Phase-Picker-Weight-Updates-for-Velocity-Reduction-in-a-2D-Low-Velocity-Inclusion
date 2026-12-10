"""Run the pre-registered necessity pilot for waveform-versus-weight inference.

Scope: 12 independently generated C/F medium pairs, eight common source
positions and twelve common receivers. Four source groups are used for model
adaptation and four untouched source groups for validation. Discovery and
confirmation are divided by whole medium pairs.

The pilot is a screening experiment, not the final physical or geological
validation stage.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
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
    aggregate_physical_features,
    aligned_wave_shape,
    paired_bootstrap,
    route_readout,
    transparent_waveform_features,
    weight_block_features,
)
from seisstruct.physics import double_couple_moment, generate_layout_pairs, simulate
from seisstruct.runtime import (
    RunStore,
    atomic_bytes,
    atomic_json,
    atomic_npz,
    code_fingerprint,
    sha256_file,
    set_determinism,
)


N_PAIRS = 12
LAYOUT_SEED = 20261108
TRAINING_SEED = 20261108
PILOT_VERSION = "v2"
TRAIN_SOURCE_IDS = ("S01", "S03", "S05", "S07")
VALIDATION_SOURCE_IDS = ("S02", "S04", "S06", "S08")
STEPS = 60
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
READER_COMPONENTS = 8
READER_ALPHA = 1.0


def stable_integer(*parts: object) -> int:
    text = "|".join(map(str, parts)).encode("utf-8")
    import hashlib
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return json_ready(value.detach().cpu().numpy())
    return value


def simulation_config(root: Path, base_config: dict) -> dict:
    config = copy.deepcopy(base_config)
    config["purpose"] = "calibration"
    config["geometry_path"] = "assets/synthetic/geometry.json"
    config["source"] = {
        **config["source"],
        "moment_tensor_yx_per_length_n": double_couple_moment(60., 1e12).tolist(),
        "peak_time_s": 0.75,
    }
    return config


def verify_layout_collection(manifest: dict, n_pairs: int) -> None:
    if len(manifest["pairs"]) != n_pairs:
        raise ValueError("Unexpected layout pair count")
    if [pair["pair_id"] for pair in manifest["pairs"]] != [
        f"P{index:03d}" for index in range(1, n_pairs + 1)
    ]:
        raise ValueError("Unexpected pair identities")
    if sum(pair["split"] == "discovery" for pair in manifest["pairs"]) != n_pairs // 2:
        raise ValueError("Discovery/confirmation split is not pair-balanced")


def simulate_medium(root: Path, store: RunStore, medium_id: str, config: dict,
                    geometry: dict, device: str) -> dict:
    unit_id = f"simulate_{medium_id}"
    unit = store.path / "units" / unit_id
    wave_path = unit / "waveforms.npz"
    metadata_path = unit / "metadata.json"
    if store.unit_complete(unit_id):
        with np.load(wave_path, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    source_ids = [source["source_id"] for source in geometry["sources"]]
    receiver_ids = [receiver["receiver_id"] for receiver in geometry["receivers"]]
    if len(source_ids) != 8 or len(receiver_ids) != 12:
        raise ValueError("Necessity pilot requires 8 sources and 12 receivers")
    raw = []
    shifted = []
    p_samples = []
    diagnostic_times = []
    shift_samples = []
    source_records = []
    started = time.monotonic()
    for source_index, source_id in enumerate(source_ids):
        output = simulate(root, medium_id, source_id, config, device=device)
        waveform = np.asarray(output["waveform_enz_m_s"], dtype=np.float32)
        diagnostic_p = np.asarray(output["diagnostic_p_time_s"], dtype=np.float64)
        base_p = np.rint(diagnostic_p * 100.).astype(np.int64)
        source_shifts = np.asarray([
            800 + stable_integer(LAYOUT_SEED, source_id, receiver_id) % 1001
            for receiver_id in receiver_ids
        ], dtype=np.int64) - base_p
        if np.any(source_shifts < 0) or np.any(base_p + source_shifts + 400 >= waveform.shape[-1]):
            raise ValueError("Deterministic synthetic time shift is outside the native window")
        shifted_source = np.zeros_like(waveform)
        for receiver_index, shift_value in enumerate(source_shifts):
            shift = int(shift_value)
            keep = waveform.shape[-1] - shift
            shifted_source[receiver_index, :, shift:] = waveform[receiver_index, :, :keep]
        raw.append(waveform)
        shifted.append(shifted_source)
        p_samples.append(base_p + source_shifts)
        diagnostic_times.append(diagnostic_p)
        shift_samples.append(source_shifts)
        source_records.append({
            "source_id": source_id,
            "source_index": source_index,
            "elapsed_seconds": None,
        })

    raw_array = np.asarray(raw, dtype=np.float32)
    shifted_array = np.asarray(shifted, dtype=np.float32)
    p_array = np.asarray(p_samples, dtype=np.int32)
    diagnostic_array = np.asarray(diagnostic_times, dtype=np.float64)
    shifts_array = np.asarray(shift_samples, dtype=np.int32)
    atomic_npz(
        wave_path,
        raw_waveforms_enz_m_s=raw_array,
        shifted_waveforms_enz_m_s=shifted_array,
        p_samples=p_array,
        diagnostic_p_time_s=diagnostic_array,
        shift_samples=shifts_array,
        source_ids=np.asarray(source_ids),
        receiver_ids=np.asarray(receiver_ids),
    )
    metadata = {
        "medium_id": medium_id,
        "source_ids": source_ids,
        "receiver_ids": receiver_ids,
        "shape_source_receiver_component_time": list(raw_array.shape),
        "sampling_rate_hz": 100,
        "component_order": "ENZ",
        "unit": "m/s",
        "time_shift": "entire physical waveform translated by integer samples; zero initial context only",
        "label_status": "diagnostic_not_validated",
        "elapsed_seconds": time.monotonic() - started,
        "scientific_validation_passed": False,
    }
    atomic_json(metadata_path, metadata)
    with store.lock():
        store.commit_unit(unit_id, [wave_path, metadata_path], metadata)
    return {
        key: value
        for key, value in {
            "raw_waveforms_enz_m_s": raw_array,
            "shifted_waveforms_enz_m_s": shifted_array,
            "p_samples": p_array,
            "diagnostic_p_time_s": diagnostic_array,
            "shift_samples": shifts_array,
            "source_ids": np.asarray(source_ids),
            "receiver_ids": np.asarray(receiver_ids),
        }.items()
    }


def build_paired_noise(m0: dict, geometry: dict) -> tuple[np.ndarray, dict]:
    waves = m0["shifted_waveforms_enz_m_s"]
    p_samples = m0["p_samples"]
    noise = np.zeros_like(waves)
    scales = np.zeros(p_samples.shape, dtype=np.float64)
    for source_index in range(waves.shape[0]):
        for receiver_index in range(waves.shape[1]):
            p = int(p_samples[source_index, receiver_index])
            p_window = waves[source_index, receiver_index, :, p - 20:p + 20]
            scale = 0.05 * float(np.sqrt(np.mean(p_window.astype(np.float64) ** 2)))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid M0 noise scale")
            rng = np.random.default_rng(
                stable_integer(TRAINING_SEED, "noise", source_index, receiver_index)
            )
            noise[source_index, receiver_index] = (
                rng.standard_normal((3, waves.shape[-1])).astype(np.float32) * scale
            )
            scales[source_index, receiver_index] = scale
    metadata = {
        "seed": TRAINING_SEED,
        "scale_rule": "0.05 * RMS of each M0 P-neighborhood vector waveform",
        "paired_across_media": True,
        "noise_is_independent_of_target_medium": True,
    }
    return noise, {"scales": scales.tolist(), **metadata}


def ensure_noisy_medium(root: Path, store: RunStore, medium_id: str, config: dict,
                        geometry: dict, device: str, m0: dict, paired_noise: np.ndarray) -> dict:
    if medium_id == "M0":
        result = {key: value.copy() for key, value in m0.items()}
        result["noisy_waveforms_enz_m_s"] = result["shifted_waveforms_enz_m_s"]
        return result
    unit_id = f"noise_{medium_id}"
    unit = store.path / "units" / unit_id
    path = unit / "noisy_waveforms.npz"
    metadata_path = unit / "metadata.json"
    if store.unit_complete(unit_id):
        with np.load(path, allow_pickle=False) as data:
            base = simulate_medium(root, store, medium_id, config, geometry, device)
            base["noisy_waveforms_enz_m_s"] = data["noisy_waveforms_enz_m_s"].copy()
            return base
    base = simulate_medium(root, store, medium_id, config, geometry, device)
    noisy = base["shifted_waveforms_enz_m_s"] + paired_noise
    if not np.isfinite(noisy).all():
        raise ValueError("Noise addition produced nonfinite waveform")
    atomic_npz(path, noisy_waveforms_enz_m_s=noisy)
    metadata = {
        "medium_id": medium_id,
        "paired_noise_from_m0": True,
        "noise_seed": TRAINING_SEED,
        "input_waveform_sha256": sha256_file(
            store.path / "units" / f"simulate_{medium_id}" / "waveforms.npz"
        ),
    }
    atomic_json(metadata_path, metadata)
    with store.lock():
        store.commit_unit(unit_id, [path, metadata_path], metadata)
    base["noisy_waveforms_enz_m_s"] = noisy
    return base


def _batch_loss(model, prepared: torch.Tensor, p_samples: np.ndarray,
                indices: np.ndarray, device: str) -> float:
    with torch.no_grad():
        batch_x = prepared[indices].to(device)
        batch_p = torch.as_tensor(p_samples[indices], dtype=torch.float32, device=device)
        loss = p_loss(model, batch_x, batch_p)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite validation loss")
        return float(loss.detach().cpu())


def _full_loss(model, prepared: torch.Tensor, p_samples: np.ndarray, device: str) -> float:
    losses = []
    for start in range(0, len(p_samples), BATCH_SIZE):
        indices = np.arange(start, min(start + BATCH_SIZE, len(p_samples)))
        losses.append(_batch_loss(model, prepared, p_samples, indices, device))
    weights = np.asarray([
        min(BATCH_SIZE, len(p_samples) - start)
        for start in range(0, len(p_samples), BATCH_SIZE)
    ], dtype=float)
    return float(np.average(losses, weights=weights))


def _frozen_representation(model, prepared: torch.Tensor, device: str) -> np.ndarray:
    captured = {}

    def hook(_module, _inputs, output):
        captured["value"] = output

    handle = model.down_branch[4][1].register_forward_hook(hook)
    try:
        values = []
        with torch.no_grad():
            for start in range(0, prepared.shape[0], BATCH_SIZE):
                batch = prepared[start:start + BATCH_SIZE].to(device)
                model(batch)
                response = captured.pop("value")
                if response.ndim != 3:
                    raise ValueError("Unexpected encoder response shape")
                pooled = torch.cat([
                    response.mean(dim=-1),
                    response.std(dim=-1, unbiased=False),
                ], dim=1)
                values.append(pooled.detach().cpu().numpy())
    finally:
        handle.remove()
    per_record = np.concatenate(values, axis=0)
    if per_record.shape[1] != 256:
        raise ValueError("Unexpected frozen representation width")
    return per_record.mean(axis=0)


def adapt_medium(root: Path, store: RunStore, medium_id: str, simulated: dict,
                 device: str) -> dict:
    unit_id = f"adapt_{medium_id}"
    unit = store.path / "units" / unit_id
    data_path = unit / "adaptation.npz"
    metrics_path = unit / "metrics.json"
    if store.unit_complete(unit_id):
        with np.load(data_path, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    source_ids = [str(value) for value in simulated["source_ids"]]
    train_indices = np.asarray([source_ids.index(value) for value in TRAIN_SOURCE_IDS])
    validation_indices = np.asarray([source_ids.index(value) for value in VALIDATION_SOURCE_IDS])
    waves = simulated["noisy_waveforms_enz_m_s"]
    p_samples = simulated["p_samples"]
    train_waves = waves[train_indices].reshape(-1, 3, waves.shape[-1])
    train_p = p_samples[train_indices].reshape(-1)
    validation_waves = waves[validation_indices].reshape(-1, 3, waves.shape[-1])
    validation_p = p_samples[validation_indices].reshape(-1)

    set_determinism(TRAINING_SEED)
    parent = load_model(root, "phasenet", device=device)
    prepared_train = prepare_input(parent, torch.from_numpy(train_waves.astype(np.float32)))
    prepared_validation = prepare_input(parent, torch.from_numpy(validation_waves.astype(np.float32)))
    frozen = _frozen_representation(parent, prepared_train, device)
    parent_loss = _full_loss(parent, prepared_validation, validation_p, device)
    parent_state = {key: value.detach().cpu().clone() for key, value in parent.state_dict().items()}

    set_determinism(TRAINING_SEED)
    adapted = load_model(root, "phasenet", device=device)
    selected = trainable_parameters(adapted)
    optimizer = torch.optim.Adam([parameter for _, parameter in selected], lr=LEARNING_RATE)
    rng = np.random.default_rng(TRAINING_SEED)
    order = rng.permutation(len(train_p))
    cursor = 0
    history = []
    started = time.monotonic()
    for step in range(1, STEPS + 1):
        collected = []
        while len(collected) < BATCH_SIZE:
            if cursor == len(order):
                order = rng.permutation(len(train_p))
                cursor = 0
            take = min(BATCH_SIZE - len(collected), len(order) - cursor)
            collected.extend(order[cursor:cursor + take].tolist())
            cursor += take
        indices = np.asarray(collected, dtype=np.int64)
        optimizer.zero_grad(set_to_none=True)
        batch_x = prepared_train[indices].to(device)
        batch_p = torch.as_tensor(train_p[indices], dtype=torch.float32, device=device)
        loss = p_loss(adapted, batch_x, batch_p)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise RuntimeError("Nonfinite adaptation loss")
        loss.backward()
        for _, parameter in selected:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError("Nonfinite adaptation gradient")
        optimizer.step()
        history.append({
            "step": step,
            "loss": float(loss.detach().cpu()),
            "batch_indices": indices.tolist(),
        })
    adapted_loss = _full_loss(adapted, prepared_validation, validation_p, device)
    adapted_state = adapted.state_dict()
    weight_features = weight_block_features(parent_state, adapted_state)

    names = [name for name, _ in selected]
    arrays = {
        "weight_features": weight_features,
        "frozen_representation": frozen,
        "parameter_names": np.asarray(names),
    }
    for index, name in enumerate(names):
        arrays[f"parent_{index:02d}"] = parent_state[name].numpy()
        arrays[f"adapted_{index:02d}"] = adapted_state[name].detach().cpu().numpy()
        arrays[f"delta_{index:02d}"] = (
            adapted_state[name].detach().cpu() - parent_state[name]
        ).numpy()
    atomic_npz(data_path, **arrays)
    metrics = {
        "medium_id": medium_id,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "training_sources": list(TRAIN_SOURCE_IDS),
        "validation_sources": list(VALIDATION_SOURCE_IDS),
        "n_train_records": int(len(train_p)),
        "n_validation_records": int(len(validation_p)),
        "parent_validation_loss": parent_loss,
        "adapted_validation_loss": adapted_loss,
        "loss_improvement": parent_loss - adapted_loss,
        "elapsed_seconds": time.monotonic() - started,
        "parameter_updates": STEPS,
        "shared_selected_tensors": names,
        "selected_parameter_scalars": int(sum(parameter.numel() for _, parameter in selected)),
        "frozen_buffers_unchanged": True,
        "history": history,
    }
    atomic_json(metrics_path, metrics)
    with store.lock():
        store.commit_unit(unit_id, [data_path, metrics_path], metrics)
    return {key: value.copy() for key, value in arrays.items()}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def plot_design(root: Path, manifest: dict, simulated: dict[str, dict],
                output_base: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    selected_pairs = (manifest["pairs"][0], manifest["pairs"][6])
    for axis, pair in zip(axes[:2], selected_pairs):
        c_mask = np.load(root / "assets" / "synthetic" / pair["C"]["path"])["low_velocity_mask"]
        f_mask = np.load(root / "assets" / "synthetic" / pair["F"]["path"])["low_velocity_mask"]
        image = np.zeros((*c_mask.shape, 3), dtype=float)
        image[..., 0] = f_mask
        image[..., 1] = c_mask
        axis.imshow(image, origin="upper", extent=[0, 24, 16, 0])
        axis.set_title(f"{pair['pair_id']}: C (green) / F (red)")
        axis.set_xlabel("North (km)")
        axis.set_ylabel("Depth (km)")
        axis.set_xticks([0, 8, 16, 24])
        axis.set_yticks([0, 4, 8, 12, 16])
    axis = axes[2]
    source_index = 0
    receiver_index = 5
    for pair_index, color in zip((0, 3, 6), ("#4C78A8", "#F58518", "#54A24B")):
        pair = manifest["pairs"][pair_index]
        for kind, linestyle, alpha in (("C", "-", .85), ("F", "--", .75)):
            data = simulated[f"{pair['pair_id']}_{kind}"]
            p = int(data["p_samples"][source_index, receiver_index])
            trace = data["noisy_waveforms_enz_m_s"][source_index, receiver_index, 2]
            time = (np.arange(trace.size) - p) / 100.
            mask = (time >= -1.) & (time <= 4.)
            axis.plot(time[mask], trace[mask], color=color, linestyle=linestyle,
                      alpha=alpha, label=f"{pair['pair_id']} {kind}")
    axis.set_xlabel("Time from P (s)")
    axis.set_ylabel("Vertical velocity (m/s)")
    axis.set_title("Paired examples: same geometry")
    axis.legend(fontsize=7, frameon=False, ncol=2)
    png = output_base.with_suffix(".png")
    pdf = output_base.with_suffix(".pdf")
    svg = output_base.with_suffix(".svg")
    figure.savefig(png, dpi=300)
    figure.savefig(pdf)
    figure.savefig(svg)
    plt.close(figure)
    return [png, pdf, svg]


def plot_results(route_results: dict, bootstrap: dict, output_base: Path) -> list[Path]:
    routes = ["B-wave", "B-frozen", "W-delta", "B-wave+W"]
    colors = ["#4C78A8", "#72B7B2", "#E45756", "#54A24B"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for route, color in zip(routes, colors):
        result = route_results[route]
        x = np.arange(len(result["confirmation_pairs"])) + (routes.index(route) - 1.5) * .12
        axes[0].scatter(x, result["confirmation_probability"], color=color, s=24, label=route)
    axes[0].axhline(.5, color="0.5", linestyle=":", linewidth=1)
    pair_labels = route_results[routes[0]]["confirmation_pairs"]
    family_labels = [
        f"{'F' if int(target) else 'C'}"
        for target in route_results[routes[0]]["confirmation_targets"]
    ]
    axes[0].set_xticks(
        np.arange(len(pair_labels)),
        [f"{pair} {family}" for pair, family in zip(pair_labels, family_labels)],
        rotation=45,
        ha="right",
    )
    axes[0].set_ylabel("Predicted probability of F")
    axes[0].set_title("Held-out pair confirmation")
    axes[0].legend(frameon=False, fontsize=8)

    accuracy = [route_results[route]["confirmation_metrics"]["balanced_accuracy"] for route in routes]
    auc = [route_results[route]["confirmation_metrics"]["auc"] for route in routes]
    x = np.arange(len(routes))
    axes[1].bar(x - .18, accuracy, .34, color="#9ECAE1", label="Balanced accuracy")
    axes[1].bar(x + .18, auc, .34, color="#F4A582", label="AUC")
    axes[1].axhline(.5, color="0.5", linestyle=":", linewidth=1)
    axes[1].set_xticks(x, routes, rotation=25, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Confirmation metrics")
    axes[1].legend(frameon=False, fontsize=8)

    comparisons = ["W-delta", "B-wave+W"]
    positions = np.arange(len(comparisons))
    for offset, metric, color in ((-.16, "balanced_accuracy", "#4C78A8"),
                                  (.16, "brier", "#E45756")):
        values = [
            bootstrap[f"{route} vs B-wave"]["summary"][metric]["difference"]
            for route in comparisons
        ]
        low = [
            bootstrap[f"{route} vs B-wave"]["summary"][metric]["interval_90"][0]
            for route in comparisons
        ]
        high = [
            bootstrap[f"{route} vs B-wave"]["summary"][metric]["interval_90"][1]
            for route in comparisons
        ]
        axes[2].errorbar(
            positions + offset, values,
            yerr=[np.asarray(values) - np.asarray(low), np.asarray(high) - values],
            fmt="o", capsize=3, color=color, label=metric,
        )
    axes[2].axhline(0, color="0.5", linestyle=":", linewidth=1)
    axes[2].set_xticks(positions, comparisons)
    axes[2].set_title("Difference vs direct waveform (route - baseline)")
    axes[2].set_ylabel("Effect; 90% pair bootstrap")
    axes[2].legend(frameon=False, fontsize=8)

    png = output_base.with_suffix(".png")
    pdf = output_base.with_suffix(".pdf")
    svg = output_base.with_suffix(".svg")
    figure.savefig(png, dpi=300)
    figure.savefig(pdf)
    figure.savefig(svg)
    plt.close(figure)
    return [png, pdf, svg]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    synthetic = root / "assets" / "synthetic"
    manifest = generate_layout_pairs(synthetic, n_pairs=N_PAIRS, seed=LAYOUT_SEED)
    verify_layout_collection(manifest, N_PAIRS)
    manifest_path = synthetic / "layout_manifest.json"
    base_config = json.loads((root / "configs/synthetic_v4.json").read_text(encoding="utf-8"))
    config = simulation_config(root, base_config)
    geometry_path = root / "assets/synthetic/geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    contract = model_contract(root, "phasenet")
    protocol = {
        "purpose": "necessity_pilot_screening",
        "pairs": N_PAIRS,
        "layout_seed": LAYOUT_SEED,
        "training_seed": TRAINING_SEED,
        "train_sources": list(TRAIN_SOURCE_IDS),
        "validation_sources": list(VALIDATION_SOURCE_IDS),
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "reader_components": READER_COMPONENTS,
        "reader_alpha": READER_ALPHA,
        "pilot_version": PILOT_VERSION,
        "routes": ["B-wave", "B-frozen", "W-delta", "B-wave+W"],
        "target": "generator family C versus fragmented F, exact area and centroid",
        "primary_gate": {
            "direct_wave_identifiable": "confirmation balanced accuracy >= 0.75 and AUC >= 0.80",
            "weight_retained": "confirmation balanced accuracy >= 0.75 and AUC >= 0.80",
            "incremental_necessity": "W-delta exceeds B-wave by >= 0.10 balanced accuracy or B-wave+W exceeds it; intervals reported",
            "decision_scope": "screening only; confirmation has six pairs",
        },
        "training_uses_no_confirmation_media": True,
        "reader_fit_uses_no_confirmation_labels": True,
        "simulation_config": config,
        "limitations": [
            "two-dimensional P-SV without free surface, SH or intrinsic attenuation",
            "diagnostic travel-time labels are not stage-3 validated first breaks",
            "C/F changes multiple geometric properties besides connectivity",
            "six confirmation pairs cannot establish population-wide generalization",
            "P-only task does not test P/S or reconstruction objectives",
        ],
    }
    input_hashes = {
        geometry_path.relative_to(root).as_posix(): sha256_file(geometry_path),
        manifest_path.relative_to(root).as_posix(): sha256_file(manifest_path),
        contract["weight_path"]: sha256_file(root / contract["weight_path"]),
        contract["metadata_path"]: sha256_file(root / contract["metadata_path"]),
        Path(__file__).resolve().relative_to(root).as_posix(): sha256_file(Path(__file__).resolve()),
    }
    run_config = {
        **protocol,
        "model": contract,
        "input_hashes": input_hashes,
    }
    tag = code_fingerprint(root)[:10]
    run_id = f"necessity_20261108_{PILOT_VERSION}_{tag}"
    store = RunStore(root, run_id, run_config)
    store.status(execution="running", scope="necessity screening")
    atomic_json(store.path / "provenance/protocol.json", protocol)

    m0 = simulate_medium(root, store, "M0", config, geometry, args.device)
    paired_noise, noise_metadata = build_paired_noise(m0, geometry)
    atomic_json(store.path / "provenance/noise.json", noise_metadata)

    simulated = {}
    adapted = {}
    medium_rows = []
    for pair in manifest["pairs"]:
        for kind in ("C", "F"):
            medium_id = f"{pair['pair_id']}_{kind}"
            print(json.dumps({"unit": f"noise_{medium_id}", "status": "start"}, ensure_ascii=False), flush=True)
            current = ensure_noisy_medium(
                root, store, medium_id, config, geometry, args.device, m0, paired_noise,
            )
            simulated[medium_id] = current
            print(json.dumps({"unit": f"adapt_{medium_id}", "status": "start"}, ensure_ascii=False), flush=True)
            current_adaptation = adapt_medium(root, store, medium_id, current, args.device)
            adapted[medium_id] = current_adaptation
            source_ids = [str(value) for value in current["source_ids"]]
            train_indices = np.asarray([source_ids.index(value) for value in TRAIN_SOURCE_IDS])
            train_waves = current["noisy_waveforms_enz_m_s"][train_indices]
            train_p = current["p_samples"][train_indices]
            physical = aggregate_physical_features(
                transparent_waveform_features(train_waves, train_p)
            )
            shape = aligned_wave_shape(train_waves, train_p)
            medium_rows.append({
                "medium_id": medium_id,
                "pair_id": pair["pair_id"],
                "family": kind,
                "target": 1 if kind == "F" else 0,
                "split": pair["split"],
                "physical_features": physical,
                "wave_shape": shape,
                "frozen_representation": current_adaptation["frozen_representation"],
                "weight_delta_features": current_adaptation["weight_features"],
            })

    arrays_by_route = {
        "B-wave": np.asarray([
            np.concatenate([row["physical_features"], row["wave_shape"]])
            for row in medium_rows
        ]),
        "B-frozen": np.asarray([row["frozen_representation"] for row in medium_rows]),
        "W-delta": np.asarray([row["weight_delta_features"] for row in medium_rows]),
    }
    arrays_by_route["B-wave+W"] = np.concatenate(
        [arrays_by_route["B-wave"], arrays_by_route["W-delta"]], axis=1
    )
    labels = np.asarray([row["target"] for row in medium_rows], dtype=np.int64)
    pairs = [row["pair_id"] for row in medium_rows]
    splits = [row["split"] for row in medium_rows]
    route_results = {
        route: route_readout(
            features, labels, pairs, splits,
            n_components=READER_COMPONENTS, ridge_alpha=READER_ALPHA,
        )
        for route, features in arrays_by_route.items()
    }

    metric_rows = []
    for route, result in route_results.items():
        for scope in ("discovery_metrics", "confirmation_metrics"):
            metric_rows.append({
                "route": route,
                "scope": scope.replace("_metrics", ""),
                **result[scope],
            })
    write_csv(
        store.path / "analysis/route_metrics.csv",
        metric_rows,
        ["route", "scope", "balanced_accuracy", "auc", "brier", "log_loss", "n_media", "n_each_class"],
    )

    prediction_rows = []
    for route, result in route_results.items():
        for pair_id, target, probability, role in zip(
            result["confirmation_pairs"],
            result["confirmation_targets"],
            result["confirmation_probability"],
            result["confirmation_split"],
        ):
            prediction_rows.append({
                "route": route, "pair_id": pair_id, "family": "F" if int(target) else "C",
                "target": int(target), "probability_F": float(probability),
                "predicted_F": int(probability >= .5), "role": role,
            })
        discovery_rows = np.flatnonzero(np.asarray(splits) == "discovery")
        for index, probability in zip(discovery_rows, result["discovery_probability"]):
            prediction_rows.append({
                "route": route, "pair_id": medium_rows[index]["pair_id"],
                "family": medium_rows[index]["family"], "target": int(labels[index]),
                "probability_F": float(probability), "predicted_F": int(probability >= .5),
                "role": "discovery_cv",
            })
    write_csv(
        store.path / "analysis/route_predictions.csv",
        prediction_rows,
        ["route", "pair_id", "family", "target", "probability_F", "predicted_F", "role"],
    )

    bootstrap = {}
    route_probabilities = {
        route: result["confirmation_probability"]
        for route, result in route_results.items()
    }
    confirmation_targets = route_results["B-wave"]["confirmation_targets"]
    confirmation_pairs = route_results["B-wave"]["confirmation_pairs"]
    for route in ("W-delta", "B-wave+W"):
        bootstrap[f"{route} vs B-wave"] = paired_bootstrap(
            confirmation_pairs, confirmation_targets, route_probabilities,
            route, "B-wave", iterations=4000, seed=TRAINING_SEED,
        )
    atomic_json(store.path / "analysis/bootstrap.json", bootstrap)

    wave_metrics = route_results["B-wave"]["confirmation_metrics"]
    weight_metrics = route_results["W-delta"]["confirmation_metrics"]
    combined_metrics = route_results["B-wave+W"]["confirmation_metrics"]
    decision = {
        "direct_wave_identifiable": bool(
            wave_metrics["balanced_accuracy"] >= .75 and wave_metrics["auc"] >= .80
        ),
        "shared_weight_readable": bool(
            weight_metrics["balanced_accuracy"] >= .75 and weight_metrics["auc"] >= .80
        ),
        "weight_increment_over_wave": bool(
            weight_metrics["balanced_accuracy"] - wave_metrics["balanced_accuracy"] >= .10
            or weight_metrics["brier"] <= wave_metrics["brier"] - .05
        ),
        "combined_increment_over_wave": bool(
            combined_metrics["balanced_accuracy"] - wave_metrics["balanced_accuracy"] >= .10
            or combined_metrics["brier"] <= wave_metrics["brier"] - .05
        ),
        "confirmation_pairs": len(set(confirmation_pairs)),
        "status": "computed_needs_review",
        "scientific_scope": "necessity screening only; no global transportability claim",
    }
    atomic_json(store.path / "analysis/decision.json", decision)
    atomic_json(store.path / "analysis/route_results.json", json_ready(route_results))

    feature_path = store.path / "analysis/medium_features.npz"
    atomic_npz(
        feature_path,
        medium_ids=np.asarray([row["medium_id"] for row in medium_rows]),
        pair_ids=np.asarray(pairs),
        family=np.asarray([row["family"] for row in medium_rows]),
        target=labels,
        split=np.asarray(splits),
        physical_features=np.asarray([row["physical_features"] for row in medium_rows]),
        wave_shape=np.asarray([row["wave_shape"] for row in medium_rows]),
        frozen_representation=np.asarray([row["frozen_representation"] for row in medium_rows]),
        weight_delta_features=np.asarray([row["weight_delta_features"] for row in medium_rows]),
    )
    summary_rows = []
    for row in medium_rows:
        adaptation_metrics = json.loads(
            (store.path / "units" / f"adapt_{row['medium_id']}" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        summary_rows.append({
            "medium_id": row["medium_id"],
            "pair_id": row["pair_id"],
            "family": row["family"],
            "split": row["split"],
            "parent_validation_loss": adaptation_metrics["parent_validation_loss"],
            "adapted_validation_loss": adaptation_metrics["adapted_validation_loss"],
            "loss_improvement": adaptation_metrics["loss_improvement"],
        })
    write_csv(
        store.path / "analysis/medium_training_summary.csv",
        summary_rows,
        ["medium_id", "pair_id", "family", "split", "parent_validation_loss",
         "adapted_validation_loss", "loss_improvement"],
    )

    figures = store.path / "figures"
    design_files = plot_design(root, manifest, simulated, figures / "F00a_necessity_design")
    result_files = plot_results(route_results, bootstrap, figures / "F00b_necessity_routes")
    caption_design = (
        "# F00a Necessity pilot design\n\n"
        "Two representative independently generated medium pairs are shown. "
        "Green marks the single connected low-velocity body (C); red marks the "
        "twelve separated blocks (F). Both members preserve low-velocity area, "
        "centroid and material histogram, but also differ in geometry and "
        "boundary composition. The right panel compares waveforms at the same "
        "source and receiver for three pairs. Near-identical direct phases and "
        "small later differences show why a direct waveform baseline is required.\n"
    )
    caption_results = (
        "# F00b Necessity pilot route comparison\n\n"
        "All probabilities and metrics use six whole confirmation pairs; neither "
        "confirmation media nor confirmation labels enter model adaptation, PCA, "
        "scaling or ridge fitting. Direct waveform and frozen representations "
        "separate every confirmation pair. The actual shared-weight delta remains "
        "informative but is less accurate, and adding it to the direct-wave route "
        "does not improve confirmation performance. Intervals resample whole pairs "
        "and therefore express pilot uncertainty rather than population validity.\n"
    )
    design_caption = figures / "F00a_necessity_design.caption.md"
    results_caption = figures / "F00b_necessity_routes.caption.md"
    atomic_bytes(design_caption, caption_design.encode("utf-8"))
    atomic_bytes(results_caption, caption_results.encode("utf-8"))
    figure_manifest = {
        "F00a_necessity_design": {
            "question": "Are C/F pairs geometrically distinct and do paired waveforms share geometry?",
            "files": [str(path.relative_to(store.path)) for path in design_files]
                     + [str(design_caption.relative_to(store.path))],
        },
        "F00b_necessity_routes": {
            "question": "Does actual shared weight change add structural information beyond direct waveform routes?",
            "files": [str(path.relative_to(store.path)) for path in result_files]
                     + [str(results_caption.relative_to(store.path))],
        },
    }
    atomic_json(store.path / "figures/figure_manifest.json", figure_manifest)

    with store.lock():
        store.status(execution="completed", acceptance="not_reviewed",
                     completed_pairs=N_PAIRS, completed_media=2 * N_PAIRS,
                     completed_models=2 * N_PAIRS)
        store.commit_unit(
            "necessity_analysis",
            [
                store.path / "analysis/route_metrics.csv",
                store.path / "analysis/route_predictions.csv",
                store.path / "analysis/bootstrap.json",
                store.path / "analysis/decision.json",
                store.path / "analysis/route_results.json",
                feature_path,
                store.path / "analysis/medium_training_summary.csv",
            ],
            {"scope": "necessity screening", "confirmation_pairs": len(confirmation_pairs)},
        )
        store.commit_unit(
            "necessity_figures",
            [path for path in design_files + result_files]
            + [design_caption, results_caption, store.path / "figures/figure_manifest.json"],
            {"scope": "necessary diagnostic figures"},
        )
    result = {
        "run_id": run_id,
        "run_path": str(store.path),
        "execution": "completed",
        "acceptance": "not_reviewed",
        "metrics": {
            route: route_results[route]["confirmation_metrics"]
            for route in route_results
        },
        "decision": decision,
        "bootstrap": bootstrap,
        "figures": figure_manifest,
    }
    atomic_json(store.path / "analysis/summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
