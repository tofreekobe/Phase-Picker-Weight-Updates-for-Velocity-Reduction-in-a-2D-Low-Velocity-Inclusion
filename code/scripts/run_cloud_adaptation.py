"""Adapt one architecture over a shard of cloud media with three fixed seeds.

Each process handles one architecture and one medium shard. Prepared model
inputs are computed once per medium and reused for all seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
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
    transparent_waveform_features,
    weight_block_features,
)
from seisstruct.runtime import set_determinism


SOURCE_IDS = ("S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08")
TRAIN_SOURCE_IDS = ("S01", "S03", "S05", "S07")
VALIDATION_SOURCE_IDS = ("S02", "S04", "S06", "S08")
SEEDS = (20261115, 20261116, 20261117)
STEPS = 60
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WAVE_RUN = "cloud_continuous_data_20261115"
ADAPT_RUN = "cloud_adaptation_20261115"


EQT_WEIGHT_BLOCKS = {
    "encoder": lambda name: name.startswith("encoder."),
    "rescnn": lambda name: name.startswith("res_cnn_stack."),
    "recurrent": lambda name: name.startswith("bi_lstm_stack."),
    "transformer": lambda name: name.startswith("transformer_d0.")
    or name.startswith("transformer_d."),
    "p_lstm_attention": lambda name: name.startswith("pick_lstms.")
    or name.startswith("pick_attentions."),
    "p_decoder": lambda name: name.startswith("pick_decoders.")
    or name.startswith("pick_convs."),
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tensor_vector(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def eqtransformer_weight_features(
    parent_state: dict[str, torch.Tensor],
    adapted_state: dict[str, torch.Tensor],
    parameter_names: list[str],
) -> np.ndarray:
    used = set()
    values = []
    for block, predicate in EQT_WEIGHT_BLOCKS.items():
        names = [name for name in parameter_names if predicate(name)]
        if not names:
            raise ValueError(f"Empty EQTransformer weight block: {block}")
        used.update(names)
        base = np.concatenate([tensor_vector(parent_state[name]) for name in names])
        delta = np.concatenate(
            [
                tensor_vector(adapted_state[name]) - tensor_vector(parent_state[name])
                for name in names
            ]
        )
        base_norm = float(np.linalg.norm(base))
        delta_norm = float(np.linalg.norm(delta))
        if base_norm == 0:
            raise ValueError(f"Zero parent norm in EQTransformer block {block}")
        cosine = (
            float(np.clip(base @ delta / (base_norm * delta_norm), -1.0, 1.0))
            if delta_norm > 0
            else 0.0
        )
        values.extend([delta_norm / base_norm, cosine])
    if used != set(parameter_names):
        missing = sorted(set(parameter_names) - used)
        raise ValueError(f"Unassigned EQTransformer parameters: {missing}")
    return np.asarray(values, dtype=np.float64)


def frozen_representation(model, prepared: torch.Tensor) -> np.ndarray:
    captured = {}

    def hook(_module, _inputs, output):
        captured["value"] = output

    if model._seisstruct_contract["name"] == "phasenet":
        module = model.down_branch[4][1]
    else:
        module = model.transformer_d
    handle = module.register_forward_hook(hook)
    pooled_rows = []
    try:
        with torch.no_grad():
            for start in range(0, prepared.shape[0], 8):
                batch = prepared[start:start + 8]
                model(batch)
                response = captured.pop("value")
                if isinstance(response, tuple):
                    response = response[0]
                if response.ndim != 3:
                    raise ValueError(f"Unexpected frozen response shape: {response.shape}")
                pooled_rows.append(
                    torch.cat(
                        [
                            response.mean(dim=-1),
                            response.std(dim=-1, unbiased=False),
                        ],
                        dim=1,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
    finally:
        handle.remove()
    records = np.concatenate(pooled_rows, axis=0)
    return np.median(records, axis=0)


def full_loss(model, prepared: torch.Tensor, picks: np.ndarray) -> float:
    values = []
    weights = []
    with torch.no_grad():
        for start in range(0, prepared.shape[0], 8):
            stop = min(prepared.shape[0], start + 8)
            value = p_loss(
                model,
                prepared[start:stop],
                torch.as_tensor(
                    picks[start:stop],
                    dtype=prepared.dtype,
                    device=prepared.device,
                ),
            )
            if not torch.isfinite(value):
                raise RuntimeError("Nonfinite validation loss")
            values.append(float(value.detach().cpu()))
            weights.append(stop - start)
    return float(np.average(values, weights=weights))


def load_medium_data(root: Path, medium_id: str, architecture: str) -> dict:
    path = root / "runs" / WAVE_RUN / "waveforms" / f"{medium_id}.npz"
    receipt_path = path.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["sha256"] != sha256(path):
        raise ValueError(f"Waveform hash mismatch: {medium_id}")
    with np.load(path, allow_pickle=False) as data:
        if architecture == "phasenet":
            waves = data["waveforms_enz30_noisy"].copy().reshape(8, 12, 3, 3001)
            picks = data["p_samples_30"].copy().reshape(8, 12)
        elif architecture == "eqtransformer":
            waves = data["waveforms_enz60_noisy"].copy()
            picks = data["p_samples_60"].copy()
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        source_ids = [str(value) for value in data["source_ids"]]
        train_indices = np.asarray([source_ids.index(value) for value in TRAIN_SOURCE_IDS])
        validation_indices = np.asarray(
            [source_ids.index(value) for value in VALIDATION_SOURCE_IDS]
        )
    return {
        "waves": waves,
        "picks": picks,
        "train_waves": waves[train_indices].reshape(-1, 3, waves.shape[-1]),
        "train_picks": picks[train_indices].reshape(-1),
        "validation_waves": waves[validation_indices].reshape(-1, 3, waves.shape[-1]),
        "validation_picks": picks[validation_indices].reshape(-1),
        "validation_4d": waves[validation_indices],
        "validation_p_4d": picks[validation_indices],
        "receipt": receipt,
    }


def base_features(
    root: Path,
    medium_id: str,
    architecture: str,
    medium_data: dict,
    device: str,
) -> dict[str, np.ndarray]:
    output = root / "runs" / ADAPT_RUN / "medium_features" / architecture
    path = output / f"{medium_id}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name].copy() for name in data.files}
    model = load_model(root, architecture, device=device)
    prepared = prepare_input(
        model,
        torch.from_numpy(medium_data["validation_waves"].astype(np.float32)),
    ).to(device)
    frozen = frozen_representation(model, prepared)
    del model
    torch.cuda.empty_cache()
    physical = transparent_waveform_features(
        medium_data["validation_4d"], medium_data["validation_p_4d"]
    )
    physical = aggregate_physical_features(physical)
    shape = aligned_wave_shape(
        medium_data["validation_4d"], medium_data["validation_p_4d"]
    )
    arrays = {
        "physical_features": physical,
        "wave_shape": shape,
        "frozen_representation": frozen,
        "medium_id": np.asarray(medium_id),
    }
    atomic_npz(path, **arrays)
    return arrays


def adaptation_arrays(
    model,
    parent_state: dict[str, torch.Tensor],
    parameter_names: list[str],
) -> dict[str, np.ndarray]:
    adapted_state = model.state_dict()
    if model._seisstruct_contract["name"] == "phasenet":
        features = weight_block_features(parent_state, adapted_state)
    else:
        features = eqtransformer_weight_features(
            parent_state, adapted_state, parameter_names
        )
    arrays = {
        "weight_features": features,
        "parameter_names": np.asarray(parameter_names),
    }
    for index, name in enumerate(parameter_names):
        before = parent_state[name].detach().cpu()
        after = adapted_state[name].detach().cpu()
        arrays[f"parent_{index:02d}"] = before.numpy()
        arrays[f"adapted_{index:02d}"] = after.numpy()
        arrays[f"delta_{index:02d}"] = (after - before).numpy()
    return arrays


def train_one_seed(
    root: Path,
    architecture: str,
    medium_id: str,
    seed: int,
    device: str,
    prepared_train: torch.Tensor,
    train_picks: np.ndarray,
    prepared_validation: torch.Tensor,
    validation_picks: np.ndarray,
) -> dict:
    unit = root / "runs" / ADAPT_RUN / architecture / f"seed_{seed}" / medium_id
    arrays_path = unit / "adaptation.npz"
    metrics_path = unit / "metrics.json"
    if arrays_path.exists() and metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    set_determinism(seed)
    parent = load_model(root, architecture, device=device)
    parent_state = {name: value.detach().cpu().clone() for name, value in parent.state_dict().items()}
    parent_loss = full_loss(parent, prepared_validation, validation_picks)
    del parent
    torch.cuda.empty_cache()

    set_determinism(seed)
    adapted = load_model(root, architecture, device=device)
    selected = trainable_parameters(adapted)
    parameter_names = [name for name, _ in selected]
    optimizer = torch.optim.Adam([parameter for _, parameter in selected], lr=LEARNING_RATE)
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
        batch_x = prepared_train[indices]
        batch_p = torch.as_tensor(
            train_picks[indices], dtype=prepared_train.dtype, device=device
        )
        loss = p_loss(adapted, batch_x, batch_p)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {architecture}/{medium_id}/{seed}/{step}")
        loss.backward()
        for _, parameter in selected:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise RuntimeError(
                    f"Nonfinite gradient: {architecture}/{medium_id}/{seed}/{step}"
                )
        optimizer.step()
        history.append({"step": step, "loss": float(loss.detach().cpu())})
    adapted_loss = full_loss(adapted, prepared_validation, validation_picks)
    arrays = adaptation_arrays(adapted, parent_state, parameter_names)
    arrays.update(
        {
            "architecture": np.asarray(architecture),
            "medium_id": np.asarray(medium_id),
            "training_seed": np.asarray(seed),
        }
    )
    atomic_npz(arrays_path, **arrays)
    metrics = {
        "architecture": architecture,
        "medium_id": medium_id,
        "training_seed": seed,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "train_source_ids": list(TRAIN_SOURCE_IDS),
        "validation_source_ids": list(VALIDATION_SOURCE_IDS),
        "n_train_records": int(len(train_picks)),
        "n_validation_records": int(len(validation_picks)),
        "parent_validation_loss": parent_loss,
        "adapted_validation_loss": adapted_loss,
        "loss_improvement": parent_loss - adapted_loss,
        "selected_parameter_scalars": int(
            sum(parameter.numel() for _, parameter in selected)
        ),
        "selected_tensor_count": len(parameter_names),
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
        "arrays_sha256": sha256(arrays_path),
    }
    write_json(metrics_path, metrics)
    del adapted, optimizer
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--architecture", choices=("phasenet", "eqtransformer"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    root = args.root.resolve()
    manifest_path = root / "assets/synthetic/cloud_continuous/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [
        item
        for index, item in enumerate(manifest["media"])
        if index % args.shard_count == args.shard_index
    ]
    if args.limit is not None:
        selected = selected[: args.limit]
    receipt_dir = root / "runs" / ADAPT_RUN / args.architecture / "shards"
    started_all = time.monotonic()
    completed = []
    for index, item in enumerate(selected):
        medium_id = item["medium_id"]
        medium_data = load_medium_data(root, medium_id, args.architecture)
        base_features(root, medium_id, args.architecture, medium_data, args.device)
        template = load_model(root, args.architecture, device="cpu")
        prepared_train = prepare_input(
            template,
            torch.from_numpy(medium_data["train_waves"].astype(np.float32)),
        ).to(args.device)
        prepared_validation = prepare_input(
            template,
            torch.from_numpy(medium_data["validation_waves"].astype(np.float32)),
        ).to(args.device)
        del template
        torch.cuda.empty_cache()
        seed_metrics = []
        for seed in SEEDS:
            metric = train_one_seed(
                root,
                args.architecture,
                medium_id,
                seed,
                args.device,
                prepared_train,
                medium_data["train_picks"],
                prepared_validation,
                medium_data["validation_picks"],
            )
            seed_metrics.append(
                {
                    "seed": seed,
                    "parent_validation_loss": metric["parent_validation_loss"],
                    "adapted_validation_loss": metric["adapted_validation_loss"],
                    "loss_improvement": metric["loss_improvement"],
                }
            )
        completed.append(
            {
                "medium_id": medium_id,
                "target_anomaly": item["target_anomaly"],
                "radius_km": item["radius_km"],
                "depth_km": item["depth_km"],
                "vp_contrast_percent": item["vp_contrast_percent"],
                "group_fold": item["group_fold"],
                "group_role": item["group_role"],
                "seeds": seed_metrics,
            }
        )
        print(
            json.dumps(
                {
                    "architecture": args.architecture,
                    "medium": medium_id,
                    "completed": index + 1,
                    "of": len(selected),
                }
            ),
            flush=True,
        )
        del prepared_train, prepared_validation
        torch.cuda.empty_cache()
    write_json(
        receipt_dir / f"shard_{args.shard_index:02d}.json",
        {
            "architecture": args.architecture,
            "device": args.device,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "seeds": list(SEEDS),
            "completed_media": completed,
            "elapsed_seconds": time.monotonic() - started_all,
        },
    )
    print(
        json.dumps(
            {
                "status": "architecture_shard_completed",
                "architecture": args.architecture,
                "media": len(completed),
                "elapsed_seconds": time.monotonic() - started_all,
            }
        )
    )


if __name__ == "__main__":
    main()
