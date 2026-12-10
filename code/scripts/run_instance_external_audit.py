"""Run frozen regional checkpoints on the external INSTANCE waveform set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from seisstruct.models import load_model, model_contract, prepare_input
from seisstruct.runtime import (
    RunStore,
    atomic_bytes,
    atomic_json,
    atomic_npz,
    code_fingerprint,
    sha256_file,
)


REGIONS = ("NC_geographic_north", "NC_geographic_south")
MODEL_SEEDS = tuple(20261109 + 101 * index for index in range(8))
BATCH_SIZE = 16
CROP_SEED = 20261109 + 9000
INDEX_PATH = "data/indices/all_records.csv"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def _crop(wave: np.ndarray, p_sample: float, seed: int) -> tuple[np.ndarray, int, int]:
    npts = 3001
    p_sample = float(p_sample)
    lo = max(0, int(np.ceil(p_sample - 2200)))
    hi = min(wave.shape[1] - npts, int(np.floor(p_sample - 500)))
    if lo > hi:
        raise ValueError("Insufficient context for an INSTANCE 3001-sample crop")
    start = int(np.random.default_rng(seed).integers(lo, hi + 1))
    crop = np.asarray(wave[:, start:start + npts], dtype=np.float32)
    pick = int(round(p_sample - start))
    if not np.isfinite(crop).all() or not 500 <= pick <= 2200:
        raise ValueError("Invalid INSTANCE crop or adjusted P")
    return crop, pick, start


def _load_crops(root: Path, index: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    waves = np.empty((len(index), 3, 3001), dtype=np.float32)
    picks = np.empty(len(index), dtype=np.int64)
    failures = []
    for path_string, group in index.groupby("path", sort=False):
        path = root / path_string
        with h5py.File(path, "r") as archive:
            for output_index, row in group.iterrows():
                try:
                    full = np.asarray(archive[str(row.dataset_key)], dtype=np.float32)
                    if row.component_order != "ENZ" or float(row.sampling_rate) != 100.0:
                        raise ValueError("Unexpected component order or sampling rate")
                    full = full * float(row.unit_multiplier)
                    crop, pick, start = _crop(full, float(row.p_sample), CROP_SEED + int(output_index))
                    waves[output_index] = crop
                    picks[output_index] = pick
                except Exception as exc:
                    failures.append(
                        {
                            "record_id": row.record_id,
                            "error": str(exc),
                        }
                    )
    if failures:
        keep = ~index.record_id.isin({row["record_id"] for row in failures})
        waves = waves[keep.to_numpy()]
        picks = picks[keep.to_numpy()]
        index = index[keep].reset_index(drop=True)
    return waves, picks, index, failures


def _load_adapted_model(root: Path, adaptation_run: Path, model_seed: int,
                        region: str, device: str):
    path = (
        adaptation_run
        / "units"
        / f"model_{model_seed}"
        / region
        / "adaptation.npz"
    )
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    model = load_model(root, "phasenet", device)
    names = [str(value) for value in arrays["parameter_names"]]
    state = model.state_dict()
    for index, name in enumerate(names):
        tensor = torch.as_tensor(
            arrays[f"adapted_{index:02d}"],
            dtype=state[name].dtype,
            device=device,
        )
        if tuple(tensor.shape) != tuple(state[name].shape):
            raise ValueError(f"Adapted tensor mismatch: {model_seed}/{region}/{name}")
        state[name] = tensor
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _evaluate(model, prepared: torch.Tensor, picks: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    losses = []
    peak_errors = []
    with torch.no_grad():
        for start in range(0, len(picks), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(picks))
            batch_x = prepared[start:stop].to(device)
            batch_p = torch.as_tensor(
                picks[start:stop], dtype=torch.float32, device=device
            )
            output = model(batch_x)
            probability = output[:, 1, :].clamp(1e-7, 1 - 1e-7)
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
            loss = -10.0 * target * torch.log(probability) - (
                1.0 - target
            ) * torch.log1p(-probability)
            predicted = torch.argmax(probability, dim=1)
            losses.append(loss.mean(dim=1).detach().cpu().numpy())
            peak_errors.append((predicted - batch_p.long()).abs().cpu().numpy())
    return np.concatenate(losses), np.concatenate(peak_errors)


def _summarize(losses: np.ndarray, peak_errors: np.ndarray, metadata: pd.DataFrame) -> dict:
    frame = metadata[
        ["event_id", "sequence_group", "p_uncertainty_s"]
    ].copy()
    frame["loss"] = losses
    frame["peak_error_samples"] = peak_errors
    by_sequence = frame.groupby("sequence_group").loss.mean()
    high_confidence = frame.p_uncertainty_s.le(0.1).fillna(False)
    return {
        "records": len(frame),
        "events": int(frame.event_id.nunique()),
        "sequences": int(frame.sequence_group.nunique()),
        "mean_loss": float(frame.loss.mean()),
        "median_loss": float(frame.loss.median()),
        "sequence_equal_mean_loss": float(by_sequence.mean()),
        "sequence_loss_sd": float(by_sequence.std(ddof=1)),
        "median_abs_peak_error_s": float(
            np.median(frame.peak_error_samples) / 100.0
        ),
        "fraction_peak_error_le_0_05s": float(
            np.mean(frame.peak_error_samples <= 5)
        ),
        "fraction_peak_error_le_0_10s": float(
            np.mean(frame.peak_error_samples <= 10)
        ),
        "fraction_peak_error_le_0_20s": float(
            np.mean(frame.peak_error_samples <= 20)
        ),
        "high_confidence_records": int(high_confidence.sum()),
        "high_confidence_mean_loss": (
            float(frame.loc[high_confidence, "loss"].mean())
            if high_confidence.any()
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--adaptation-run", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    adaptation_run = root / "runs" / args.adaptation_run
    index_path = root / INDEX_PATH
    index = pd.read_csv(index_path, encoding="utf-8-sig", low_memory=False)
    instance = index[
        (index.dataset == "INSTANCE") & (index.split == "external_test")
    ].reset_index(drop=True)
    if len(instance) == 0:
        raise RuntimeError("No INSTANCE external_test records found")

    script = Path(__file__).resolve()
    contract = model_contract(root, "phasenet")
    input_paths = [
        index_path,
        adaptation_run / "run_manifest.json",
        root / contract["weight_path"],
        root / contract["metadata_path"],
        script,
    ]
    config = {
        "purpose": "S-PARC extension E4: frozen external INSTANCE inference",
        "version": "e4-v1",
        "adaptation_run": adaptation_run.name,
        "regions": list(REGIONS),
        "model_seeds": list(MODEL_SEEDS),
        "crop_seed": CROP_SEED,
        "batch_size": BATCH_SIZE,
        "metrics": [
            "Gaussian P-label loss",
            "absolute peak error",
            "high-confidence p_uncertainty<=0.1s subset",
        ],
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
    run_id = f"sparc_extension_20261109_e4_{identity}"
    store = RunStore(root, run_id, config)
    store.status(execution="running", scope="external INSTANCE inference")

    waves, picks, metadata, failures = _load_crops(root, instance)
    if len(metadata) == 0:
        raise RuntimeError("No external records passed crop preprocessing")
    preprocessing_model = load_model(root, "phasenet", "cpu")
    prepared = prepare_input(
        preprocessing_model,
        torch.from_numpy(waves),
    )
    del preprocessing_model

    summary_rows = []
    per_record_arrays = {}
    models = [("parent", "parent")] + [
        (region, f"{region}|seed={seed}")
        for seed in MODEL_SEEDS
        for region in REGIONS
    ]
    for model_group, model_label in models:
        if model_group == "parent":
            model = load_model(root, "phasenet", args.device)
        else:
            seed = int(model_label.split("seed=")[1])
            model = _load_adapted_model(
                root, adaptation_run, seed, model_group, args.device
            )
        losses, errors = _evaluate(model, prepared, picks, args.device)
        summary = _summarize(losses, errors, metadata)
        summary.update({"model_group": model_group, "model_label": model_label})
        summary_rows.append(summary)
        per_record_arrays[model_label] = {"loss": losses, "peak_error_samples": errors}
        del model
        torch.cuda.empty_cache()

    record = metadata[
        [
            "record_id",
            "event_id",
            "sequence_group",
            "station_id",
            "p_uncertainty_s",
            "p_sample",
        ]
    ].copy()
    record["crop_p_sample"] = picks
    record.to_csv(
        store.path / "analysis/external_records.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_csv(
        store.path / "analysis/model_summary.csv",
        summary_rows,
        [
            "model_group",
            "model_label",
            "records",
            "events",
            "sequences",
            "mean_loss",
            "median_loss",
            "sequence_equal_mean_loss",
            "sequence_loss_sd",
            "median_abs_peak_error_s",
            "fraction_peak_error_le_0_05s",
            "fraction_peak_error_le_0_10s",
            "fraction_peak_error_le_0_20s",
            "high_confidence_records",
            "high_confidence_mean_loss",
        ],
    )
    atomic_npz(
        store.path / "analysis/per_record_metrics.npz",
        **{
            f"{label.replace('|', '__')}__{name}": value
            for label, arrays in per_record_arrays.items()
            for name, value in arrays.items()
        },
    )
    group_summary = {}
    for group in ("parent", *REGIONS):
        subset = [row for row in summary_rows if row["model_group"] == group]
        group_summary[group] = {
            "n_models": len(subset),
            "mean_loss_over_models": float(np.mean([row["mean_loss"] for row in subset])),
            "sd_loss_over_models": float(np.std([row["mean_loss"] for row in subset], ddof=1))
            if len(subset) > 1
            else None,
            "mean_sequence_equal_loss_over_models": float(
                np.mean([row["sequence_equal_mean_loss"] for row in subset])
            ),
            "median_abs_peak_error_s_over_models": float(
                np.median([row["median_abs_peak_error_s"] for row in subset])
            ),
        }
    summary = {
        "run_id": run_id,
        "attempted_records": len(instance),
        "evaluated_records": len(metadata),
        "preprocessing_failures": failures,
        "regions": list(REGIONS),
        "model_seeds": list(MODEL_SEEDS),
        "group_summary": group_summary,
        "claim_boundary": (
            "INSTANCE is an external distribution-shift check. It was not used "
            "to select regions, seeds, thresholds, or preprocessing, and it does "
            "not provide a structural ground truth."
        ),
    }
    atomic_json(store.path / "analysis/summary.json", summary)
    if failures:
        write_csv(
            store.path / "analysis/preprocessing_failures.csv",
            failures,
            ["record_id", "error"],
        )
    with store.lock():
        store.commit_unit(
            "external_inference",
            [
                store.path / "analysis/model_summary.csv",
                store.path / "analysis/per_record_metrics.npz",
                store.path / "analysis/external_records.csv",
                store.path / "analysis/summary.json",
            ],
            {
                "evaluated_records": len(metadata),
                "failures": len(failures),
            },
        )
        store.status(
            execution="completed",
            acceptance="reviewed_extension",
            evaluated_records=len(metadata),
            failures=len(failures),
        )
        store.handoff(
            "# E4 handoff\n\n"
            f"- Run: `{run_id}`\n"
            f"- Evaluated external records: {len(metadata)}\n"
            f"- Preprocessing failures: {len(failures)}\n"
            "- External performance is distribution-shift evidence only.\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
