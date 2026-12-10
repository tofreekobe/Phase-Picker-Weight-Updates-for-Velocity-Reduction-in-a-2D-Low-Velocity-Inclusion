"""Generate native 60 s cloud waveforms and matched 30 s PhaseNet crops.

One process owns one device and one deterministic medium shard. Waveform files
are immutable and resumable. No model training occurs in this script.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from seisstruct.physics import double_couple_moment, simulate


SOURCE_IDS = ("S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08")
TRAIN_SOURCE_IDS = ("S01", "S03", "S05", "S07")
VALIDATION_SOURCE_IDS = ("S02", "S04", "S06", "S08")
NOISE_PERCENT = 5.0
EQT_SAMPLES = 6000
PN_SAMPLES = 3001
PN_PRE_SAMPLES = 1000
OUTPUT_RUN = "cloud_continuous_data_20261115"


def stable_integer(*parts: object) -> int:
    text = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def simulation_config(base: dict) -> dict:
    config = copy.deepcopy(base)
    config["purpose"] = "calibration"
    config["medium_manifest"] = "assets/synthetic/cloud_continuous/manifest.json"
    config["geometry_path"] = "assets/synthetic/geometry.json"
    config["source"] = {
        **config["source"],
        "moment_tensor_yx_per_length_n": double_couple_moment(60.0, 1e12).tolist(),
        "peak_time_s": 0.75,
    }
    config["time"] = {
        **config["time"],
        "duration_s": 60.0,
        "initial_forward_dt_s": 0.005,
        "output_sampling_rate_hz": 100.0,
        "output_samples": 6001,
    }
    return config


def _shift_to_native(waveform: np.ndarray, p_samples: np.ndarray, source_id: str,
                     receiver_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translate each receiver waveform to a deterministic native 6000-sample window."""
    if waveform.shape != (len(receiver_ids), 3, 6001):
        raise ValueError(f"Unexpected simulation shape: {waveform.shape}")
    shifted = np.zeros((len(receiver_ids), 3, EQT_SAMPLES), dtype=np.float32)
    shifts = np.zeros(len(receiver_ids), dtype=np.int32)
    shifted_p = np.zeros(len(receiver_ids), dtype=np.int32)
    for receiver_index, receiver_id in enumerate(receiver_ids):
        shift = 1100 + stable_integer(20261115, source_id, receiver_id) % 900
        keep = EQT_SAMPLES - shift
        shifted[receiver_index, :, shift:] = waveform[receiver_index, :, :keep]
        p = int(round(float(p_samples[receiver_index]))) + shift
        if not 0 <= p < EQT_SAMPLES:
            raise ValueError(f"Shifted P outside native window: {p}")
        shifts[receiver_index] = shift
        shifted_p[receiver_index] = p
    return shifted, shifted_p, shifts


def _phase_net_crop(waveforms: np.ndarray, p_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    records = waveforms.reshape(-1, 3, EQT_SAMPLES)
    picks = p_samples.reshape(-1)
    crops = []
    local_picks = []
    for waveform, pick in zip(records, picks):
        start = int(np.clip(int(pick) - PN_PRE_SAMPLES, 0, EQT_SAMPLES - PN_SAMPLES))
        crop = waveform[:, start:start + PN_SAMPLES]
        local = int(pick) - start
        if crop.shape != (3, PN_SAMPLES) or not 0 <= local < PN_SAMPLES:
            raise ValueError("Invalid PhaseNet crop")
        crops.append(crop)
        local_picks.append(local)
    return np.asarray(crops, dtype=np.float32), np.asarray(local_picks, dtype=np.int32)


def _noise_from_reference(
    reference: np.ndarray,
    reference_p: np.ndarray,
    receiver_ids: list[str],
    medium_id: str,
) -> np.ndarray:
    """Draw one reproducible noise realization per medium/source/receiver.

    Binding the random stream to the medium is essential: the twelve null
    media are independent observation realizations of one homogeneous Earth.
    They must not reuse the same noise vector across cross-validation folds.
    """
    records = reference.reshape(-1, 3, EQT_SAMPLES)
    picks = reference_p.reshape(-1)
    noise = np.zeros_like(records)
    for source_index, source_id in enumerate(SOURCE_IDS):
        for receiver_index, receiver_id in enumerate(receiver_ids):
            index = source_index * len(receiver_ids) + receiver_index
            waveform = records[index]
            pick = picks[index]
            p = int(pick)
            window = waveform[:, max(0, p - 20):min(EQT_SAMPLES, p + 20)]
            scale = NOISE_PERCENT / 100.0 * float(
                np.sqrt(np.mean(window.astype(np.float64) ** 2))
            )
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid reference noise scale")
            rng = np.random.default_rng(
                stable_integer(20261115, "noise", medium_id, source_id, receiver_id)
            )
            noise[index] = (
                rng.standard_normal((3, EQT_SAMPLES)).astype(np.float32) * scale
            )
    return noise


def _validate_null_noise_realizations(wave_dir: Path, media: list[dict]) -> dict | None:
    """Require twelve independent noise residuals for the homogeneous model."""
    null_ids = sorted(
        item["medium_id"] for item in media if item["target_anomaly"] == 0
    )
    if len(null_ids) != 12:
        raise ValueError(f"Expected twelve null media, found {len(null_ids)}")
    clean_digests = set()
    residual_digests = {}
    for medium_id in null_ids:
        path = wave_dir / f"{medium_id}.npz"
        if not path.exists():
            raise ValueError(f"Cannot validate missing null medium: {medium_id}")
        with np.load(path, allow_pickle=False) as data:
            clean = data["waveforms_enz60_clean"]
            noisy = data["waveforms_enz60_noisy"]
            residual = noisy - clean
        clean_digests.add(hashlib.sha256(clean.tobytes()).hexdigest())
        residual_digests[medium_id] = hashlib.sha256(
            residual.tobytes()
        ).hexdigest()
    if len(clean_digests) != 1:
        raise RuntimeError("Null media clean waveforms are not a shared model")
    if len(set(residual_digests.values())) != len(null_ids):
        raise RuntimeError("Null media reuse the same noise realization")
    return {
        "status": "null_noise_independent",
        "n_null": len(null_ids),
        "n_unique_clean": len(clean_digests),
        "n_unique_noise_residuals": len(set(residual_digests.values())),
        "noise_residual_sha256": residual_digests,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard index")
    root = args.root.resolve()
    medium_manifest_path = root / "assets/synthetic/cloud_continuous/manifest.json"
    medium_manifest = json.loads(medium_manifest_path.read_text(encoding="utf-8"))
    base = json.loads((root / "configs/synthetic_v4.json").read_text(encoding="utf-8"))
    config = simulation_config(base)
    geometry = json.loads((root / "assets/synthetic/geometry.json").read_text(encoding="utf-8"))
    receiver_ids = [item["receiver_id"] for item in geometry["receivers"]]
    if len(receiver_ids) != 12:
        raise ValueError("Cloud experiment requires 12 receivers")

    output = root / "runs" / OUTPUT_RUN
    wave_dir = output / "waveforms"
    wave_dir.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    write_json(
        output / "config.json",
        {
            "run_id": OUTPUT_RUN,
            "purpose": "scientific_training_input_generation",
            "device": args.device,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "config_sha256": config_hash,
            "medium_manifest_sha256": sha256(medium_manifest_path),
            "noise_percent": NOISE_PERCENT,
            "phase_net_pre_samples": PN_PRE_SAMPLES,
        },
    )

    reference_id = "N00"
    reference: dict[str, np.ndarray] | None = None
    media = medium_manifest["media"]
    selected = [
        item for index, item in enumerate(media)
        if index % args.shard_count == args.shard_index
    ]
    if args.limit is not None:
        selected = selected[: args.limit]

    started_all = time.monotonic()
    for media_index, item in enumerate(selected):
        medium_id = item["medium_id"]
        out_path = wave_dir / f"{medium_id}.npz"
        receipt_path = wave_dir / f"{medium_id}.json"
        if out_path.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("sha256") == sha256(out_path):
                print(json.dumps({"medium": medium_id, "status": "resume_skip"}), flush=True)
                continue

        if reference is None:
            ref_waves = []
            ref_picks = []
            for source_id in SOURCE_IDS:
                out = simulate(root, reference_id, source_id, config, device=args.device)
                waveform, p, _ = _shift_to_native(
                    out["waveform_enz_m_s"], out["diagnostic_p_time_s"] * 100.0,
                    source_id, receiver_ids
                )
                ref_waves.append(waveform)
                ref_picks.append(p)
            reference = {
                "waveforms": np.asarray(ref_waves, dtype=np.float32),
                "p_samples": np.asarray(ref_picks, dtype=np.int32),
            }
            if reference["waveforms"].shape != (8, 12, 3, EQT_SAMPLES):
                raise ValueError("Unexpected reference array shape")
        noise = _noise_from_reference(
            reference["waveforms"],
            reference["p_samples"],
            receiver_ids,
            medium_id,
        )
        clean = []
        p60 = []
        shift_rows = []
        diagnostics = []
        source_elapsed = []
        for source_id in SOURCE_IDS:
            source_started = time.monotonic()
            out = simulate(root, medium_id, source_id, config, device=args.device)
            waveform, p, shift = _shift_to_native(
                out["waveform_enz_m_s"], out["diagnostic_p_time_s"] * 100.0,
                source_id, receiver_ids
            )
            clean.append(waveform)
            p60.append(p)
            shift_rows.append(shift)
            diagnostics.append(np.asarray(out["diagnostic_p_time_s"], dtype=np.float64))
            source_elapsed.append(time.monotonic() - source_started)
        clean_array = np.asarray(clean, dtype=np.float32)
        p_array = np.asarray(p60, dtype=np.int32)
        noisy = (clean_array + noise.reshape(8, 12, 3, EQT_SAMPLES)).astype(np.float32)
        pn_clean, pn_p = _phase_net_crop(clean_array, p_array)
        pn_noisy, pn_p_from_noisy = _phase_net_crop(noisy, p_array)
        if not np.array_equal(pn_p, pn_p_from_noisy):
            raise RuntimeError("PhaseNet crop changed P sample")

        arrays = {
            "waveforms_enz60_clean": clean_array,
            "waveforms_enz60_noisy": noisy,
            "waveforms_enz30_clean": pn_clean,
            "waveforms_enz30_noisy": pn_noisy,
            "p_samples_60": p_array,
            "p_samples_30": pn_p,
            "shift_samples": np.asarray(shift_rows, dtype=np.int32),
            "diagnostic_p_samples_60": np.asarray(diagnostics, dtype=np.float64) * 100.0,
            "source_ids": np.asarray(SOURCE_IDS),
            "receiver_ids": np.asarray(receiver_ids),
            "train_source_ids": np.asarray(TRAIN_SOURCE_IDS),
            "validation_source_ids": np.asarray(VALIDATION_SOURCE_IDS),
        }
        atomic_npz(out_path, **arrays)
        receipt = {
            "medium_id": medium_id,
            "target_anomaly": item["target_anomaly"],
            "radius_km": item["radius_km"],
            "depth_km": item["depth_km"],
            "vp_contrast_percent": item["vp_contrast_percent"],
            "group_fold": item["group_fold"],
            "group_role": item["group_role"],
            "samples_60": EQT_SAMPLES,
            "samples_30": PN_SAMPLES,
            "sampling_rate_hz": 100,
            "component_order": "ENZ",
            "unit": "m/s",
            "noise": "paired 5% of N00 source-receiver P-window RMS",
            "noise_realization": (
                "independent deterministic stream keyed by medium, source and receiver"
            ),
            "source_elapsed_seconds": source_elapsed,
            "elapsed_seconds": float(sum(source_elapsed)),
            "sha256": sha256(out_path),
            "scientific_scope": "controlled relative comparison; not full stage-3 source/radiation acceptance",
        }
        write_json(receipt_path, receipt)
        print(
            json.dumps(
                {
                    "medium": medium_id,
                    "status": "completed",
                    "index_in_shard": media_index,
                    "of": len(selected),
                    "elapsed_seconds": receipt["elapsed_seconds"],
                }
            ),
            flush=True,
        )

    review = (
        _validate_null_noise_realizations(wave_dir, media)
        if args.shard_count == 1 and args.limit is None
        else {
            "status": "deferred_until_all_shards_complete",
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
        }
    )
    write_json(output / "null_noise_validation.json", review)
    write_json(
        output / "shard_receipts" / f"shard_{args.shard_index:02d}.json",
        {
            "run_id": OUTPUT_RUN,
            "device": args.device,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "selected_media": [item["medium_id"] for item in selected],
            "completed_media": sum(
                1 for item in selected
                if (wave_dir / f"{item['medium_id']}.npz").exists()
                and (wave_dir / f"{item['medium_id']}.json").exists()
            ),
            "elapsed_seconds": time.monotonic() - started_all,
        },
    )
    print(
        json.dumps(
            {
                "status": "shard_completed",
                "shard_index": args.shard_index,
                "media": len(selected),
                "elapsed_seconds": time.monotonic() - started_all,
            }
        )
    )


if __name__ == "__main__":
    main()
