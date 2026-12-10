"""Materialize the pre-registered 72-anomaly + 12-null cloud medium library.

The generator is deterministic. It writes only material arrays and a manifest;
waveforms, labels, noise, models, and scientific inferences are produced later.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SHAPE = (160, 240)
DX = 100.0
X_M = np.arange(SHAPE[1]) * DX + DX / 2
DEPTH_M = np.arange(SHAPE[0]) * DX + DX / 2
VP_BACKGROUND = 6000.0
VS_BACKGROUND = 3464.0
DENSITY = 2700.0
RADII_KM = (0.4, 0.6, 0.9, 1.2, 1.8, 2.6)
DEPTHS_KM = (3.0, 5.0, 7.0, 9.0)
CONTRASTS_PERCENT = (2.0, 5.0, 9.0)
ANOMALY_X_KM = 12.0
NULL_COUNT = 12
GENERATOR_VERSION = "cloud-continuous-v1"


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


def arrays_for_circle(radius_m: float, depth_m: float, contrast_percent: float) -> dict[str, np.ndarray]:
    xx = X_M[None, :]
    zz = DEPTH_M[:, None]
    mask = (xx - ANOMALY_X_KM * 1000.0) ** 2 + (zz - depth_m) ** 2 <= radius_m**2
    if not mask.any():
        raise ValueError("Anomaly contains no grid cells")
    scale = 1.0 - contrast_percent / 100.0
    vp = np.where(mask, VP_BACKGROUND * scale, VP_BACKGROUND).astype(np.float32)
    vs = np.where(mask, VS_BACKGROUND * scale, VS_BACKGROUND).astype(np.float32)
    density = np.full(SHAPE, DENSITY, dtype=np.float32)
    return {
        "low_velocity_mask": mask.astype(np.uint8),
        "vp_m_s": vp,
        "vs_m_s": vs,
        "density_kg_m3": density,
        "x_m": X_M.astype(np.float32),
        "depth_m": DEPTH_M.astype(np.float32),
    }


def arrays_for_null() -> dict[str, np.ndarray]:
    return {
        "low_velocity_mask": np.zeros(SHAPE, dtype=np.uint8),
        "vp_m_s": np.full(SHAPE, VP_BACKGROUND, dtype=np.float32),
        "vs_m_s": np.full(SHAPE, VS_BACKGROUND, dtype=np.float32),
        "density_kg_m3": np.full(SHAPE, DENSITY, dtype=np.float32),
        "x_m": X_M.astype(np.float32),
        "depth_m": DEPTH_M.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", default="assets/synthetic/cloud_continuous")
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve()
    if not output.is_relative_to(root):
        raise ValueError("Output outside project root")
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("generator_version") != GENERATOR_VERSION:
            raise ValueError("Existing medium library has another generator version")
        print(json.dumps({"status": "already_materialized", "manifest": str(manifest_path)}))
        return

    media = []
    for radius_index, radius_km in enumerate(RADII_KM):
        for depth_index, depth_km in enumerate(DEPTHS_KM):
            for contrast_index, contrast in enumerate(CONTRASTS_PERCENT):
                medium_id = f"C{radius_index}{depth_index}{contrast_index}"
                arrays = arrays_for_circle(radius_km * 1000.0, depth_km * 1000.0, contrast)
                path = output / f"{medium_id}_si.npz"
                atomic_npz(path, **arrays)
                mask = arrays["low_velocity_mask"].astype(bool)
                coords = np.argwhere(mask)
                fold = (radius_index + 2 * depth_index + contrast_index) % 6
                media.append(
                    {
                        "medium_id": medium_id,
                        "target_anomaly": 1,
                        "radius_km": radius_km,
                        "depth_km": depth_km,
                        "vp_contrast_percent": contrast,
                        "center_x_km": ANOMALY_X_KM,
                        "group_fold": fold,
                        "group_role": "discovery" if fold < 3 else "confirmation",
                        "path": path.name,
                        "sha256": sha256(path),
                        "n_anomaly_cells": int(mask.sum()),
                        "centroid_depth_km": float(DEPTH_M[coords[:, 0]].mean() / 1000.0),
                        "centroid_x_km": float(X_M[coords[:, 1]].mean() / 1000.0),
                    }
                )

    null_arrays = arrays_for_null()
    for index in range(NULL_COUNT):
        medium_id = f"N{index:02d}"
        path = output / f"{medium_id}_si.npz"
        atomic_npz(path, **null_arrays)
        media.append(
            {
                "medium_id": medium_id,
                "target_anomaly": 0,
                "radius_km": 0.0,
                "depth_km": None,
                "vp_contrast_percent": 0.0,
                "center_x_km": None,
                "group_fold": index % 6,
                "group_role": "discovery" if index % 6 < 3 else "confirmation",
                "path": path.name,
                "sha256": sha256(path),
                "n_anomaly_cells": 0,
                "centroid_depth_km": None,
                "centroid_x_km": None,
            }
        )

    ids = [item["medium_id"] for item in media]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate medium IDs")
    manifest = {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "status": "materialized_not_simulated",
        "seed": args.seed,
        "grid": {
            "shape_yx": list(SHAPE),
            "spacing_m": DX,
            "physical_extent_xz_m": [24000.0, 16000.0],
            "vp_background_m_s": VP_BACKGROUND,
            "vs_background_m_s": VS_BACKGROUND,
            "density_kg_m3": DENSITY,
        },
        "design": {
            "radii_km": list(RADII_KM),
            "depths_km": list(DEPTHS_KM),
            "vp_contrast_percent": list(CONTRASTS_PERCENT),
            "anomaly_x_km": ANOMALY_X_KM,
            "n_anomaly_media": len(RADII_KM) * len(DEPTHS_KM) * len(CONTRASTS_PERCENT),
            "n_null_media": NULL_COUNT,
            "group_role_rule": "fold 0-2 discovery, fold 3-5 confirmation; fold assigned before outcomes",
            "null_note": "Null files are physically identical homogeneous models; IDs encode independent observation/noise realizations, not independent geology.",
        },
        "media": media,
        "scientific_boundary": [
            "single circular low-velocity anomaly",
            "2D isotropic P-SV, no free surface or attenuation",
            "known generator parameters are not true 3D Earth labels",
            "waveforms and labels not yet generated",
        ],
    }
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "status": "materialized",
                "manifest": str(manifest_path),
                "media": len(media),
                "anomalies": sum(item["target_anomaly"] for item in media),
                "nulls": sum(1 - item["target_anomaly"] for item in media),
            }
        )
    )


if __name__ == "__main__":
    main()
