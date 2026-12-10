"""Measure a finite-difference waveform-sensitivity ladder for S-PARC layer R."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.ndimage import label

from seisstruct.physics import double_couple_moment, simulate
from seisstruct.runtime import (
    RunStore,
    atomic_bytes,
    atomic_json,
    atomic_npz,
    code_fingerprint,
    sha256_file,
)


SCALE_RADII_M = (200., 400., 800., 1200., 1600., 2400., 3200.)
AMPLITUDES = (0.07, 0.09)
SOURCE_IDS = ("S01", "S03", "S05", "S07")
MAIN_FREQUENCY_HZ = 2.
VP_BACKGROUND = 6000.
VS_BACKGROUND = 3464.
DENSITY = 2700.
GRID_SPACING_M = 100.
SHAPE = (160, 240)
CENTROID_YX = (59.5, 119.5)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode("utf-8-sig"))


def generate_scale_media(root: Path) -> dict:
    folder = root / "assets/synthetic"
    manifest_path = folder / "sparc_resolution_manifest.json"
    media = []
    expected_ids = []
    for radius in SCALE_RADII_M:
        y, x = np.indices(SHAPE)
        physical_y = (y + .5) * GRID_SPACING_M
        physical_x = (x + .5) * GRID_SPACING_M
        center_y = (CENTROID_YX[0] + .5) * GRID_SPACING_M
        center_x = (CENTROID_YX[1] + .5) * GRID_SPACING_M
        mask = (physical_y - center_y) ** 2 + (physical_x - center_x) ** 2 <= radius ** 2
        if mask.sum() == 0:
            raise ValueError("Scale anomaly contains no cells")
        for amplitude in AMPLITUDES:
            medium_id = f"SPARC_r{int(radius):04d}_a{int(amplitude*100):02d}"
            expected_ids.append(medium_id)
            path = folder / f"{medium_id}_si.npz"
            arrays = {
                "low_velocity_mask": mask,
                "vp_m_s": np.where(mask, VP_BACKGROUND * (1. - amplitude), VP_BACKGROUND).astype(np.float32),
                "vs_m_s": np.where(mask, VS_BACKGROUND * (1. - amplitude), VS_BACKGROUND).astype(np.float32),
                "density_kg_m3": np.full(SHAPE, DENSITY, np.float32),
                "x_m": np.arange(SHAPE[1]) * GRID_SPACING_M + GRID_SPACING_M / 2,
                "depth_m": np.arange(SHAPE[0]) * GRID_SPACING_M + GRID_SPACING_M / 2,
            }
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if set(old.files) != set(arrays) or any(not np.array_equal(old[k], arrays[k]) for k in arrays):
                        raise ValueError(f"Existing scale medium differs: {path}")
            else:
                atomic_npz(path, **arrays)
            media.append({
                "medium_id": medium_id,
                "radius_m": radius,
                "amplitude_fraction": amplitude,
                "path": path.name,
                "sha256": sha256_file(path),
                "low_velocity_cells": int(mask.sum()),
            })
    manifest = {
        "purpose": "S-PARC resolution and finite-difference waveform sensitivity",
        "scale_radii_m": list(SCALE_RADII_M),
        "amplitude_fractions": list(AMPLITUDES),
        "background_vp_m_s": VP_BACKGROUND,
        "background_vs_m_s": VS_BACKGROUND,
        "density_kg_m3": DENSITY,
        "centroid_yx_m": [
            (CENTROID_YX[0] + .5) * GRID_SPACING_M,
            (CENTROID_YX[1] + .5) * GRID_SPACING_M,
        ],
        "media": media,
        "limitations": [
            "finite-difference waveform sensitivity is not an adjoint sensitivity kernel",
            "circular heterogeneous anomaly only; no source uncertainty or attenuation",
            "single centroid and one fixed frequency; not a global resolution law",
        ],
    }
    atomic_json(manifest_path, manifest)
    if sorted(item["medium_id"] for item in media) != sorted(expected_ids):
        raise RuntimeError("Scale manifest identity failure")
    return manifest


def complete_units(root: Path, store: RunStore, config: dict, source_names: list[str],
                   medium_ids: list[str], manifest_path: str | None) -> dict[str, dict]:
    outputs = {}
    base_config = dict(config)
    for medium_id in medium_ids:
        current_config = dict(base_config)
        if manifest_path is not None and medium_id != "M0":
            current_config["medium_manifest"] = manifest_path
        else:
            current_config.pop("medium_manifest", None)
        unit_id = f"simulate_{medium_id}"
        path = store.path / "units" / unit_id / "waveforms.npz"
        if store.unit_complete(unit_id):
            with np.load(path, allow_pickle=False) as data:
                outputs[medium_id] = {key: data[key].copy() for key in data.files}
            continue
        waves, p_times = [], []
        for source_id in source_names:
            result = simulate(
                root, medium_id, source_id, current_config, device=config["device"]
            )
            waves.append(result["waveform_enz_m_s"])
            p_times.append(result["diagnostic_p_time_s"])
        arrays = {
            "waveforms_enz_m_s": np.asarray(waves, dtype=np.float32),
            "diagnostic_p_time_s": np.asarray(p_times, dtype=np.float64),
            "source_ids": np.asarray(source_names),
        }
        atomic_npz(path, **arrays)
        metadata = {
            "medium_id": medium_id,
            "sources": source_names,
            "shape": list(arrays["waveforms_enz_m_s"].shape),
            "label_status": "diagnostic_not_validated",
            "scientific_validation_passed": False,
        }
        metadata_path = path.parent / "metadata.json"
        atomic_json(metadata_path, metadata)
        with store.lock():
            store.commit_unit(unit_id, [path, metadata_path], metadata)
        outputs[medium_id] = arrays
    return outputs


def sensitivity_rows(data: dict[str, dict], source_names: list[str]) -> tuple[list[dict], list[dict]]:
    m0 = data["M0"]
    source_rows = []
    aggregate_rows = []
    for radius in SCALE_RADII_M:
        per_source_ratio = []
        per_source_fraction = []
        for source_index, source_id in enumerate(source_names):
            id_lo = f"SPARC_r{int(radius):04d}_a{int(AMPLITUDES[0]*100):02d}"
            id_hi = f"SPARC_r{int(radius):04d}_a{int(AMPLITUDES[1]*100):02d}"
            wave_lo = data[id_lo]["waveforms_enz_m_s"][source_index]
            wave_hi = data[id_hi]["waveforms_enz_m_s"][source_index]
            difference = wave_hi.astype(np.float64) - wave_lo.astype(np.float64)
            difference_rms = np.sqrt(np.mean(difference ** 2, axis=(1, 2)))
            p_time = m0["diagnostic_p_time_s"][source_index]
            p_index = np.rint(p_time * 100.).astype(int)
            m0_wave = m0["waveforms_enz_m_s"][source_index].astype(np.float64)
            noise_rms = 0.05 * np.array([
                np.sqrt(np.mean(m0_wave[i, :, max(0, p_index[i] - 20):p_index[i] + 20] ** 2))
                for i in range(m0_wave.shape[0])
            ])
            ratio = difference_rms / np.maximum(noise_rms, 1e-30)
            row = {
                "radius_m": radius,
                "source_id": source_id,
                "median_difference_rms": float(np.median(difference_rms)),
                "median_difference_to_noise": float(np.median(ratio)),
                "fraction_records_ratio_gt2": float(np.mean(ratio > 2.)),
                "fraction_records_ratio_gt3": float(np.mean(ratio > 3.)),
                "finite_difference_sensitivity": float(np.median(difference_rms) / np.diff(AMPLITUDES)[0]),
            }
            source_rows.append(row)
            per_source_ratio.append(row["median_difference_to_noise"])
            per_source_fraction.append(row["fraction_records_ratio_gt2"])
        aggregate_rows.append({
            "radius_m": radius,
            "diameter_m": 2. * radius,
            "shear_half_wavelength_m": VS_BACKGROUND / (2. * MAIN_FREQUENCY_HZ),
            "radius_over_shear_half_wavelength": radius / (VS_BACKGROUND / (2. * MAIN_FREQUENCY_HZ)),
            "median_difference_to_noise": float(np.median(per_source_ratio)),
            "min_source_median": float(np.min(per_source_ratio)),
            "max_source_median": float(np.max(per_source_ratio)),
            "median_fraction_records_ratio_gt2": float(np.median(per_source_fraction)),
            "detectable": bool(np.median(per_source_ratio) >= 2. and np.median(per_source_fraction) >= .5),
        })
    return source_rows, aggregate_rows


def current_f_component_radii(root: Path) -> list[dict]:
    manifest = json.loads(
        (root / "assets/synthetic/layout_manifest.json").read_text(encoding="utf-8")
    )
    radii = []
    for pair in manifest["pairs"]:
        with np.load(root / "assets/synthetic" / pair["F"]["path"], allow_pickle=False) as data:
            mask = data["low_velocity_mask"]
        components, count = label(mask, np.ones((3, 3)))
        for component in range(1, count + 1):
            yy, xx = np.where(components == component)
            width_m = (xx.max() - xx.min() + 1) * GRID_SPACING_M
            height_m = (yy.max() - yy.min() + 1) * GRID_SPACING_M
            radii.append(min(width_m, height_m) / 2.)
    unique, counts = np.unique(np.asarray(radii), return_counts=True)
    return [
        {"radius_m": float(radius), "count": int(count)}
        for radius, count in zip(unique, counts)
    ]


def plot_resolution(source_rows: list[dict], aggregate_rows: list[dict],
                    component_radii: list[dict], output: Path) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colors = {
        "S01": "#4C78A8", "S03": "#F58518", "S05": "#54A24B", "S07": "#B279A2"
    }
    for source_id in SOURCE_IDS:
        subset = [row for row in source_rows if row["source_id"] == source_id]
        axes[0].plot(
            [row["radius_m"] / 1000 for row in subset],
            [max(row["median_difference_to_noise"], 1e-3) for row in subset],
            "o-", color=colors[source_id], label=source_id,
        )
    axes[0].axhline(2., color="#B22222", linestyle=":", linewidth=1.5, label="2× noise")
    axes[0].axvline(
        VS_BACKGROUND / (2. * MAIN_FREQUENCY_HZ) / 1000,
        color="0.5", linestyle="--", linewidth=1, label="Vs half-wavelength",
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks(np.asarray(SCALE_RADII_M) / 1000)
    axes[0].set_xticklabels([f"{value/1000:g}" for value in SCALE_RADII_M])
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].set_xlabel("Anomaly radius (km)")
    axes[0].set_ylabel("Waveform difference / M0 noise RMS")
    axes[0].set_title("Finite-difference waveform sensitivity")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    radii = np.asarray([row["radius_m"] / 1000 for row in aggregate_rows])
    fraction = np.asarray([row["median_fraction_records_ratio_gt2"] for row in aggregate_rows])
    axes[1].plot(radii, fraction, "o-", color="#2F6B8F", linewidth=2)
    for item in component_radii:
        axes[1].axvline(item["radius_m"] / 1000, color="#D17A22", alpha=.25, linewidth=.8)
    axes[1].axvline(
        VS_BACKGROUND / (2. * MAIN_FREQUENCY_HZ) / 1000,
        color="0.5", linestyle="--", linewidth=1,
    )
    axes[1].set_xscale("log")
    axes[1].set_xticks(np.asarray(SCALE_RADII_M) / 1000)
    axes[1].set_xticklabels([f"{value/1000:g}" for value in SCALE_RADII_M])
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Anomaly radius (km)")
    axes[1].set_ylabel("Fraction of records > 2× noise")
    axes[1].set_title("Scale-resolved detectability")
    outputs = []
    for suffix, kwargs in ((".png", {"dpi": 300}), (".pdf", {}), (".svg", {})):
        target = output.with_suffix(suffix)
        figure.savefig(target, bbox_inches="tight", **kwargs)
        outputs.append(target)
    plt.close(figure)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = generate_scale_media(root)
    manifest_path = root / "assets/synthetic/sparc_resolution_manifest.json"
    base = json.loads((root / "configs/synthetic_v4.json").read_text(encoding="utf-8"))
    config = dict(base)
    config.update({
        "purpose": "calibration",
        "device": args.device,
        "geometry_path": "assets/synthetic/geometry.json",
        "medium_manifest": str(manifest_path.relative_to(root)).replace("\\", "/"),
    })
    config["source"] = {
        **base["source"],
        "moment_tensor_yx_per_length_n": double_couple_moment(60., 1e12).tolist(),
        "peak_time_s": .75,
    }
    geometry = json.loads((root / "assets/synthetic/geometry.json").read_text(encoding="utf-8"))
    source_names = [source["source_id"] for source in geometry["sources"] if source["source_id"] in SOURCE_IDS]
    if tuple(source_names) != SOURCE_IDS:
        raise ValueError("Declared resolution sources not found in geometry")
    input_hashes = {
        str(manifest_path.relative_to(root)).replace("\\", "/"): sha256_file(manifest_path),
        "assets/synthetic/geometry.json": sha256_file(root / "assets/synthetic/geometry.json"),
        "assets/synthetic/layout_manifest.json": sha256_file(
            root / "assets/synthetic/layout_manifest.json"
        ),
        "configs/synthetic_v4.json": sha256_file(root / "configs/synthetic_v4.json"),
    }
    audit_config = {
        **config,
        "input_hashes": input_hashes,
        "scale_radii_m": list(SCALE_RADII_M),
        "amplitudes": list(AMPLITUDES),
        "sources": list(SOURCE_IDS),
    }
    audit_config["version"] = "v2"
    run_id = f"sparc_resolution_20261109_v2_{code_fingerprint(root)[:10]}"
    store = RunStore(root, run_id, audit_config)
    store.status(execution="running", scope="finite-difference resolution ladder")
    all_ids = ["M0"] + [item["medium_id"] for item in manifest["media"]]
    data = complete_units(root, store, config, list(SOURCE_IDS), all_ids, config["medium_manifest"])
    # M0 is loaded from the base v4 manifest and must not use the scale-only manifest.
    if not data["M0"]["waveforms_enz_m_s"].shape == (4, 12, 3, 3001):
        raise ValueError("Unexpected M0 output shape")
    source_rows, aggregate_rows = sensitivity_rows(data, list(SOURCE_IDS))
    component_radii = current_f_component_radii(root)
    write_csv(
        store.path / "analysis/resolution_by_source.csv",
        source_rows,
        ["radius_m", "source_id", "median_difference_rms", "median_difference_to_noise",
         "fraction_records_ratio_gt2", "fraction_records_ratio_gt3", "finite_difference_sensitivity"],
    )
    write_csv(
        store.path / "analysis/resolution_ladder.csv",
        aggregate_rows,
        ["radius_m", "diameter_m", "shear_half_wavelength_m",
         "radius_over_shear_half_wavelength", "median_difference_to_noise",
         "min_source_median", "max_source_median",
         "median_fraction_records_ratio_gt2", "detectable"],
    )
    atomic_json(store.path / "analysis/current_f_component_radii.json", {
        "component_radii_m": component_radii,
        "n_components": sum(item["count"] for item in component_radii),
        "source": "necessity layout F masks",
    })
    figures = store.path / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig_files = plot_resolution(
        source_rows, aggregate_rows, component_radii, figures / "F05_resolution_ladder"
    )
    atomic_json(store.path / "figures/figure_manifest.json", {
        "F05": [str(path.relative_to(store.path)) for path in fig_files]
    })
    minimum = next((row for row in aggregate_rows if row["detectable"]), None)
    summary = {
        "run_id": run_id,
        "radius_ladder_m": list(SCALE_RADII_M),
        "shear_half_wavelength_m": VS_BACKGROUND / (2. * MAIN_FREQUENCY_HZ),
        "noise_reference": "5% of each M0 P-neighborhood vector RMS",
        "smallest_detectable_radius_m": minimum["radius_m"] if minimum else None,
        "detectable_scales": [row["radius_m"] for row in aggregate_rows if row["detectable"]],
        "aggregate": aggregate_rows,
        "current_f_component_radii_m": component_radii,
        "scope": "finite-difference waveform sensitivity, not an adjoint FWI kernel",
    }
    atomic_json(store.path / "analysis/summary.json", summary)
    with store.lock():
        store.status(execution="completed", acceptance="not_reviewed",
                     simulation_units=len(all_ids))
        store.commit_unit(
            "resolution_analysis",
            [store.path / "analysis/resolution_by_source.csv",
             store.path / "analysis/resolution_ladder.csv",
             store.path / "analysis/current_f_component_radii.json",
             store.path / "analysis/summary.json"],
            {"smallest_detectable_radius_m": summary["smallest_detectable_radius_m"]},
        )
        store.commit_unit(
            "resolution_figures",
            fig_files + [store.path / "figures/figure_manifest.json"],
            {"scope": "finite-difference scale sensitivity"},
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
