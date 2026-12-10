"""Necessity-pilot features and fixed-capacity route readers.

This module compares direct waveform summaries with actual shared-weight
adaptation deltas. It deliberately keeps the reader simple and pre-registered;
the functions here do not establish geological validity by themselves.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math

import numpy as np
from scipy.signal import welch


WEIGHT_BLOCKS = {
    "input": ("inc.weight",),
    "encoder_early": (
        "down_branch.0.0.weight",
        "down_branch.0.2.weight",
        "down_branch.1.0.weight",
        "down_branch.1.2.weight",
    ),
    "encoder_middle": (
        "down_branch.2.0.weight",
        "down_branch.2.2.weight",
        "down_branch.3.0.weight",
        "down_branch.3.2.weight",
    ),
    "encoder_bottleneck": ("down_branch.4.0.weight",),
    "decoder_early": (
        "up_branch.0.0.weight",
        "up_branch.0.2.weight",
        "up_branch.1.0.weight",
        "up_branch.1.2.weight",
    ),
    "decoder_late": (
        "up_branch.2.0.weight",
        "up_branch.2.2.weight",
        "up_branch.3.0.weight",
        "up_branch.3.2.weight",
        "out.weight",
    ),
}


def transparent_waveform_features(waveforms: np.ndarray, p_samples: np.ndarray,
                                  sampling_rate_hz: float = 100.) -> np.ndarray:
    """Return interpretable per-record waveform features.

    Each row contains 14 windowed physical measurements. P is a calibration
    label from the synthetic travel-time workflow, not a validated first-break
    estimate. All power ratios use positive floors only to keep logarithms
    finite; raw powers remain recoverable from the saved waveforms.
    """
    waves = np.asarray(waveforms, dtype=np.float64)
    picks = np.asarray(p_samples, dtype=np.int64)
    if waves.ndim != 4 or waves.shape[2] != 3 or picks.shape != waves.shape[:2]:
        raise ValueError("Expected waveforms [source,receiver,3,time] and matching P samples")
    if not np.isfinite(waves).all() or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("Finite waveforms and positive sampling rate required")
    if np.any(picks < 200) or np.any(picks + 400 >= waves.shape[-1]):
        raise ValueError("P calibration label must have the declared noise/post windows")

    bands = ((1., 3.), (3., 8.), (8., 15.))
    rows = []
    for source_index in range(waves.shape[0]):
        for receiver_index in range(waves.shape[1]):
            trace = waves[source_index, receiver_index]
            p = int(picks[source_index, receiver_index])
            noise = trace[:, p - 200:p - 50]
            p_window = trace[:, p - 20:p + 50]
            post = trace[:, p + 50:p + 400]
            noise = noise - noise.mean(axis=1, keepdims=True)
            p_window = p_window - p_window.mean(axis=1, keepdims=True)
            post = post - post.mean(axis=1, keepdims=True)

            noise_power = float(np.mean(noise ** 2))
            p_power = float(np.mean(p_window ** 2))
            post_power = float(np.mean(post ** 2))

            frequencies, p_psd = welch(
                p_window, fs=sampling_rate_hz, nperseg=min(256, p_window.shape[-1]),
                noverlap=min(128, p_window.shape[-1] // 2), detrend="constant",
                scaling="density", axis=-1,
            )
            post_frequencies, post_psd = welch(
                post, fs=sampling_rate_hz, nperseg=min(256, post.shape[-1]),
                noverlap=min(128, post.shape[-1] // 2), detrend="constant",
                scaling="density", axis=-1,
            )
            p_total = p_psd.sum(axis=0)
            post_total = post_psd.sum(axis=0)
            p_bands = [_band_integral(frequencies, p_total, low, high) for low, high in bands]
            post_bands = [_band_integral(post_frequencies, post_total, low, high) for low, high in bands]
            p_centroid = _spectral_centroid(frequencies, p_total, 1., 15.)
            post_centroid = _spectral_centroid(post_frequencies, post_total, 1., 15.)

            covariance = p_window @ p_window.T / p_window.shape[-1]
            eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
            rectilinearity = (
                float(1. - (eigenvalues[1] + eigenvalues[2]) / (2. * eigenvalues[0]))
                if eigenvalues[0] > 1e-30 else np.nan
            )
            envelope = np.sqrt(np.sum(p_window ** 2, axis=0))
            relative_peak = float(np.argmax(envelope) - 20) / sampling_rate_hz

            rows.append([
                _log10_floor(noise_power),
                _ratio_db(p_power, noise_power),
                _log10_floor(p_power),
                _ratio_db(post_power, p_power),
                *[_log10_floor(value) for value in p_bands],
                *[_log10_floor(value) for value in post_bands],
                p_centroid,
                post_centroid,
                rectilinearity,
                relative_peak,
            ])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 14)


def aggregate_physical_features(features: np.ndarray) -> np.ndarray:
    """Aggregate records by median and fill no missing value with a fake finite signal."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Expected one feature matrix")
    result = np.nanmedian(values, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Selected records contain an all-missing transparent feature")
    return result


def aligned_wave_shape(waveforms: np.ndarray, p_samples: np.ndarray,
                       pre_samples: int = 200, post_samples: int = 600) -> np.ndarray:
    """Average P-aligned, per-record RMS-normalized three-component shapes."""
    waves = np.asarray(waveforms, dtype=np.float64)
    picks = np.asarray(p_samples, dtype=np.int64)
    if waves.ndim != 4 or waves.shape[2] != 3 or picks.shape != waves.shape[:2]:
        raise ValueError("Expected [source,receiver,3,time] waveforms and P samples")
    if pre_samples < 1 or post_samples < 1:
        raise ValueError("Positive alignment windows required")
    aligned = []
    for source_index in range(waves.shape[0]):
        for receiver_index in range(waves.shape[1]):
            p = int(picks[source_index, receiver_index])
            window = waves[source_index, receiver_index, :, p - pre_samples:p + post_samples + 1]
            window = window - window.mean(axis=1, keepdims=True)
            scale = float(np.sqrt(np.mean(window ** 2)))
            if not np.isfinite(scale) or scale <= 1e-30:
                raise ValueError("Zero-energy aligned waveform")
            aligned.append(window / scale)
    return np.mean(aligned, axis=0).reshape(-1)


def weight_block_features(parent: Mapping[str, object],
                          adapted: Mapping[str, object]) -> np.ndarray:
    """Describe actual selected-weight change by block relative norm and cosine."""
    values = []
    for block, names in WEIGHT_BLOCKS.items():
        parent_parts = []
        delta_parts = []
        for name in names:
            if name not in parent or name not in adapted:
                raise ValueError(f"Missing selected weight tensor: {name}")
            before = _tensor_vector(parent[name])
            after = _tensor_vector(adapted[name])
            if before.shape != after.shape:
                raise ValueError("Parent and adapted parameter coordinates differ")
            parent_parts.append(before)
            delta_parts.append(after - before)
        base = np.concatenate(parent_parts)
        delta = np.concatenate(delta_parts)
        base_norm = float(np.linalg.norm(base))
        delta_norm = float(np.linalg.norm(delta))
        if base_norm == 0:
            raise ValueError(f"Zero parent norm in block {block}")
        values.extend([
            delta_norm / base_norm,
            float(np.clip(base @ delta / (base_norm * delta_norm), -1., 1.))
            if delta_norm > 0 else 0.,
        ])
    return np.asarray(values, dtype=np.float64)


def route_readout(features: np.ndarray, labels: np.ndarray, pair_ids: Sequence[str],
                  split: Sequence[str], n_components: int = 8,
                  ridge_alpha: float = 1.) -> dict:
    """Fit an equal-capacity ridge reader without touching confirmation labels.

    Discovery PCA, scaling, and classifier coefficients are fitted inside each
    leave-one-pair-out fold. The final confirmation model is fitted once on all
    discovery pairs. Pair IDs are never model inputs or outputs.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    pairs = np.asarray(pair_ids, dtype=object)
    roles = np.asarray(split, dtype=object)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(pairs) != len(y) or len(roles) != len(y):
        raise ValueError("Expected one feature vector, label and group per medium")
    if not np.isfinite(x).all() or not np.isin(y, (0., 1.)).all():
        raise ValueError("Finite features and binary labels required")
    if set(roles) != {"discovery", "confirmation"}:
        raise ValueError("Both discovery and confirmation roles required")
    if n_components < 1 or not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("Positive components and ridge alpha required")

    discovery_pairs = sorted(set(pairs[roles == "discovery"]))
    if len(discovery_pairs) < 4:
        raise ValueError("At least four discovery pairs required")
    cv_predictions = np.full(len(y), np.nan)
    cv_coefficients = {}
    for held_out in discovery_pairs:
        train = (roles == "discovery") & (pairs != held_out)
        test = (roles == "discovery") & (pairs == held_out)
        cv_predictions[test], coefficient = _fit_predict(
            x[train], y[train], x[test], n_components, ridge_alpha,
        )
        cv_coefficients[held_out] = coefficient.tolist()

    train = roles == "discovery"
    test = roles == "confirmation"
    confirmation_scores, coefficient = _fit_predict(
        x[train], y[train], x[test], n_components, ridge_alpha,
    )
    discovery_scores = _sigmoid(cv_predictions)[roles == "discovery"]
    confirmation_probability = _sigmoid(confirmation_scores)
    return {
        "discovery_pairs": discovery_pairs,
        "discovery_probability": discovery_scores,
        "discovery_targets": y[roles == "discovery"],
        "confirmation_probability": confirmation_probability,
        "confirmation_targets": y[test],
        "confirmation_pairs": pairs[test].tolist(),
        "confirmation_split": roles[test].tolist(),
        "discovery_metrics": binary_metrics(y[roles == "discovery"], discovery_scores),
        "confirmation_metrics": binary_metrics(y[test], confirmation_probability),
        "n_components": int(n_components),
        "ridge_alpha": float(ridge_alpha),
        "confirmation_coefficient": coefficient.tolist(),
        "cv_coefficients": cv_coefficients,
    }


def paired_bootstrap(pair_ids: Sequence[str], targets: np.ndarray,
                     route_probabilities: Mapping[str, np.ndarray],
                     route_a: str, route_b: str, *, iterations: int = 2000,
                     seed: int = 20261108) -> dict:
    """Bootstrap whole confirmation pairs, preserving the C/F mate coupling."""
    pairs = np.asarray(pair_ids, dtype=object)
    y = np.asarray(targets, dtype=float)
    if len(y) != len(pairs) or len(set(pairs)) < 2:
        raise ValueError("At least two confirmation pairs with matching targets required")
    if route_a not in route_probabilities or route_b not in route_probabilities:
        raise ValueError("Unknown route")
    pa = np.asarray(route_probabilities[route_a], dtype=float)
    pb = np.asarray(route_probabilities[route_b], dtype=float)
    if pa.shape != y.shape or pb.shape != y.shape or not np.isfinite(pa).all() or not np.isfinite(pb).all():
        raise ValueError("Finite route probabilities with matching shape required")
    if not isinstance(iterations, int) or iterations < 100:
        raise ValueError("Use at least 100 bootstrap iterations")
    unique = np.asarray(sorted(set(pairs)), dtype=object)
    rng = np.random.default_rng(seed)
    deltas = {"balanced_accuracy": [], "auc": [], "brier": []}
    for _ in range(iterations):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(pairs == pair) for pair in sampled])
        ma = binary_metrics(y[indices], pa[indices])
        mb = binary_metrics(y[indices], pb[indices])
        deltas["balanced_accuracy"].append(ma["balanced_accuracy"] - mb["balanced_accuracy"])
        deltas["auc"].append(ma["auc"] - mb["auc"])
        deltas["brier"].append(ma["brier"] - mb["brier"])
    summary = {}
    for name, values in deltas.items():
        array = np.asarray(values, dtype=float)
        summary[name] = {
            "difference": float(
                binary_metrics(y, pa)[name] - binary_metrics(y, pb)[name]
            ),
            "median": float(np.median(array)),
            "interval_90": [float(np.quantile(array, .05)), float(np.quantile(array, .95))],
            "iterations": int(iterations),
        }
    return {
        "route_a": route_a,
        "route_b": route_b,
        "comparison": "route_a - route_b",
        "resampling_unit": "whole confirmation pair",
        "summary": summary,
    }


def binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    y = np.asarray(targets, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("Binary targets and matching probabilities required")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Probabilities must be finite in [0,1]")
    predicted = p >= .5
    positive = y == 1
    negative = ~positive
    if not positive.any() or not negative.any():
        raise ValueError("Both classes required")
    balanced_accuracy = .5 * (predicted[positive].mean() + (~predicted[negative]).mean())
    brier = float(np.mean((p - y) ** 2))
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    log_loss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
    return {
        "balanced_accuracy": float(balanced_accuracy),
        "auc": _rank_auc(y, p),
        "brier": brier,
        "log_loss": log_loss,
        "n_media": int(len(y)),
        "n_each_class": int(positive.sum()),
    }


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                 n_components: int, ridge_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    a, b = _pca_transform(x_train, x_test, n_components)
    mean = a.mean(axis=0)
    scale = a.std(axis=0)
    scale[scale == 0] = 1.
    a = (a - mean) / scale
    b = (b - mean) / scale
    target = 2. * y_train - 1.
    coefficient = np.linalg.solve(
        a.T @ a + ridge_alpha * np.eye(a.shape[1]),
        a.T @ target,
    )
    return b @ coefficient, coefficient


def _pca_transform(x_train: np.ndarray, x_test: np.ndarray,
                   n_components: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x_train, dtype=float)
    b = np.asarray(x_test, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("PCA train/test feature dimensions differ")
    mean = a.mean(axis=0)
    scale = a.std(axis=0)
    scale[scale == 0] = 1.
    za = (a - mean) / scale
    zb = (b - mean) / scale
    _, _, vt = np.linalg.svd(za, full_matrices=False)
    k = min(int(n_components), vt.shape[0], vt.shape[1])
    if k < 1:
        raise ValueError("No principal component available")
    return za @ vt[:k].T, zb @ vt[:k].T


def _rank_auc(y: np.ndarray, probability: np.ndarray) -> float:
    positive = probability[y == 1]
    negative = probability[y == 0]
    comparisons = (positive[:, None] > negative[None, :]).astype(float)
    comparisons += .5 * (positive[:, None] == negative[None, :])
    return float(comparisons.mean())


def _band_integral(frequencies: np.ndarray, power: np.ndarray,
                   low: float, high: float) -> float:
    mask = (frequencies >= low) & (frequencies <= high)
    if mask.sum() < 2:
        raise ValueError("Band contains fewer than two frequency samples")
    return float(np.trapezoid(power[mask], frequencies[mask]))


def _spectral_centroid(frequencies: np.ndarray, power: np.ndarray,
                       low: float, high: float) -> float:
    mask = (frequencies >= low) & (frequencies <= high)
    total = float(power[mask].sum())
    if total <= 1e-30:
        return np.nan
    return float(frequencies[mask] @ power[mask] / total)


def _log10_floor(value: float) -> float:
    return float(math.log10(max(float(value), 1e-30)))


def _ratio_db(numerator: float, denominator: float) -> float:
    return float(10. * math.log10(max(float(numerator), 1e-30) / max(float(denominator), 1e-30)))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1. / (1. + np.exp(-np.clip(values, -40., 40.)))


def _tensor_vector(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite model parameter")
    return array.reshape(-1)
