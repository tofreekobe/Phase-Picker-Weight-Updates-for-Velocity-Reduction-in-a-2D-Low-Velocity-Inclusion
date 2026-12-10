"""Utilities for S-PARC control and activation-patching experiments."""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import torch
import torch.nn.functional as F


def random_pair_labels(pair_ids: Sequence[str], seed: int) -> np.ndarray:
    """Assign one positive and one negative control label to each pair."""
    pairs = np.asarray(pair_ids, dtype=object)
    if pairs.ndim != 1 or len(pairs) % 2 or len(set(pairs)) * 2 != len(pairs):
        raise ValueError("Rows must contain exactly one C/F pair member")
    rng = np.random.default_rng(seed)
    labels = np.zeros(len(pairs), dtype=np.int64)
    for pair in sorted(set(pairs)):
        indices = np.flatnonzero(pairs == pair)
        if len(indices) != 2:
            raise ValueError("Each pair must contain exactly two media")
        labels[int(indices[int(rng.integers(2))])] = 1
    return labels


def capture_activation(model, module, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a model once and return the module output and P probability."""
    captured = {}

    def hook(_module, _inputs, output):
        captured["value"] = output

    handle = module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            output = model(inputs)
    finally:
        handle.remove()
    if "value" not in captured:
        raise RuntimeError("Activation hook did not execute")
    if not isinstance(output, (tuple, list)):
        output = (output,)
    if isinstance(model, torch.nn.Module) and hasattr(model, "classes"):
        if model.classes == 3:
            probability = output[0][:, 1, :]
        else:
            probability = output[1]
    else:
        raise ValueError("Unsupported model output")
    return captured["value"].detach().clone(), probability.detach().clone()


def patched_probability(model, module, inputs: torch.Tensor,
                        replacement: torch.Tensor) -> torch.Tensor:
    """Replace one bottleneck activation and return the resulting P probability."""
    if not isinstance(replacement, torch.Tensor):
        raise ValueError("Replacement activation must be a tensor")

    def hook(_module, _inputs, output):
        if tuple(output.shape) != tuple(replacement.shape):
            raise ValueError(
                f"Patch shape {tuple(replacement.shape)} differs from {tuple(output.shape)}"
            )
        return replacement

    handle = module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            output = model(inputs)
    finally:
        handle.remove()
    if not isinstance(output, (tuple, list)):
        output = (output,)
    if hasattr(model, "classes") and model.classes == 3:
        return output[0][:, 1, :]
    return output[1]


def mean_absolute_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Finite, equal-shape probability tensors required")
    return float((a - b).abs().mean().cpu())


def relative_restoration(target: torch.Tensor, baseline: torch.Tensor,
                         patched: torch.Tensor, floor: float = 1e-12) -> float:
    """Fraction by which patching closes baseline-to-target probability distance."""
    base = mean_absolute_distance(baseline, target)
    if base <= floor:
        return 0.
    return 1. - mean_absolute_distance(patched, target) / base


def shifted_activations(activation: torch.Tensor, shifts: Sequence[int]) -> list[torch.Tensor]:
    if activation.ndim != 3:
        raise ValueError("Expected activation [batch,channel,time]")
    if not shifts:
        raise ValueError("At least one time shift required")
    return [torch.roll(activation, int(shift), dims=-1) for shift in shifts]


PHASE_PATCH_SITES = (
    "encoder.1",
    "encoder.3",
    "encoder.4",
    "skip.1",
    "decoder.1",
    "decoder.3",
)


def phase_probability_with_sites(
    model,
    inputs: torch.Tensor,
    replacements: dict[str, torch.Tensor] | None = None,
    *,
    capture: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the registered PhaseNet forward pass with exact activation-site patches.

    Site names follow the architecture:
    - encoder.i: post-BatchNorm input to the ReLU at depth i;
    - skip.i: the skip tensor immediately before decoder merging;
    - decoder.i: the completed decoder block after its second activation.

    Patching a skip site deliberately leaves the encoder-to-bottleneck path
    unchanged, isolating the skip contribution.
    """
    if not all(hasattr(model, name) for name in ("inc", "in_bn", "down_branch", "up_branch", "out")):
        raise ValueError("A registered PhaseNet-like model is required")
    if inputs.ndim != 3 or inputs.shape[1] != 3 or inputs.shape[0] < 1:
        raise ValueError("Expected PhaseNet inputs [batch, 3, time]")
    replacements = {} if replacements is None else dict(replacements)
    valid_sites = {
        *(f"encoder.{index}" for index in range(len(model.down_branch))),
        *(f"skip.{index}" for index in range(len(model.down_branch) - 1)),
        *(f"decoder.{index}" for index in range(len(model.up_branch))),
    }
    invalid = sorted(set(replacements) - valid_sites)
    if invalid:
        raise ValueError(f"Unsupported patch sites: {invalid}")

    captured: dict[str, torch.Tensor] = {}

    def apply_site(name: str, value: torch.Tensor) -> torch.Tensor:
        if capture:
            captured[name] = value.detach().clone()
        if name not in replacements:
            return value
        replacement = replacements[name]
        if not isinstance(replacement, torch.Tensor):
            raise ValueError(f"Replacement for {name} must be a tensor")
        if tuple(replacement.shape) != tuple(value.shape):
            raise ValueError(
                f"Patch shape {tuple(replacement.shape)} differs from "
                f"{name} shape {tuple(value.shape)}"
            )
        if replacement.device != value.device or replacement.dtype != value.dtype:
            replacement = replacement.to(device=value.device, dtype=value.dtype)
        return replacement

    with torch.no_grad():
        x = model.activation(model.in_bn(model.inc(inputs)))
        skips = []
        for index, (conv_same, bn1, conv_down, bn2) in enumerate(model.down_branch):
            x = model.activation(bn1(conv_same(x)))
            x = apply_site(f"encoder.{index}", x)
            if conv_down is not None:
                skip = apply_site(f"skip.{index}", x)
                skips.append(skip)
                if index == 1:
                    x = F.pad(x, (2, 3), "constant", 0)
                elif index == 2:
                    x = F.pad(x, (1, 3), "constant", 0)
                elif index == 3:
                    x = F.pad(x, (2, 3), "constant", 0)
                x = model.activation(bn2(conv_down(x)))

        for index, ((conv_up, bn1, conv_same, bn2), skip) in enumerate(
            zip(model.up_branch, skips[::-1])
        ):
            x = model.activation(bn1(conv_up(x)))
            x = x[:, :, 1:-2]
            offset = (x.shape[-1] - skip.shape[-1]) // 2
            x_resize = x[:, :, offset:offset + skip.shape[-1]]
            x = torch.cat([skip, x_resize], dim=1)
            x = model.activation(bn2(conv_same(x)))
            x = apply_site(f"decoder.{index}", x)

        probability = model.softmax(model.out(x))[:, 1, :]
    if tuple(probability.shape) != (inputs.shape[0], inputs.shape[2]):
        raise ValueError("Patched PhaseNet probability has an unexpected shape")
    return probability, captured
