"""Pinned SeisBench parents with explicit physical-input and P-loss contracts.

Inputs to prepare_input are ENZ, 100 Hz physical velocity in m/s. Inputs to
p_probability/p_loss are already prepared. Neither function pads or crops.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from obspy import Stream, Trace
from seisbench.models import EQTransformer, PhaseNet


def _sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def model_contract(root: Path, name: str) -> dict:
    """Read registered, local parents. Paths in the returned dict are root-relative."""
    root = Path(root).resolve()
    name = str(name).lower()
    registry = {
        'phasenet': ('PhaseNet', '2', 3001, 'ENZ', 'softmax_NPS_P_marginal', '19_convolution_weights'),
        'eqtransformer': ('EQTransformer', '3', 6000, 'ZNE', 'independent_sigmoid_DPS_P', 'shared_and_P_matrix_weights'),
    }
    if name not in registry:
        raise ValueError(f'Unregistered model: {name}')
    cls, version, samples, order, semantics, policy = registry[name]
    prefix = f'assets/models/seisbench_{name}/original'
    weight, metadata_path = f'{prefix}.pt.v{version}', f'{prefix}.json.v{version}'
    metadata = json.loads((root / metadata_path).read_text(encoding='utf-8'))
    if str(metadata['version']) != version:
        raise ValueError(f'Unexpected metadata version: {metadata_path}')
    args = metadata.get('model_args', {})
    recorded_order = args.get('component_order', metadata.get('component_order'))
    if recorded_order != order:
        raise ValueError('Parent channel order differs from the registered contract')
    # Verify local bytes against the acquisition receipt, never a freshly invented hash.
    receipt_path = root / ('assets/models/seisbench_eqtransformer/download_manifest.json'
                          if name == 'eqtransformer' else 'assets/models/download_manifest.json')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    entries = receipt['artifacts'] if isinstance(receipt, dict) else receipt
    observed = {}
    for relative in (weight, metadata_path):
        entry = next((e for e in entries if e['path'].replace('\\', '/') == relative), None)
        if entry is None:
            raise ValueError(f'Artifact missing from acquisition receipt: {relative}')
        digest = _sha256(root / relative)
        if digest != entry['sha256']:
            raise ValueError(f'Artifact hash mismatch: {relative}')
        observed[relative] = digest
    return dict(name=name, display_name=cls, class_name=cls, local_prefix=prefix,
                version_str=version, weight_path=weight, metadata_path=metadata_path,
                weight_sha256=observed[weight], metadata_sha256=observed[metadata_path],
                component_order=order, sampling_rate_hz=100., in_samples=samples,
                P_index=1, output_semantics=semantics, norm=args.get('norm', 'std'),
                filter_args=args.get('filter_args'), filter_kwargs=args.get('filter_kwargs'),
                parameter_policy=policy, input_unit='m/s', source_component_order='ENZ',
                p_target_sigma_seconds=.1, positive_weight=10.,
                blinding_samples=[250, 250] if name == 'phasenet' else [500, 500])


def trainable_parameters(model) -> list[tuple[str, torch.nn.Parameter]]:
    """Stable architecture-order selection; excludes all biases and norm affine terms.

    EQT detection-only/S-only branches are frozen because this version has P labels.
    This function does not toggle requires_grad; load_model configures it once.
    """
    if isinstance(model, PhaseNet):
        names = {f'{n}.weight' for n, m in model.named_modules()
                 if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))}
        return [(n, p) for n, p in model.named_parameters() if n in names]
    if isinstance(model, EQTransformer):
        excluded = ('decoder_d.', 'conv_d.', 'pick_lstms.1.', 'pick_attentions.1.',
                    'pick_decoders.1.', 'pick_convs.1.')
        return [(n, p) for n, p in model.named_parameters()
                if p.ndim >= 2 and not n.startswith(excluded)
                and n.rsplit('.', 1)[-1] not in {'gamma', 'beta'}
                and 'bias' not in n.rsplit('.', 1)[-1]]
    raise ValueError('Only registered PhaseNet/EQTransformer architectures are supported')


def load_model(root: Path, name: str, device: str = 'cpu'):
    """Strict-load the exact parent, freeze unregistered parameters, and return eval mode."""
    contract = model_contract(root, name)
    metadata = json.loads((Path(root) / contract['metadata_path']).read_text(encoding='utf-8'))
    args = dict(metadata.get('model_args', {}))
    args['component_order'] = contract['component_order']
    if contract['name'] == 'eqtransformer':
        # Legacy top-level phases=NPS is not the tuple output schema. The actual
        # architecture returns Detection, P, S and requires 6000 for compatibility.
        args.update(in_samples=6000, sampling_rate=100, phases='PS')
        if args.get('original_compatible') != 'conservative':
            raise ValueError('Expected the pinned conservative EQTransformer parent')
        cls = EQTransformer
    else:
        cls = PhaseNet
    model = cls(**args)
    model.load_state_dict(torch.load(Path(root) / contract['weight_path'], map_location='cpu',
                                     weights_only=True), strict=True)
    model.default_args.update(metadata.get('default_args', {}))
    selected = {n for n, _ in trainable_parameters(model)}
    for n, p in model.named_parameters():
        p.requires_grad_(n in selected)
    model._seisstruct_contract = contract
    return model.to(device).eval()


def _validate_input(model, x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[0] == 0:
        raise ValueError('Input must be a nonempty torch tensor [batch,3,time]')
    if tuple(x.shape[1:]) != (3, model.in_samples):
        raise ValueError(f'Expected native [batch,3,{model.in_samples}]; no padding/cropping is implicit')
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError('Input must contain finite floating-point samples')


def prepare_input(model, waveforms_enz_tensor: torch.Tensor) -> torch.Tensor:
    """Official bandpass (where present), channel order, then official normalization.

    Filtering is deterministic CPU ObsPy; input gradients are deliberately absent.
    The result has the model's dtype/device. Input samples are never modified.
    For long streams, filter-before-crop can differ at edges: this API explicitly
    filters the supplied native window, which must be recorded in run provenance.
    """
    _validate_input(model, waveforms_enz_tensor)
    raw = waveforms_enz_tensor.detach().cpu().numpy().copy()
    if model.filter_args is not None:
        filtered = []
        for batch in raw:
            stream = Stream([Trace(component.copy(), {'sampling_rate': 100.}) for component in batch])
            stream.filter(*model.filter_args, **(model.filter_kwargs or {}))
            filtered.append(np.stack([trace.data for trace in stream]))
        raw = np.stack(filtered)
    order = ['ENZ'.index(c) for c in model.component_order]
    parameter = next(model.parameters())
    x = torch.as_tensor(np.ascontiguousarray(raw[:, order, :]), dtype=parameter.dtype,
                        device=parameter.device)
    x = model.annotate_batch_pre(x, model.default_args)
    if not torch.isfinite(x).all():
        raise ValueError('Preprocessing produced nonfinite samples')
    return x


def p_probability(model, x: torch.Tensor) -> torch.Tensor:
    """Return P probability [B,T]; x must already follow prepare_input's contract."""
    _validate_input(model, x)
    result = model(x)
    if isinstance(model, PhaseNet):
        p = result[:, 1, :]
    elif isinstance(model, EQTransformer):
        p = result[1]
    else:
        raise ValueError('Unregistered model architecture')
    if tuple(p.shape) != (x.shape[0], x.shape[2]) or not torch.isfinite(p).all():
        raise ValueError('Invalid P probability output')
    return p


def p_loss(model, x: torch.Tensor, p_samples, valid_mask=None) -> torch.Tensor:
    """Gaussian P-only weighted binary loss on selected points, sigma=10 samples.

    PhaseNet uses its softmax P marginal; EQT uses the independent P sigmoid.
    This is an adaptation objective, not either model's original training loss.
    """
    _validate_input(model, x)
    positions = torch.as_tensor(p_samples, dtype=x.dtype, device=x.device)
    if tuple(positions.shape) != (x.shape[0],) or not torch.isfinite(positions).all():
        raise ValueError('p_samples must be finite and have shape [batch]')
    if ((positions < 0) | (positions > x.shape[-1] - 1)).any():
        raise ValueError('P target lies outside the supplied window')
    mask = torch.ones((x.shape[0], x.shape[-1]), device=x.device, dtype=torch.bool)
    if valid_mask is not None:
        candidate = torch.as_tensor(valid_mask, device=x.device)
        if candidate.shape != mask.shape or not torch.isfinite(candidate).all():
            raise ValueError('valid_mask must be finite [batch,time]')
        if not ((candidate == 0) | (candidate == 1)).all():
            raise ValueError('valid_mask must contain only zero or one')
        mask = candidate.bool()
    if not mask.any(dim=1).all():
        raise ValueError('Every record must have at least one valid loss sample')
    target = torch.exp(-.5 * ((torch.arange(x.shape[-1], device=x.device)[None, :]
                              - positions[:, None]) / 10.) ** 2)
    p = p_probability(model, x).clamp(1e-7, 1 - 1e-7)
    loss = -10 * target * torch.log(p) - (1 - target) * torch.log1p(-p)
    return loss.masked_select(mask).mean()
