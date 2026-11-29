"""Load a trusted enriched checkpoint and rebuild its frozen inference model.

The pickle files are trusted local research artifacts, not untrusted input.
No dataset counts are read to determine model constants. Manifest/source hashes
identify metadata and archived code; they do not authenticate processed arrays.
"""
import hashlib
import json
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def capture_data_identity(project_root, dataset, archives):
    """Capture manifest/array headers and caller-supplied documented archive IDs.

    This intentionally does not hash large arrays or assert that archive IDs
    establish their bytes. The caller must supply the source and verification
    status of each archive identifier.
    """
    root = Path(project_root)
    if dataset not in ('nmnist', 'gesture'): raise ValueError('Unknown dataset')
    directory = Path('data/processed' if dataset == 'nmnist' else 'data/dvsgesture/processed')
    manifest = directory / 'split_manifest.json'
    specs = {}
    for split in ('train', 'val', 'test'):
        for kind in ('counts', 'labels'):
            name = (directory / (split + '_' + kind + '.npy')).as_posix()
            arr = np.load(root / name, mmap_mode='r', allow_pickle=False)
            specs[name] = {'shape': list(arr.shape), 'dtype': str(arr.dtype)}
            del arr
    return {'manifest_sha256': sha256(root / manifest), 'manifest_relative_path': manifest.as_posix(),
            'array_specs': specs, 'archives': copy.deepcopy(archives),
            'identity_scope': 'manifest and supplied archive identifiers; does not hash processed array contents'}


def capture_training_metadata(args, model, dataset, constants, data_identity, project_root,
                              *, runtime_engine_sha256, runtime_wrapper_sha256=None,
                              runtime_cnn_sha256=None, archive_source_sha256=None):
    """Freeze explicit training constants at run start for future checkpoints.

    The caller supplies already-known runtime source hashes; unknown values are
    None and must not be filled with later file hashes. ``model`` is the actual
    initialized module, and ``args`` is its training argument dictionary.
    Call before training and store the returned object in each checkpoint.
    """
    args = dict(args)
    kind = 'cnn' if args.get('variant') == 'count_cnn' else args['model']
    if not runtime_engine_sha256: raise ValueError('Training engine hash is required')
    m = {'schema_version': 1, 'dataset': dataset, 'model': kind, 'seed': int(args['seed']),
         'constants': copy.deepcopy(constants), 'data': copy.deepcopy(data_identity),
         'provenance': {'runtime_engine_sha256': runtime_engine_sha256,
                        'runtime_wrapper_sha256': runtime_wrapper_sha256,
                        'runtime_cnn_sha256': runtime_cnn_sha256,
                        'archive_source_sha256': copy.deepcopy(archive_source_sha256 or {}),
                        'archive_source_note': 'source snapshots supplied at capture, separate from runtime hashes'},
         'constants_evidence': 'explicit model constants supplied at training start',
         'run_name': args['run']}
    cp = {'args': args, 'model': model.state_dict(), 'replay_metadata': m}
    validate_metadata(cp, project_root, expected_dataset=dataset, expected_model=kind, expected_seed=int(args['seed']))
    for attr in ('source_bins', 'input_scale') + (('beta',) if kind == 'snn' else ()):
        if getattr(model, attr, None) != constants[attr]: raise ValueError('Actual model attribute mismatch: ' + attr)
    if kind == 'cnn' and getattr(model, 'side', None) != constants['spatial_side']:
        raise ValueError('Actual CNN spatial side mismatch')
    return m


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad / (1 + 10 * x.abs()).square()


class ReplaySNN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c['input_features'], c['hidden'], bias=False)
        self.readout = nn.Linear(c['hidden'], c['classes'])
        self.hidden, self.beta = c['hidden'], c['beta']
        self.source_bins, self.input_scale = c['source_bins'], c['input_scale']

    def forward(self, x, mode='fixed', stats=False):
        target_bins = x.shape[1]
        rho = self.source_bins / target_bins
        b = self.beta; reset = self.beta; gain = 1.
        if mode == 'resample':
            if target_bins < self.source_bins:
                k = self.source_bins // target_bins; x = x.repeat_interleave(k, dim=1) / k
            elif target_bins > self.source_bins:
                k = target_bins // self.source_bins; x = x.reshape(x.shape[0], self.source_bins, k, x.shape[2]).sum(2)
        elif mode in ('leak_only', 'physical', 'integral_rate', 'integral_literal'):
            b = self.beta ** rho
            if mode == 'physical': reset = b
            if mode.startswith('integral'):
                g = (1 - b) / (1 - self.beta); reset = self.beta * g
                gain = g / rho if mode == 'integral_rate' else g
        elif mode != 'fixed': raise ValueError(mode)
        currents = self.fc(x * self.input_scale) * gain
        u = torch.zeros((x.shape[0], self.hidden), device=x.device); z = torch.zeros_like(u); total = torch.zeros_like(u)
        overflow = torch.zeros(x.shape[0], device=x.device); overshoot = torch.zeros_like(overflow)
        for t in range(currents.shape[1]):
            u = b * u + currents[:, t] - reset * z
            z = _Spike.apply(u - 1.)
            total = total + z
            if stats:
                overflow = overflow + (u >= 2.).float().mean(1)
                overshoot = overshoot + (u - 1.).clamp_min(0).mean(1)
        logits = self.readout(total / self.source_bins)
        if stats:
            return logits, {'spikes': total.sum(1), 'overflow': overflow / currents.shape[1],
                            'overshoot': overshoot / currents.shape[1], 'features': total / self.source_bins,
                            'updates': currents.shape[1]}
        return logits


class ReplayANN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c['input_features'], c['hidden'], bias=False)
        self.readout = nn.Linear(c['hidden'], c['classes'])
        self.source_bins, self.input_scale = c['source_bins'], c['input_scale']

    def forward(self, x, mode='fixed', stats=False):
        h = F.relu(self.fc(x.sum(1) * self.input_scale / self.source_bins)); logits = self.readout(h)
        if stats:
            return logits, {'spikes': torch.zeros(len(x), device=x.device), 'overflow': torch.zeros(len(x), device=x.device),
                            'overshoot': torch.zeros(len(x), device=x.device), 'features': h, 'updates': 1}
        return logits


class ReplayCNN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.side, self.input_scale, self.source_bins = c['spatial_side'], c['input_scale'], c['source_bins']
        self.conv1 = nn.Conv2d(2, 16, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.fc = nn.Linear(32 * (self.side // 4) ** 2, c['hidden'], bias=False)
        self.readout = nn.Linear(c['hidden'], c['classes'])

    def forward(self, x, mode='fixed', stats=False):
        y = x.sum(1).reshape(len(x), 2, self.side, self.side) * self.input_scale / self.source_bins
        y = F.max_pool2d(F.relu(self.conv1(y)), 2); y = F.max_pool2d(F.relu(self.conv2(y)), 2)
        h = F.relu(self.fc(y.flatten(1))); out = self.readout(h)
        if stats:
            z = torch.zeros(len(x), device=x.device)
            return out, {'spikes': z, 'overflow': z, 'overshoot': z, 'features': h, 'updates': 1}
        return out


def _validate_state_shapes(cp):
    c = cp['replay_metadata']['constants']; model = cp['replay_metadata']['model']; state = cp['model']
    h, f, classes, side = (c[k] for k in ('hidden', 'input_features', 'classes', 'spatial_side'))
    expected = {'fc.weight': (h, f), 'readout.weight': (classes, h), 'readout.bias': (classes,)}
    if model == 'cnn':
        expected.update({'conv1.weight': (16, 2, 3, 3), 'conv2.weight': (32, 16, 3, 3),
                         'fc.weight': (h, 32 * (side // 4) ** 2)})
    if set(state) != set(expected) or any(tuple(state[k].shape) != v for k, v in expected.items()):
        raise ValueError('Checkpoint state shapes do not match frozen model')
    if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 for v in state.values()):
        raise ValueError('Unexpected checkpoint model tensor type or dtype')


def validate_metadata(cp, project_root, expected_dataset=None, expected_model=None,
                      expected_seed=None, expected_constants=None, check_sources=False):
    """Reject mismatched configuration or manifest; never infer scale from arrays."""
    m = cp['replay_metadata']; c = m['constants']; root = Path(project_root)
    if m.get('schema_version') != 1: raise ValueError('Unsupported replay schema')
    dataset, model, seed = m['dataset'], m['model'], m['seed']
    if dataset not in ('nmnist', 'gesture') or model not in ('snn', 'ann', 'cnn'):
        raise ValueError('Unknown dataset/model')
    for name, actual, expected in (('dataset', dataset, expected_dataset), ('model', model, expected_model), ('seed', seed, expected_seed)):
        if expected is not None and actual != expected: raise ValueError(name + ' mismatch')
    dimensions = {'nmnist': (578, 10, 17), 'gesture': (2048, 11, 32)}
    if (c['input_features'], c['classes'], c['spatial_side']) != dimensions[dataset]: raise ValueError('Dataset dimensions mismatch')
    if c['hidden'] != cp['args']['hidden'] or c['source_bins'] != 20 or c['input_scale'] <= 0:
        raise ValueError('Invalid hidden size, source bins or scale')
    if model == 'snn' and (c['beta'] != .8 or c['threshold'] != 1.):
        raise ValueError('Unsupported SNN dynamics')
    if int(cp['args']['seed']) != seed: raise ValueError('Seed differs from checkpoint args')
    cp_model = 'cnn' if cp['args'].get('variant') == 'count_cnn' else cp['args']['model']
    if cp_model != model: raise ValueError('Model differs from checkpoint args')
    _validate_state_shapes(cp)
    for k, v in (expected_constants or {}).items():
        if k not in c or c[k] != v: raise ValueError('Replay constant differs: ' + k)
    data = m['data']; manifest = root / data['manifest_relative_path']
    expected_dir = 'data/processed' if dataset == 'nmnist' else 'data/dvsgesture/processed'
    if data['manifest_relative_path'] != expected_dir + '/split_manifest.json':
        raise ValueError('Manifest path does not match dataset')
    if sha256(manifest) != data['manifest_sha256']: raise ValueError('Split manifest hash mismatch')
    sizes = (54001, 5999, 10000) if dataset == 'nmnist' else (1020, 156, 288)
    count_dtype = 'uint16' if dataset == 'nmnist' else 'uint32'
    required = {}
    for split, size in zip(('train', 'val', 'test'), sizes):
        required[expected_dir + '/' + split + '_counts.npy'] = {'shape': [size, 20 if split == 'train' else 80, c['input_features']], 'dtype': count_dtype}
        required[expected_dir + '/' + split + '_labels.npy'] = {'shape': [size], 'dtype': 'int64'}
    if data['array_specs'] != required: raise ValueError('Array layout differs from dataset specification')
    for name, spec in data['array_specs'].items():
        array = np.load(root / name, mmap_mode='r', allow_pickle=False)
        if list(array.shape) != spec['shape'] or str(array.dtype) != spec['dtype']:
            raise ValueError('Dataset array shape or dtype mismatch: ' + name)
        del array
    if dataset == 'gesture':
        live = json.loads((root / 'gesture' / 'config.json').read_text(encoding='utf-8'))
        # config.json's hidden value is a wrapper default, not a per-run
        # setting; actual hidden is checked against args and weight shapes.
        for key in ('input_features', 'classes', 'source_bins', 'input_scale'):
            if live[key] != c[key]: raise ValueError('Gesture configuration mismatch: ' + key)
        if model == 'snn':
            for key in ('beta', 'threshold'):
                if live[key] != c[key]: raise ValueError('Gesture configuration mismatch: ' + key)
    if check_sources:
        for name, digest in m['provenance']['archive_source_sha256'].items():
            if sha256(root / name) != digest: raise ValueError('Archived source hash mismatch: ' + name)
    return m


def load_replay_checkpoint(path, project_root, require_sidecar=False, require_originals=False, **validation):
    """Load trusted pickle; validate sidecars when present and frozen identity."""
    path = Path(path)
    log = path.parent / 'run_replay.json'
    record = json.loads(log.read_text(encoding='utf-8')) if log.exists() else None
    if require_sidecar and record is None: raise ValueError('Missing replay sidecar')
    if record is not None and sha256(path) != record['replay_best_sha256']:
        raise ValueError('Replay checkpoint checksum mismatch')
    cp = torch.load(str(path), map_location='cpu')
    validate_metadata(cp, project_root, **validation)
    metadata = cp['replay_metadata']
    if record is not None and any(record.get(k) != value for k, value in metadata.items()):
        raise ValueError('Replay sidecar metadata mismatch')
    for filename, key in (('best.pt', 'original_best_sha256'), ('run.json', 'run_json_sha256')):
        original = path.parent / filename
        if require_originals and (not original.exists() or key not in metadata['provenance']):
            raise ValueError('Missing original provenance file or digest: ' + filename)
        if original.exists() and key in metadata['provenance'] and sha256(original) != metadata['provenance'][key]:
            raise ValueError('Original file checksum mismatch: ' + filename)
    return cp


def load_for_evaluation(run_dir, project_root, expected_dataset, expected_model, expected_seed):
    """Prefer annotated legacy copy; accept fresh metadata-bearing checkpoints.

    Legacy ``best.pt`` without frozen metadata must be annotated first. For
    freshly trained checkpoints, the completed run record binds the checkpoint
    digest, original arguments and the training-start replay metadata.
    """
    run = Path(run_dir)
    replay_path = run / 'best_replay.pt'
    validation = dict(expected_dataset=expected_dataset, expected_model=expected_model,
                      expected_seed=expected_seed)
    if replay_path.exists():
        return load_replay_checkpoint(replay_path, project_root, require_sidecar=True,
                                      require_originals=True, **validation)
    if (run / 'run_replay.json').exists():
        raise ValueError('Replay sidecar exists without its checkpoint')
    info = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    if info.get('status') != 'completed': raise ValueError('Training run is not complete')
    best = run / 'best.pt'
    if not info.get('best_checkpoint_sha256') or sha256(best) != info['best_checkpoint_sha256']:
        raise ValueError('Missing or mismatched fresh checkpoint checksum; annotate legacy checkpoint first')
    cp = load_replay_checkpoint(best, project_root, **validation)
    if cp.get('args') != info.get('args') or cp['replay_metadata'] != info.get('replay_metadata'):
        raise ValueError('Fresh checkpoint differs from its recorded training arguments or replay metadata')
    return cp


def rebuild_model(cp, device='cpu'):
    """Rebuild explicitly from saved constants; then strictly restore weights."""
    m = cp['replay_metadata']; c = m['constants']
    if m['model'] == 'snn' and c['threshold'] != 1.: raise ValueError('Unsupported SNN threshold')
    cls = {'snn': ReplaySNN, 'ann': ReplayANN, 'cnn': ReplayCNN}[m['model']]
    model = cls(c)
    model.load_state_dict(cp['model'], strict=True)
    return model.to(device)
