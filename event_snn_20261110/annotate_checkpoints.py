"""Create validated, self-describing copies of completed production checkpoints.

Original best.pt and run.json are never modified. Only trusted local checkpoints
may be loaded: torch 1.12 pickle deserialization can execute arbitrary code.
Use --run with --dataset for an individual test/copy, or --all after all 18
production runs have completed. No evaluation or training is performed.
"""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODELS = ('snn', 'ann', 'cnn')
SEEDS = (11, 22, 33)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def identical(a, b):
    """Recursive bitwise tensor/array comparison including RNG and optimizer."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return (a.dtype == b.dtype and a.shape == b.shape and
                a.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() ==
                b.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes(order='C') == b.tobytes(order='C')
    if isinstance(a, np.generic):
        return a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if isinstance(a, float):
        return struct.pack('!d', a) == struct.pack('!d', b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def shape_check(model, state, c, nparams):
    h, features, classes, side = (c[k] for k in ('hidden', 'input_features', 'classes', 'spatial_side'))
    if model == 'cnn':
        expected = {'conv1.weight': (16, 2, 3, 3), 'conv2.weight': (32, 16, 3, 3),
                    'fc.weight': (h, 32 * (side // 4) ** 2),
                    'readout.weight': (classes, h), 'readout.bias': (classes,)}
    else:
        expected = {'fc.weight': (h, features), 'readout.weight': (classes, h), 'readout.bias': (classes,)}
    if set(state) != set(expected) or any(tuple(state[k].shape) != v for k, v in expected.items()):
        raise ValueError('Checkpoint architecture does not match the declared model/constants')
    if any(not isinstance(v, torch.Tensor) or v.dtype != torch.float32 for v in state.values()):
        raise ValueError('Unexpected model tensor type or dtype')
    if sum(v.numel() for v in state.values()) != nparams:
        raise ValueError('Model parameter count differs from run.json')


def array_specs(project, dataset):
    rel = Path('data/processed' if dataset == 'nmnist' else 'data/dvsgesture/processed')
    sizes = (54001, 5999, 10000) if dataset == 'nmnist' else (1020, 156, 288)
    features = 578 if dataset == 'nmnist' else 2048
    dtype = 'uint16' if dataset == 'nmnist' else 'uint32'
    specs = {}
    for split, size in zip(('train', 'val', 'test'), sizes):
        for kind in ('counts', 'labels'):
            path = rel / (split + '_' + kind + '.npy')
            arr = np.load(project / path, mmap_mode='r', allow_pickle=False)
            shape = (size, 20 if split == 'train' else 80, features) if kind == 'counts' else (size,)
            expected_dtype = dtype if kind == 'counts' else 'int64'
            if arr.shape != shape or str(arr.dtype) != expected_dtype:
                raise ValueError('Unexpected array header: ' + str(path))
            specs[str(path).replace('\\', '/')] = {'shape': list(arr.shape), 'dtype': str(arr.dtype)}
            del arr
    return specs


def collect(project, run, dataset, production=False):
    run = run.resolve()
    best, log = run / 'best.pt', run / 'run.json'
    if any((run / x).exists() for x in ('best_replay.pt', 'run_replay.json', 'best_replay.pt.tmp', 'run_replay.json.tmp')):
        raise FileExistsError('Replay output or staging file already exists: ' + str(run))
    info = read_json(log)
    if info.get('status') != 'completed':
        raise ValueError('Run is not completed: ' + str(run))
    cp = torch.load(best, map_location='cpu')
    if 'replay_metadata' in cp or cp.get('args') != info.get('args'):
        raise ValueError('Checkpoint args do not match run.json or already annotated')
    args = info['args']
    model = 'cnn' if args.get('variant') == 'count_cnn' else args['model']
    seed, hidden = int(args['seed']), int(args['hidden'])
    if model not in MODELS or seed < 0 or hidden <= 0 or int(args['epochs']) <= 0:
        raise ValueError('Unexpected model, seed or hidden width')
    if production and (seed not in SEEDS or hidden != 128 or run.name != model + '_seed' + str(seed)):
        raise ValueError('Run does not match the fixed production grid')
    if args.get('run') != run.name or (model == 'cnn' and args.get('dataset') != dataset):
        raise ValueError('Run identity or CNN dataset disagrees with arguments')
    if args.get('action') != 'train' or int(args.get('limit', 0)) != 0:
        raise ValueError('Expected complete production training run')
    if production and int(args['epochs']) != (40 if dataset == 'nmnist' else 200):
        raise ValueError('Unexpected training epoch budget')
    if not 1 <= int(cp['epoch']) <= int(args['epochs']):
        raise ValueError('Selected checkpoint epoch lies outside the training budget')
    manifest_rel = ('data/processed/split_manifest.json' if dataset == 'nmnist'
                    else 'data/dvsgesture/processed/split_manifest.json')
    manifest_sha = sha256(project / manifest_rel)
    if manifest_sha != info['environment']['manifest_sha256']:
        raise ValueError('Current manifest differs from the identity recorded at training')
    if dataset == 'nmnist':
        constants = dict(hidden=hidden, input_features=578, classes=10, source_bins=20,
                         input_scale=.25, beta=.8 if model == 'snn' else None,
                         threshold=1. if model == 'snn' else None, spatial_side=17)
        archives = {}
        for split in ('train', 'test'):
            provenance = read_json(project / 'data' / (split + '.provenance.json'))
            if not provenance.get('verified') or provenance.get('md5') != provenance.get('expected_md5'):
                raise ValueError('N-MNIST archive provenance is not verified')
            archives[split] = {k: provenance[k] for k in ('doi', 'url', 'bytes', 'md5', 'sha256')}
    else:
        cfg_path = project / 'gesture' / 'config.json'
        cfg = read_json(cfg_path)
        expected = {'input_features': 2048, 'classes': 11, 'source_bins': 20,
                    'beta': .8, 'threshold': 1., 'input_scale': .01009624081363268,
                    'training_total_events': 373449127, 'training_shape': [1020, 20, 2048]}
        if any(cfg.get(k) != v for k, v in expected.items()):
            raise ValueError('Current gesture config does not match declared production constants')
        constants = dict(hidden=hidden, input_features=2048, classes=11, source_bins=20,
                         input_scale=cfg['input_scale'], beta=.8 if model == 'snn' else None,
                         threshold=1. if model == 'snn' else None, spatial_side=32)
        archives = {'original': {'filename': 'DvsGesture.tar.gz',
                    'md5': '8a5c71fb11e24e5ca5b11866ca6c00a1',
                    'identity_evidence': 'published checksum and recorded prior verification; archive not rehashed here'}}
    if constants['input_features'] != 2 * constants['spatial_side'] ** 2:
        raise ValueError('Input dimensionality mismatch')
    shape_check(model, cp['model'], constants, int(info['parameters']))
    current_sources = {name: sha256(project / name) for name in
                       ('experiment.py', 'gesture_experiment.py', 'count_cnn.py', 'prepare_data.py',
                        'gesture_prepare.py', 'gesture_pack.py', 'replay_checkpoint.py',
                        'annotate_checkpoints.py', 'validate_native_replay.py')}
    metadata = {'schema_version': 1, 'dataset': dataset, 'model': model, 'seed': int(args['seed']),
                'constants': constants,
                'data': {'manifest_sha256': manifest_sha, 'manifest_relative_path': manifest_rel,
                         'archives': archives, 'array_specs': array_specs(project, dataset),
                         'identity_scope': 'manifest and recorded archive identifiers; does not hash processed array contents'},
                'provenance': {'original_best_sha256': sha256(best), 'run_json_sha256': sha256(log),
                               'runtime_engine_sha256': info['environment']['script_sha256'],
                               'runtime_wrapper_sha256': None, 'runtime_cnn_sha256': None,
                               'archive_source_sha256': current_sources,
                               'archive_source_note': 'current files at annotation time; not proof of exact runtime wrapper or CNN source'},
                'constants_evidence': ('current engine defaults and recorded training args; historical engine bytes can differ, and defaults were not stored in the checkpoint' if dataset == 'nmnist' else
                                       'current engine defaults and gesture/config.json; config is rewritten by configure and is not a per-run runtime record'),
                'selected_epoch': int(cp['epoch']), 'run_name': run.name}
    if dataset == 'gesture':
        metadata['provenance']['current_gesture_config_sha256'] = sha256(cfg_path)
        metadata['provenance']['current_gesture_config_wrapper_sha256'] = cfg.get('wrapper_sha256')
        metadata['provenance']['current_gesture_config_note'] = (
            'Configuration is overwritten by configure(); its wrapper hash is preserved as current-file evidence, not independently proven per-run runtime source.')
    return cp, metadata


def publish(run, cp, metadata):
    tmp = run / 'best_replay.pt.tmp'
    logtmp = run / 'run_replay.json.tmp'
    out = run / 'best_replay.pt'
    log = run / 'run_replay.json'
    try:
        enriched = dict(cp)
        enriched['replay_metadata'] = metadata
        with tmp.open('xb') as f:
            torch.save(enriched, f)
        check = torch.load(tmp, map_location='cpu')
        if set(check) != set(cp) | {'replay_metadata'} or not identical(check['replay_metadata'], metadata):
            raise ValueError('Replay metadata did not round-trip')
        if any(not identical(cp[k], check[k]) for k in cp):
            raise ValueError('Original checkpoint contents did not round-trip bitwise')
        record = dict(metadata, replay_best_sha256=sha256(tmp), preservation_check='all original checkpoint fields round-tripped bitwise')
        with logtmp.open('x', encoding='utf-8') as f:
            json.dump(record, f, indent=2)
            f.write('\n')
        os.rename(tmp, out)
        os.rename(logtmp, log)
    finally:
        for p in (tmp, logtmp):
            if p.exists():
                p.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=ROOT)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--all', action='store_true')
    group.add_argument('--run', type=Path)
    p.add_argument('--dataset', choices=('nmnist', 'gesture'))
    args = p.parse_args()
    project = args.project_root.resolve()
    if args.all:
        if args.dataset:
            p.error('--dataset is only used with --run')
        runs = [(project / ('gesture/results' if d == 'gesture' else 'results') / (m + '_seed' + str(s)), d)
                for d in ('nmnist', 'gesture') for m in MODELS for s in SEEDS]
        # Preflight every expected run before writing any production copies.
        for run, d in runs:
            cp, meta = collect(project, run, d, production=True)
            del cp, meta
    else:
        if not args.dataset:
            p.error('--run requires --dataset')
        runs = [(args.run.resolve(), args.dataset)]
    for run, dataset in runs:
        cp, meta = collect(project, run, dataset, production=args.all)
        publish(run, cp, meta)
        print('Annotated', dataset, run.name, flush=True)


if __name__ == '__main__':
    main()
