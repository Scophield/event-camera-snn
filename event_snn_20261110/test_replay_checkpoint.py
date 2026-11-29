"""Lightweight synthetic replay and negative-validation checks; no training."""
import ast
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import experiment as engine
import replay_checkpoint as replay

ROOT = Path(__file__).resolve().parent


def current_cnn_class(side, classes, scale):
    # Read the class alone: count_cnn.py executes an argparse runner on import.
    tree = ast.parse((ROOT / 'count_cnn.py').read_text(encoding='utf-8'))
    node = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'CountCNN')
    scope = {'nn': nn, 'F': F, 'torch': torch, 'side': side, 'classes': classes, 'scale': scale}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'count_cnn.py', 'exec'), scope)
    return scope['CountCNN']


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for dataset, dims in [('nmnist', (578, 10, 17, .25)), ('gesture', (2048, 11, 32, .01009624081363268))]:
        features, classes, side, scale = dims
        c = dict(hidden=128, input_features=features, classes=classes, spatial_side=side,
                 source_bins=20, input_scale=scale, beta=.8, threshold=1.)
        for kind in ('snn', 'ann', 'cnn'):
            if kind == 'snn':
                original = engine.SmallSNN(hidden=128, beta=.8, source_bins=20, input_scale=scale)
            elif kind == 'ann':
                original = engine.CountANN(hidden=128, source_bins=20, input_scale=scale)
            else:
                original = current_cnn_class(side, classes, scale)(128)
            if kind != 'cnn' and dataset == 'gesture':
                original.fc = nn.Linear(features, 128, bias=False)
                original.readout = nn.Linear(128, classes)
            cp = {'model': original.state_dict(), 'replay_metadata': {'model': kind, 'constants': c}}
            candidate = replay.rebuild_model(cp)
            for bins in (5, 20, 40):
                x = torch.rand(1, bins, features)
                modes = ('fixed', 'leak_only', 'physical', 'integral_rate', 'integral_literal', 'resample') if kind == 'snn' else ('fixed',)
                with torch.no_grad():
                    for mode in modes:
                        a, astats = original(x, mode, True); b, bstats = candidate(x, mode, True)
                        assert torch.equal(a, b), (dataset, kind, bins, mode, 'logits')
                        for key in astats:
                            assert torch.equal(astats[key], bstats[key]) if torch.is_tensor(astats[key]) else astats[key] == bstats[key]
        print(dataset, 'all model and mode logits/statistics bitwise equal')

    with tempfile.TemporaryDirectory(prefix='replay_test_', dir=ROOT) as temp:
        root = Path(temp); directory = root / 'data' / 'dvsgesture' / 'processed'; directory.mkdir(parents=True); (root / 'gesture').mkdir()
        manifest = directory / 'split_manifest.json'; manifest.write_text('{}', encoding='utf-8')
        specs = {}
        for split, n in [('train', 1020), ('val', 156), ('test', 288)]:
            prefix = 'data/dvsgesture/processed/' + split
            specs[prefix + '_counts.npy'] = {'shape': [n, 20 if split == 'train' else 80, 2048], 'dtype': 'uint32'}
            specs[prefix + '_labels.npy'] = {'shape': [n], 'dtype': 'int64'}
        def fake_load(path, **kwargs):
            key = Path(path).relative_to(root).as_posix(); spec = specs[key]
            return SimpleNamespace(shape=tuple(spec['shape']), dtype=np.dtype(spec['dtype']))
        c = dict(hidden=128, input_features=2048, classes=11, spatial_side=32, source_bins=20,
                 input_scale=.01009624081363268, beta=.8, threshold=1.)
        (root / 'gesture' / 'config.json').write_text(json.dumps(c), encoding='utf-8')
        cp = {'args': {'hidden': 128, 'seed': 11, 'model': 'snn'}, 'model': replay.ReplaySNN(c).state_dict(), 'replay_metadata': {
              'schema_version': 1, 'dataset': 'gesture', 'model': 'snn', 'seed': 11, 'constants': c,
              'data': {'manifest_relative_path': 'data/dvsgesture/processed/split_manifest.json', 'manifest_sha256': replay.sha256(manifest),
                       'array_specs': {k: dict(v) for k, v in specs.items()}},
              'provenance': {'archive_source_sha256': {}}}}
        with patch.object(replay.np, 'load', side_effect=fake_load):
            replay.validate_metadata(cp, root, expected_dataset='gesture', expected_model='snn', expected_seed=11)
            for change in ('manifest', 'dataset', 'config', 'array'):
                try:
                    if change == 'manifest': manifest.write_text('{"changed":true}', encoding='utf-8')
                    if change == 'config': (root / 'gesture' / 'config.json').write_text(json.dumps(dict(c, input_scale=1.)), encoding='utf-8')
                    if change == 'array': specs['data/dvsgesture/processed/train_counts.npy']['dtype'] = 'uint16'
                    replay.validate_metadata(cp, root, expected_dataset='nmnist' if change == 'dataset' else 'gesture')
                except ValueError:
                    pass
                else:
                    raise AssertionError('Expected mismatch rejection: ' + change)
                manifest.write_text('{}', encoding='utf-8')
                (root / 'gesture' / 'config.json').write_text(json.dumps(c), encoding='utf-8')
                specs['data/dvsgesture/processed/train_counts.npy']['dtype'] = 'uint32'
    print('Manifest, dataset, live configuration and array header mismatches rejected')


def live_smoke():
    """Use only temporary copies of completed checkpoints; synthetic inputs."""
    import annotate_checkpoints as annotate
    torch.set_num_threads(1)
    for dataset, kind in [('nmnist', 'snn'), ('nmnist', 'ann'), ('nmnist', 'cnn'), ('gesture', 'snn')]:
        source = ROOT / ('gesture/results' if dataset == 'gesture' else 'results') / (kind + '_seed11')
        with tempfile.TemporaryDirectory(prefix='replay_test_', dir=ROOT) as temp:
            run = Path(temp) / source.name; run.mkdir()
            for name in ('best.pt', 'run.json'): shutil.copy2(source / name, run / name)
            original, meta = annotate.collect(ROOT, run, dataset)
            annotate.publish(run, original, meta)
            cp = replay.load_replay_checkpoint(run / 'best_replay.pt', ROOT,
                                               require_sidecar=True, require_originals=True,
                                               expected_dataset=dataset, expected_model=kind, expected_seed=11)
            assert all(annotate.identical(original[k], cp[k]) for k in original)
            if dataset == 'nmnist' and kind == 'snn':
                for filename in ('best_replay.pt', 'best.pt', 'run.json'):
                    file = run / filename; before = file.read_bytes()
                    try:
                        file.write_bytes(before + b' ')
                        try: replay.load_replay_checkpoint(run / 'best_replay.pt', ROOT, require_sidecar=True, require_originals=True)
                        except ValueError: pass
                        else: raise AssertionError('Expected checksum rejection: ' + filename)
                    finally: file.write_bytes(before)
            c = meta['constants']
            if kind == 'snn':
                base = engine.SmallSNN(c['hidden'], c['beta'], c['source_bins'], c['input_scale'])
            elif kind == 'ann':
                base = engine.CountANN(c['hidden'], c['source_bins'], c['input_scale'])
            else:
                base = current_cnn_class(c['spatial_side'], c['classes'], c['input_scale'])(c['hidden'])
            if kind != 'cnn' and dataset == 'gesture':
                base.fc = nn.Linear(c['input_features'], c['hidden'], bias=False)
                base.readout = nn.Linear(c['hidden'], c['classes'])
            base.load_state_dict(original['model'])
            model = replay.rebuild_model(cp)
            with torch.no_grad():
                x = torch.rand(2, 20, c['input_features'])
                assert torch.equal(base(x), model(x)), (dataset, kind)
        print(dataset, kind, 'temporary checkpoint round trip and synthetic-logit parity passed')


def validator_smoke():
    import validate_native_replay as validator
    class Dummy(nn.Module):
        def forward(self, x):
            return torch.tensor([[.25, .75]], dtype=torch.float32).repeat(len(x), 1)
    with tempfile.TemporaryDirectory(prefix='replay_test_', dir=ROOT) as temp:
        root = Path(temp); data = root / 'data' / 'processed'; data.mkdir(parents=True)
        run = root / 'run'; (run / 'evaluation').mkdir(parents=True)
        (run / 'best_replay.pt').write_bytes(b'synthetic')
        np.save(data / 'test_counts.npy', np.zeros((2, 80, 4), dtype=np.uint16))
        np.save(data / 'test_labels.npy', np.array([1, 0], dtype=np.int64))
        predictions = run / 'evaluation' / 'test_p1.0_T20_fixed.npz'
        cp = {'replay_metadata': {'constants': {'classes': 2}}}
        argv = ['validator', '--run', str(run), '--project-root', str(root), '--dataset', 'nmnist',
                '--model', 'ann', '--seed', '11']
        np.savez_compressed(predictions, logits=np.array([[.25,.75],[.25,.75]], dtype=np.float32), labels=np.array([1,0]))
        with patch.object(sys, 'argv', argv), patch.object(validator.replay, 'load_replay_checkpoint', return_value=cp), patch.object(validator.replay, 'rebuild_model', return_value=Dummy()):
            validator.main()
        report = json.loads((run / 'native_replay_validation.json').read_text())
        assert report['status'] == 'match_within_tolerance' and report['predictions_differ'] == 0
        np.savez_compressed(predictions, logits=np.array([[.75,.25],[.25,.75]], dtype=np.float32), labels=np.array([1,1]))
        with patch.object(sys, 'argv', argv + ['--out', str(run / 'different.json')]), patch.object(validator.replay, 'load_replay_checkpoint', return_value=cp), patch.object(validator.replay, 'rebuild_model', return_value=Dummy()):
            validator.main()
        report = json.loads((run / 'different.json').read_text())
        assert report['status'] == 'discrepancy_observed' and report['predictions_differ'] == 1 and report['labels_differ'] == 1
    print('Native validator synthetic match and mismatch reports passed')


if __name__ == '__main__':
    main()
    validator_smoke()
    if '--live-smoke' in sys.argv:
        live_smoke()
