"""Post-test-inspection, known-p SNN input-gain sensitivity; no model fitting.

GPU inference is only launched when this script is explicitly executed. All
outputs are new, and original prediction files/checkpoints are never changed.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import replay_checkpoint as replay
import posthoc_gain_stats as stats

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 22, 33)
RETENTIONS = (1., .5, .25)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def checkpoint_provenance(run, checkpoint):
    """Describe the checkpoint selected by load_for_evaluation, old or fresh."""
    run = Path(run)
    annotated = run / 'best_replay.pt'
    best = run / 'best.pt'
    run_json = run / 'run.json'
    if annotated.exists():
        prior = checkpoint['replay_metadata']['provenance']
        return {'checkpoint_sha256': sha256(annotated),
                'original_best_sha256': prior['original_best_sha256'],
                'run_json_sha256': prior['run_json_sha256'],
                'sidecar_sha256': sha256(run / 'run_replay.json')}
    # A fresh metadata-bearing best.pt is itself the original checkpoint;
    # load_for_evaluation already verified its digest against run.json.
    best_sha = sha256(best)
    return {'checkpoint_sha256': best_sha, 'original_best_sha256': best_sha,
            'run_json_sha256': sha256(run_json), 'sidecar_sha256': None}


def aggregate_to_native(counts):
    """Same float32 cast then sum as the original batch_input implementation."""
    x = np.asarray(counts, dtype=np.float32)
    if x.ndim != 3 or x.shape[1] != 80: raise ValueError('Expected 80 fine temporal bins')
    return x.reshape(len(x), 20, 4, x.shape[2]).sum(2)


def check_clean_replay(saved_logits, saved_labels, logits, labels):
    if saved_logits.shape != logits.shape or not np.array_equal(saved_labels, labels):
        raise ValueError('Clean replay shape or label order differs from saved native output')
    if not np.isfinite(logits).all() or not np.isfinite(saved_logits).all():
        raise ValueError('Non-finite clean replay logits')
    if not np.allclose(saved_logits, logits, atol=2e-5, rtol=0):
        raise ValueError('Clean replay logits exceed 2e-5 absolute tolerance (no relative tolerance)')
    if not np.array_equal(saved_logits.argmax(1), logits.argmax(1)):
        raise ValueError('Clean replay predicted classes differ from saved native predictions')
    return float(np.max(np.abs(saved_logits.astype(np.float64)-logits.astype(np.float64))))


def infer(model, arr, retention, batch, device, classes):
    if retention not in RETENTIONS: raise ValueError('Unexpected retention')
    result = np.empty((len(arr), classes), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(arr), batch):
            stop = min(start+batch, len(arr))
            x = torch.from_numpy(aggregate_to_native(arr[start:stop])).to(device)
            # p is the known synthetic retention. p=1 is the native identity.
            result[start:stop] = model(x / retention, mode='fixed').cpu().numpy()
    if not np.isfinite(result).all(): raise ValueError('Non-finite model logits')
    return result


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    if path.exists() or tmp.exists(): raise FileExistsError(str(path))
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')
    os.rename(tmp, path)


def save_csv(path, rows):
    if not rows: raise ValueError('Cannot write an empty summary: ' + str(path))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    if path.exists() or tmp.exists(): raise FileExistsError(str(path))
    with tmp.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k,v in row.items()})
    os.rename(tmp, path)


def save_prediction(path, logits, labels):
    tmp = path.with_suffix('.npz.tmp')
    if path.exists() or tmp.exists(): raise FileExistsError(str(path))
    with tmp.open('xb') as f: np.savez_compressed(f, logits=logits, labels=labels)
    os.rename(tmp, path)


def dataset_run(dataset, device, bootstrap):
    dataset_root = ROOT if dataset == 'nmnist' else ROOT / 'gesture'
    data_dir = ROOT / ('data/processed' if dataset == 'nmnist' else 'data/dvsgesture/processed')
    out = dataset_root / 'results' / 'posthoc_snn_gain'
    if out.exists(): raise FileExistsError('Refusing to overwrite existing analysis: ' + str(out))
    classes, batch = (10, 128) if dataset == 'nmnist' else (11, 64)
    inputs = {1.: data_dir / 'test_counts.npy', .5: data_dir / 'test_keep0p5.npy', .25: data_dir / 'test_keep0p25.npy'}
    labels = np.load(data_dir / 'test_labels.npy', mmap_mode='r', allow_pickle=False)
    arrays = {p: np.load(path, mmap_mode='r', allow_pickle=False) for p,path in inputs.items()}
    expected = ((10000, 80, 578), np.dtype('uint16')) if dataset == 'nmnist' else ((288, 80, 2048), np.dtype('uint32'))
    if any(a.shape != expected[0] or a.dtype != expected[1] for a in arrays.values()) or labels.shape != (expected[0][0],):
        raise ValueError('Unexpected input shapes/dtypes')
    # Preflight all checkpoints and saved clean predictions before any output.
    checkpoints = {}
    clean = {}
    for seed in SEEDS:
        run = dataset_root / 'results' / ('snn_seed' + str(seed))
        checkpoints[seed] = replay.load_for_evaluation(run, ROOT, expected_dataset=dataset, expected_model='snn', expected_seed=seed)
        path = run / 'evaluation' / 'test_p1.0_T20_fixed.npz'
        with np.load(path, allow_pickle=False) as z: clean[seed] = (z['logits'], z['labels'])
        if not np.array_equal(clean[seed][1], labels): raise ValueError('Saved clean labels do not match test labels')
    out.mkdir(parents=True, exist_ok=False)
    try:
        checkpoint_records = {str(s): checkpoint_provenance(dataset_root/'results'/('snn_seed'+str(s)), checkpoints[s]) for s in SEEDS}
        provenance = {'dataset': dataset, 'posthoc': True, 'execution_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      'protocol': 'POSTHOC_INPUT_GAIN.md', 'known_gain': 'input counts divided by the known synthetic p',
                      'bins': 20, 'retentions': list(RETENTIONS), 'seeds': list(SEEDS), 'batch': batch,
                      'device': device, 'threads': 1, 'torch': torch.__version__, 'numpy': np.__version__,
                      'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
                      'python': sys.version, 'platform': platform.platform(), 'command': sys.argv,
                      'source_sha256': {p: sha256(ROOT/p) for p in ('posthoc_snn_gain.py', 'posthoc_gain_stats.py', 'POSTHOC_INPUT_GAIN.md', 'replay_checkpoint.py')},
                      'data_sha256': {str(path.relative_to(ROOT)): sha256(path) for path in [*inputs.values(), data_dir/'test_labels.npy', data_dir/'split_manifest.json']},
                      'checkpoint_sha256': {s: record['checkpoint_sha256'] for s,record in checkpoint_records.items()},
                      'checkpoint_records': {s: {k:v for k,v in record.items() if k != 'checkpoint_sha256'} for s,record in checkpoint_records.items()},
                      'archive_identifiers': checkpoints[SEEDS[0]]['replay_metadata']['data']['archives'],
                      'clean_prediction_sha256': {str(s): sha256(dataset_root/'results'/('snn_seed'+str(s))/'evaluation'/'test_p1.0_T20_fixed.npz') for s in SEEDS},
                      'native_guard_max_abs': {}, 'bootstrap_repetitions': bootstrap}
        for seed in SEEDS:
            model = replay.rebuild_model(checkpoints[seed], device).eval()
            for p in RETENTIONS:
                logits = infer(model, arrays[p], p, batch, device, classes)
                if p == 1.:
                    provenance['native_guard_max_abs'][str(seed)] = check_clean_replay(*clean[seed], logits, labels)
                save_prediction(out / f'snn_seed{seed}_p{p}_T20_oracle_gain.npz', logits, np.asarray(labels))
                print(json.dumps({'dataset':dataset, 'seed':seed, 'retention':p, 'n':len(labels), 'stage':'inference_complete'}), flush=True)
            del model
        summary = stats.summarize_dataset(ROOT, dataset, out, repetitions=bootstrap, seed=20261110)
        atomic_json(out/'summary.json', {'provenance':provenance, **summary})
        save_csv(out/'raw_cells.csv', summary['cells'])
        save_csv(out/'summary_cells.csv', summary['summary'])
        save_csv(out/'paired_contrasts.csv', summary['paired_contrasts'])
        lines = ['# Post-hoc known-retention SNN input-gain control', '',
                 'Exploratory control specified after core test inspection. Counts are divided by the known synthetic retention p before the frozen SNN; this does not restore deleted events.',
                 'Intervals resample test records (N-MNIST) or the six test subjects as clusters (Gesture), conditional on the fixed trained checkpoints and dataset. No multiplicity correction.', '',
                 '| Retention | Mean SNN accuracy | Seed SD | Mean balanced accuracy |', '|---:|---:|---:|---:|']
        for row in summary['summary']:
            if row.get('model') == 'snn_gain':
                lines.append('| {retention:g} | {accuracy_mean:.6f} | {accuracy_sd:.6f} | {balanced_accuracy_mean:.6f} |'.format(**row))
        lines += ['', 'Paired contrasts against the raw SNN and oracle ANN/CNN are in `paired_contrasts.csv`; values are accuracy differences, not independent experiments.',
                  'The treatment uses the known synthetic thinning probability. It requires that information and is not an unknown-retention deployment method.', '']
        brief = out/'evidence_brief.md'
        with brief.open('x', encoding='utf-8') as f: f.write('\n'.join(lines))
        output_paths = [out/'summary.json', out/'raw_cells.csv', out/'summary_cells.csv', out/'paired_contrasts.csv', brief]
        output_paths += [out/f'snn_seed{s}_p{p}_T20_oracle_gain.npz' for s in SEEDS for p in RETENTIONS]
        atomic_json(out/'COMPLETED.json', {'status':'completed', 'dataset':dataset,
                    'new_snn_cells':sum(row['model']=='snn_gain' for row in summary['cells']),
                    'nontrivial_snn_cells':sum(row['model']=='snn_gain' and row['retention']<1 for row in summary['cells']),
                    'output_sha256':{f.name:sha256(f) for f in output_paths}})
    except BaseException as exc:
        atomic_json(out/'FAILED.json', {'status':'failed', 'dataset':dataset, 'error':str(exc)})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('nmnist','gesture','all'), default='all')
    p.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    p.add_argument('--bootstrap', type=int, default=2000)
    a = p.parse_args()
    if a.bootstrap < 1: p.error('--bootstrap must be positive')
    if a.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but not available')
    torch.set_num_threads(1)
    for dataset in (('nmnist','gesture') if a.dataset == 'all' else (a.dataset,)):
        dataset_run(dataset, a.device, a.bootstrap)


if __name__ == '__main__': main()
