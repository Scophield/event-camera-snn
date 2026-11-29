"""Compare a frozen replay model to saved clean native-resolution predictions.

This is an optional full-test-dataset evaluation. It is never run by annotation,
and it never overwrites saved prediction files or existing validation reports.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import replay_checkpoint as replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--dataset', choices=('nmnist', 'gesture'), required=True)
    p.add_argument('--model', choices=('snn', 'ann', 'cnn'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--atol', type=float, default=2e-5)
    p.add_argument('--rtol', type=float, default=1e-5)
    p.add_argument('--out', type=Path, help='New JSON report, default run/native_replay_validation.json')
    a = p.parse_args()
    if a.batch < 1 or a.atol < 0 or a.rtol < 0: p.error('Batch must be positive and tolerances nonnegative')
    run, root = a.run.resolve(), a.project_root.resolve()
    out = (a.out or run / 'native_replay_validation.json').resolve()
    tmp = out.with_name(out.name + '.tmp')
    if out.exists() or tmp.exists(): raise FileExistsError('Report or staging file already exists')
    torch.set_num_threads(1)
    cp = replay.load_replay_checkpoint(run / 'best_replay.pt', root, require_sidecar=True, require_originals=True,
                                       expected_dataset=a.dataset, expected_model=a.model, expected_seed=a.seed)
    model = replay.rebuild_model(cp, a.device).eval()
    data_dir = root / ('data/processed' if a.dataset == 'nmnist' else 'data/dvsgesture/processed')
    counts = np.load(data_dir / 'test_counts.npy', mmap_mode='r', allow_pickle=False)
    labels = np.load(data_dir / 'test_labels.npy', mmap_mode='r', allow_pickle=False)
    saved_path = run / 'evaluation' / 'test_p1.0_T20_fixed.npz'
    with np.load(saved_path, allow_pickle=False) as saved:
        old_logits, old_labels = saved['logits'], saved['labels']
    n = len(labels); classes = cp['replay_metadata']['constants']['classes']
    if old_logits.shape != (n, classes) or old_labels.shape != (n,):
        raise ValueError('Saved prediction dimensions differ from current dataset')
    labels_differ = int(np.count_nonzero(labels != old_labels))
    diff_sum = 0.; diff_max = 0.; nfinite = 0; nonfinite = 0; outside = 0; predictions_differ = 0
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n, a.batch):
            stop = min(i + a.batch, n)
            x = np.asarray(counts[i:stop], dtype=np.float32)
            x = x.reshape(len(x), 20, 4, x.shape[2]).sum(2)
            fresh = model(torch.from_numpy(x).to(a.device)).cpu().numpy()
            previous = old_logits[i:stop]
            finite = np.isfinite(fresh) & np.isfinite(previous)
            delta = np.abs(fresh.astype(np.float64) - previous.astype(np.float64))
            if np.any(finite):
                diff_sum += float(delta[finite].sum()); diff_max = max(diff_max, float(delta[finite].max()))
            nfinite += int(finite.sum()); nonfinite += int((~finite).sum())
            outside += int((~np.isclose(fresh, previous, rtol=a.rtol, atol=a.atol)).sum())
            predictions_differ += int(np.count_nonzero(fresh.argmax(1) != previous.argmax(1)))
    result = {'status': 'match_within_tolerance' if not (labels_differ or predictions_differ or outside or nonfinite) else 'discrepancy_observed',
              'dataset': a.dataset, 'model': a.model, 'seed': a.seed, 'samples': n,
              'device': a.device, 'threads': 1, 'batch': a.batch, 'torch': torch.__version__,
              'platform': platform.platform(), 'elapsed_seconds': time.perf_counter() - start,
              'saved_predictions_sha256': replay.sha256(saved_path),
              'checkpoint_sha256': replay.sha256(run / 'best_replay.pt'),
              'labels_differ': labels_differ, 'predictions_differ': predictions_differ,
              'logit_values_outside_tolerance': outside, 'nonfinite_logit_pairs': nonfinite,
              'max_abs_logit_difference': diff_max if nfinite else None,
              'mean_abs_logit_difference': diff_sum / nfinite if nfinite else None,
              'atol': a.atol, 'rtol': a.rtol,
              'interpretation': 'Differences are reported, not automatically attributed to hardware or implementation. A match checks this dataset and comparison only.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    os.rename(tmp, out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
