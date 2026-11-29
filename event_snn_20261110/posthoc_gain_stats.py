"""Paired fixed-model comparisons for the exploratory native-T20 gain audit.

Only reads the new gain predictions and original saved prediction/checkpoint
artifacts. The caller publishes returned JSON/CSV to its own new results folder.
No training, model inference, threshold tuning or output-file mutation occurs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (11, 22, 33)
RETENTIONS = (1.0, .5, .25)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bootstrap_contrasts(vectors, cluster_ids=None, repetitions=2000, seed=20261110):
    """Percentile intervals for columns of per-record, seed-averaged differences.

    With subject IDs, sample entire subjects with replacement and retain pooled
    record weighting, including the actual number of records per subject.
    """
    V = np.asarray(vectors, dtype=np.float64)
    if V.ndim != 2 or not len(V) or not V.shape[1] or not np.isfinite(V).all():
        raise ValueError('Expected finite nonempty [record, contrast] matrix')
    if repetitions < 1: raise ValueError('Bootstrap repetitions must be positive')
    rng = np.random.RandomState(seed)
    boot = np.empty((repetitions, V.shape[1]), dtype=np.float64)
    unique = None
    if cluster_ids is not None:
        cluster_ids = np.asarray(cluster_ids)
        if cluster_ids.ndim != 1 or len(cluster_ids) != len(V): raise ValueError('Misaligned subject IDs')
        unique, inverse = np.unique(cluster_ids, return_inverse=True)
        if len(unique) < 2: raise ValueError('At least two subjects required')
        sizes = np.bincount(inverse).astype(np.float64)
        sums = np.stack([V[inverse == i].sum(axis=0) for i in range(len(unique))])
    for start in range(0, repetitions, 32):
        k = min(32, repetitions - start)
        if unique is None:
            counts = np.stack([np.bincount(rng.randint(0, len(V), len(V)), minlength=len(V)) for _ in range(k)])
            boot[start:start+k] = counts @ V / len(V)
        else:
            weights = np.stack([np.bincount(rng.randint(0, len(unique), len(unique)), minlength=len(unique)) for _ in range(k)])
            boot[start:start+k] = (weights @ sums) / (weights @ sizes)[:, None]
    return V.mean(axis=0), np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def cell_metrics(logits, labels):
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.shape != (len(logits),) or not np.isfinite(logits).all():
        raise ValueError('Prediction shape, label order or logits invalid')
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]): raise ValueError('Labels outside class range')
    correct = logits.argmax(axis=1) == labels
    by_class = [float(correct[labels == c].mean()) if np.any(labels == c) else None for c in range(logits.shape[1])]
    if any(x is None for x in by_class): raise ValueError('Test set is missing a class')
    return correct, float(correct.mean()), float(np.mean(by_class))


def ann_oracle_logits(logits, bias, retention):
    """Original analysis uses float64 logits and bias before compensation."""
    if retention <= 0: raise ValueError('Retention must be positive')
    logits = np.asarray(logits, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    return (logits - bias) / retention + bias


def checked_cnn_oracle(saved, fixed, bias, retention):
    """Return saved CNN oracle after checking the float32 writer arithmetic."""
    if retention <= 0: raise ValueError('Retention must be positive')
    expected = ((np.asarray(fixed, dtype=np.float32) - np.asarray(bias, dtype=np.float32)) /
                retention + np.asarray(bias, dtype=np.float32)).astype(np.float64)
    saved = np.asarray(saved, dtype=np.float64)
    if saved.shape != expected.shape or not np.allclose(saved, expected, atol=2e-5, rtol=0):
        raise ValueError('Saved CNN oracle mismatch')
    return saved


def read_logits(path, labels, input_hashes):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        logits = z['logits'].astype(np.float64)
        actual = z['labels'].astype(np.int64)
    if not np.array_equal(actual, labels): raise ValueError('Label/order mismatch: ' + str(path))
    if logits.ndim != 2 or len(logits) != len(labels) or not np.isfinite(logits).all():
        raise ValueError('Invalid logits: ' + str(path))
    input_hashes[str(path)] = sha256(path)
    return logits


def summarize_dataset(project_root, dataset, output_dir, repetitions=2000, seed=20261110):
    """Summarize gain SNN and pair against raw SNN, oracle ANN and oracle CNN.

    Gain files are `snn_seed{seed}_p{p}_T20_oracle_gain.npz`, with 1.0, 0.5,
    and 0.25 string spellings, in the caller's new output directory. ANN oracle
    uses float64 saved logits and checkpoint readout bias, matching the original
    analysis; CNN oracle is the existing saved oracle prediction array.
    """
    import replay_checkpoint as replay

    project = Path(project_root).resolve(); output = Path(output_dir).resolve()
    if dataset not in ('nmnist', 'gesture'): raise ValueError('Unknown dataset')
    root = project if dataset == 'nmnist' else project / 'gesture'
    data_root = project / ('data/processed' if dataset == 'nmnist' else 'data/dvsgesture/processed')
    labels_path = data_root / 'test_labels.npy'
    labels = np.load(labels_path, allow_pickle=False).astype(np.int64)
    if labels.shape != ((10000,) if dataset == 'nmnist' else (288,)):
        raise ValueError('Unexpected test-label size')
    hashes = {str(labels_path): sha256(labels_path)}
    subjects = None
    if dataset == 'gesture':
        subjects_path = data_root / 'test_subjects.npy'; manifest_path = data_root / 'split_manifest.json'
        subjects = np.load(subjects_path, allow_pickle=False)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        rows = sorted((x for x in manifest['records'] if x['split'] == 'test'), key=lambda r: int(r['index']))
        if ([int(r['index']) for r in rows] != list(range(len(labels))) or
            not np.array_equal([int(r['label']) for r in rows], labels) or
            not np.array_equal([int(r['subject']) for r in rows], subjects) or
            set(subjects.tolist()) != set(range(24, 30))):
            raise ValueError('Test subject IDs or manifest rows are misaligned')
        hashes[str(subjects_path)] = sha256(subjects_path); hashes[str(manifest_path)] = sha256(manifest_path)
    results, cells = {}, []
    for model_seed in SEEDS:
        bias = {}
        for model in ('ann', 'cnn'):
            run = root / 'results' / (model + '_seed' + str(model_seed))
            cp = replay.load_for_evaluation(run, project, expected_dataset=dataset, expected_model=model, expected_seed=model_seed)
            bias[model] = cp['model']['readout.bias'].detach().cpu().numpy().astype(np.float64)
            for f in ('best.pt', 'best_replay.pt', 'run.json', 'run_replay.json'):
                path = run / f
                if path.exists(): hashes[str(path)] = sha256(path)
        for retention in RETENTIONS:
            token = str(retention)
            gain_path = output / ('snn_seed%d_p%s_T20_oracle_gain.npz' % (model_seed, token))
            gain = read_logits(gain_path, labels, hashes)
            raw = read_logits(root / 'results' / ('snn_seed%d' % model_seed) / 'evaluation' / ('test_p%s_T20_fixed.npz' % token), labels, hashes)
            ann = read_logits(root / 'results' / ('ann_seed%d' % model_seed) / 'evaluation' / ('test_p%s_T20_fixed.npz' % token), labels, hashes)
            ann = ann_oracle_logits(ann, bias['ann'], retention)
            cnn_dir = root / 'results' / ('cnn_seed%d' % model_seed) / 'evaluation'
            cnn_fixed = read_logits(cnn_dir / ('test_p%s_T20_fixed.npz' % token), labels, hashes)
            cnn = read_logits(cnn_dir / ('test_p%s_T20_oracle_retention.npz' % token), labels, hashes)
            # Match original CNN writer's float32 positive-homogeneity arithmetic.
            cnn = checked_cnn_oracle(cnn, cnn_fixed, bias['cnn'], retention)
            for variant, logits in [('snn_gain',gain),('snn_raw',raw),('ann_oracle',ann),('cnn_oracle',cnn)]:
                correct, accuracy, balanced = cell_metrics(logits, labels)
                results[(variant,model_seed,retention)] = correct.astype(np.float64)
                cells.append({'dataset':dataset, 'model':variant, 'seed':model_seed, 'retention':retention,
                              'n':len(labels), 'accuracy':accuracy, 'balanced_accuracy':balanced})
    summary = []
    for variant in ('snn_gain','snn_raw','ann_oracle','cnn_oracle'):
        for retention in RETENTIONS:
            rows = [r for r in cells if r['model']==variant and r['retention']==retention]
            summary.append({'dataset':dataset,'model':variant,'retention':retention,'n_seeds':len(rows),
                            'accuracy_mean':float(np.mean([r['accuracy'] for r in rows])),
                            'accuracy_sd':float(np.std([r['accuracy'] for r in rows],ddof=1)),
                            'balanced_accuracy_mean':float(np.mean([r['balanced_accuracy'] for r in rows])),
                            'balanced_accuracy_sd':float(np.std([r['balanced_accuracy'] for r in rows],ddof=1))})
    contrasts, vectors = [], []
    for retention in RETENTIONS:
        for reference in ('snn_raw','ann_oracle','cnn_oracle'):
            diff = np.mean([results[('snn_gain',s,retention)] - results[(reference,s,retention)] for s in SEEDS], axis=0)
            vectors.append(diff)
            contrasts.append({'dataset':dataset,'retention':retention,'model':'snn_gain','reference':reference,
                              'fixed_checkpoint_count':3 if reference == 'snn_raw' else 6})
    point, low, high = bootstrap_contrasts(np.stack(vectors, axis=1), subjects, repetitions, seed)
    for i, row in enumerate(contrasts):
        row.update(accuracy_difference=float(point[i]),ci95_low=float(low[i]),ci95_high=float(high[i]),
                   bootstrap_unit='subject' if subjects is not None else 'record',
                   n_records=len(labels),n_clusters=6 if subjects is not None else None,
                   bootstrap_replicates=repetitions)
    return {'dataset':dataset,'cells':cells,'summary':summary,'paired_contrasts':contrasts,
            'bootstrap':{'repetitions':repetitions,'seed':seed,'unit':'subject' if subjects is not None else 'record',
              'estimand':'pooled-record accuracy difference after averaging three fixed seed-pair correctness differences',
              'interval':'percentile 95%; conditional on fixed checkpoints and observed test set; exploratory and unadjusted',
              'n_subjects':6 if subjects is not None else None},'input_hashes':hashes}
