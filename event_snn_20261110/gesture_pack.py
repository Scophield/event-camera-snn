"""Pack verified full-interval gesture samples into low-memory training arrays.

Source is the output directory of gesture_prepare.py, including manifest.json.
The destination is published only after all splits pass validation. No existing
destination or staging directory is overwritten.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

SPLITS = ('train', 'val', 'test')
BINS = {'train': 20, 'val': 80, 'test': 80}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.out.resolve()
    if dest == source or source in dest.parents or dest in source.parents:
        raise ValueError('Source and output must be separate directories')
    if not source.is_dir():
        raise FileNotFoundError(source)
    stage = dest.with_name(dest.name + '.staging')
    if dest.exists() or stage.exists():
        raise FileExistsError('Destination or staging directory already exists')
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    records = manifest['records']
    if manifest['classes'] != 11 or not records:
        raise ValueError('Expected a nonempty 11-class manifest')
    by_split = {s: [] for s in SPLITS}
    seen = set()
    subjects = {s: set() for s in SPLITS}
    for rec in records:
        split = rec['split']
        if split not in by_split or not 0 <= int(rec['label']) < 11:
            raise ValueError('Invalid split or label in manifest')
        path = (source / rec['path']).resolve()
        if source not in path.parents or path.parent != source / split or path.suffix != '.npz':
            raise ValueError('Sample path outside expected source split: ' + str(path))
        if path in seen or not path.is_file():
            raise ValueError('Duplicate or missing sample: ' + str(path))
        seen.add(path)
        by_split[split].append((rec, path))
        subjects[split].add(int(rec['subject']))
    disk = {p.resolve() for split in SPLITS for p in (source / split).glob('*.npz')}
    if disk != seen:
        raise ValueError('Sample files and manifest do not match')
    if any(not by_split[s] for s in SPLITS):
        raise ValueError('A required split is empty')
    if len(by_split['train']) + len(by_split['val']) != 1176 or len(by_split['test']) != 288:
        raise ValueError('Sample counts do not match the expected original-dataset split')
    if subjects['train'] & subjects['val'] or subjects['test'] & (subjects['train'] | subjects['val']):
        raise ValueError('Subject leakage between splits')
    if not (subjects['train'] | subjects['val']) <= set(range(1, 24)) or not subjects['test'] <= set(range(24, 30)):
        raise ValueError('Subjects violate official train/test partition')
    if any(subjects[s] != set(manifest['subjects'][s]) for s in SPLITS):
        raise ValueError('Subject identities do not match manifest')

    stage.mkdir(parents=True)
    packed_records = []
    for split in SPLITS:
        samples = by_split[split]
        counts = open_memmap(stage / (split + '_counts.npy'), mode='w+', dtype=np.uint32,
                             shape=(len(samples), BINS[split], 2048))
        labels = open_memmap(stage / (split + '_labels.npy'), mode='w+', dtype=np.int64,
                             shape=(len(samples),))
        event_sum = 0
        class_counts = [0] * 11
        max_cell = 0
        for index, (rec, path) in enumerate(samples):
            with np.load(path, allow_pickle=False) as sample:
                frame = sample['frames']
                label, start, end, count = (int(sample[k]) for k in ('label', 'start_us', 'end_us', 'event_count'))
                if frame.shape != (BINS[split], 2, 32, 32) or frame.dtype != np.uint32:
                    raise ValueError('Unexpected sample shape or count dtype: ' + str(path))
                if label != rec['label'] or count != rec['count'] or end - start != rec['duration_us'] or start >= end:
                    raise ValueError('Sample metadata differs from manifest: ' + str(path))
                total = int(np.sum(frame, dtype=np.uint64))
                if count <= 0 or total != count:
                    raise ValueError('Empty sample or event count mismatch: ' + str(path))
                counts[index] = frame.reshape(BINS[split], 2048)
                labels[index] = label
                event_sum += count
                class_counts[label] += 1
                max_cell = max(max_cell, int(frame.max()))
                packed_records.append(dict(rec, index=index, start_us=start, end_us=end))
        counts.flush()
        labels.flush()
        del counts, labels
        packed_counts = np.load(stage / (split + '_counts.npy'), mmap_mode='r', allow_pickle=False)
        packed_labels = np.load(stage / (split + '_labels.npy'), mmap_mode='r', allow_pickle=False)
        if (packed_counts.shape != (len(samples), BINS[split], 2048) or packed_counts.dtype != np.uint32
                or packed_labels.shape != (len(samples),) or packed_labels.dtype != np.int64):
            raise ValueError('Packed array shape or dtype mismatch: ' + split)
        packed_sum = sum(int(np.sum(packed_counts[i], dtype=np.uint64)) for i in range(len(samples)))
        if packed_sum != event_sum or not np.array_equal(packed_labels, [int(r['label']) for r, _ in samples]):
            raise ValueError('Packed event counts or labels differ from verified samples: ' + split)
        del packed_counts, packed_labels
        if split == 'test':
            np.save(stage / 'test_subjects.npy', np.asarray([int(r['subject']) for r, _ in samples], dtype=np.int16))
        if class_counts != [manifest['class_counts'][split][str(i)] for i in range(11)]:
            raise ValueError('Class totals differ from manifest: ' + split)
        if any(n == 0 for n in class_counts):
            raise ValueError('Split lacks at least one class: ' + split)
        stats = {'split': split, 'n': len(samples), 'n_samples': len(samples),
                 'raw_events': event_sum, 'retained_events': event_sum,
                 'raw_event_definition': 'valid polarity events in annotated intervals; overlaps counted once per sample',
                 'mean_count_per_cell': event_sum / (len(samples) * BINS[split] * 2048),
                 'time_bins': BINS[split], 'features_per_bin': 2048,
                 'max_count_per_cell': max_cell, 'class_counts': class_counts,
                 'subjects': sorted(subjects[split])}
        (stage / (split + '_stats.json')).write_text(json.dumps(stats, indent=2), encoding='utf-8')
        print(split, len(samples), 'events', event_sum, 'mean', stats['mean_count_per_cell'], flush=True)
    result = dict(manifest)
    result['records'] = packed_records
    result['format'] = 'Counts are uint32 [sample, time, polarity*32*32]; labels are int64.'
    result['official_expected_sample_counts'] = {'train_plus_val': 1176, 'test': 288}
    result['observed_sample_counts'] = {s: len(by_split[s]) for s in SPLITS}
    result['official_expected_counts_match'] = (len(by_split['train']) + len(by_split['val']) == 1176 and len(by_split['test']) == 288)
    (stage / 'split_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    stage.rename(dest)
    ready = {'status': 'completed', 'train': len(by_split['train']),
             'val': len(by_split['val']), 'test': len(by_split['test'])}
    ready_tmp = dest / 'READY.json.tmp'
    ready_tmp.write_text(json.dumps(ready, indent=2), encoding='utf-8')
    os.replace(ready_tmp, dest / 'READY.json')
    print('Published', dest, flush=True)


if __name__ == '__main__':
    main()
