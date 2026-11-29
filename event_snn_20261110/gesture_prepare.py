"""Prepare *original* DVS128 Gesture AEDAT3/CSV trials into full-interval frames.

Run after independently and safely unpacking the official raw archive into --raw.
No archive extraction, package installation, downloads, or GPU are performed.
See https://github.com/fangwei123456/spikingjelly/blob/master/spikingjelly/datasets/dvs128_gesture.py
and https://docs.inivation.com/software/software-advanced-usage/file-formats/aedat-3.1.html
"""
import argparse
import csv
import json
import re
import struct
from pathlib import Path

import numpy as np


def packets(path):
    """Yield valid polarity packets (address, timestamp in microseconds)."""
    with path.open('rb') as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                raise ValueError('Missing AEDAT binary data/header terminator')
            if not line.startswith(b'#'):
                f.seek(pos)
                break
            if line.rstrip(b'\r\n') == b'#!END-HEADER':
                break
        while True:
            h = f.read(28)
            if not h:
                break
            if len(h) != 28:
                raise ValueError('Truncated packet header: ' + str(path))
            kind, source, size, ts_offset, overflow, capacity, number, valid = struct.unpack('<HHIIIIII', h)
            if not (size > 0 and number <= capacity and valid <= number and capacity * size <= 512 * 1024 * 1024):
                raise ValueError('Invalid packet header: ' + repr((kind, size, capacity, number, valid)))
            block = f.read(capacity * size)
            if len(block) != capacity * size:
                raise ValueError('Truncated packet: ' + str(path))
            if kind != 1:
                continue
            if size < 8 or ts_offset + 4 > size:
                raise ValueError('Unexpected polarity packet layout')
            addresses = np.ndarray((number,), '<u4', block, 0, (size,))
            timestamps = np.ndarray((number,), '<u4', block, ts_offset, (size,))
            mask = (addresses & 1) != 0
            if int(mask.sum()) != valid:
                raise ValueError('Valid event header count mismatch')
            yield addresses[mask], timestamps[mask].astype(np.int64) + (int(overflow) << 31)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', required=True, type=Path, help='Unpacked official DvsGesture directory')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--val-subjects', default='21,22,23', help='Comma-separated subjects from official training set')
    a = p.parse_args()
    val_subjects = {int(x) for x in a.val_subjects.split(',')}
    if not val_subjects or not val_subjects <= set(range(1, 24)):
        raise ValueError('Validation subjects must be nonempty subset of 1..23')
    root = a.raw.resolve()
    out = a.out.resolve()
    if out == root or root in out.parents:
        raise ValueError('Output must be separate from raw directory')
    split_files = {}
    for split in ('train', 'test'):
        matches = list(root.rglob('trials_to_' + split + '.txt'))
        if len(matches) != 1:
            raise ValueError('Expected exactly one official trials_to_%s.txt' % split)
        split_files[split] = [Path(x.strip()).name for x in matches[0].read_text().splitlines() if x.strip()]
    if set(split_files['train']) & set(split_files['test']):
        raise ValueError('Official train/test trial lists overlap')
    all_aedats = {}
    for f in root.rglob('*.aedat'):
        if f.name in all_aedats:
            raise ValueError('Duplicate trial basename: ' + f.name)
        all_aedats[f.name] = f
    out.mkdir(parents=True, exist_ok=True)
    records = []
    subjects = {'train': set(), 'val': set(), 'test': set()}
    overlaps = []
    for official_split, names in split_files.items():
        for name in names:
            if name not in all_aedats:
                raise FileNotFoundError(name)
            source = all_aedats[name]
            match = re.match(r'^user(\d+)_', name, re.I)
            if not match:
                raise ValueError('Unknown subject in ' + name)
            subject = int(match.group(1))
            split = 'test' if official_split == 'test' else ('val' if subject in val_subjects else 'train')
            subjects[split].add(subject)
            bins = 20 if split == 'train' else 80
            csv_path = source.with_name(source.stem + '_labels.csv')
            with csv_path.open(newline='') as f:
                rows = list(csv.reader(f))[1:]
            intervals = [(int(row[0]), int(row[1]), int(row[2])) for row in rows if row]
            if not intervals or any(not 1 <= c <= 11 or start >= end for c, start, end in intervals):
                raise ValueError('Invalid label intervals in ' + str(csv_path))
            for i, (_, s, e) in enumerate(intervals):
                for j in range(i):
                    _, os, oe = intervals[j]
                    if s < oe and os < e:
                        overlaps.append([name, j, i])
            frames = [np.zeros((bins, 2, 32, 32), dtype=np.uint64) for _ in intervals]
            counts = [0] * len(intervals)
            for address, timestamp in packets(source):
                x = (address >> 17) & 0x7fff
                y = (address >> 2) & 0x7fff
                polarity = (address >> 1) & 1
                if np.any(x >= 128) or np.any(y >= 128):
                    raise ValueError('Out-of-range spatial coordinate in ' + name)
                for i, (_, start, end) in enumerate(intervals):
                    mask = (timestamp >= start) & (timestamp < end)
                    n = int(mask.sum())
                    counts[i] += n
                    if n:
                        t = ((timestamp[mask] - start) * bins // (end - start)).astype(np.int64)
                        flat = (((t * 2 + polarity[mask]) * 32 + y[mask] // 4) * 32 + x[mask] // 4).astype(np.int64)
                        frames[i] += np.bincount(flat, minlength=bins * 2048).reshape(bins, 2, 32, 32).astype(np.uint64)
            split_dir = out / split
            split_dir.mkdir(exist_ok=True)
            for i, ((label, start, end), frame, count) in enumerate(zip(intervals, frames, counts)):
                if int(frame.sum()) != count or int(frame.max()) > np.iinfo(np.uint32).max:
                    raise ValueError('Count conservation or uint32 overflow failed')
                filename = '%s_%02d.npz' % (source.stem, i)
                target = split_dir / filename
                if target.exists():
                    raise FileExistsError(target)
                np.savez_compressed(target, frames=frame.astype(np.uint32), label=np.int64(label - 1),
                                    start_us=np.int64(start), end_us=np.int64(end), event_count=np.int64(count))
                records.append(dict(split=split, subject=subject, trial=name, interval=i, label=label - 1,
                                    duration_us=end-start, count=count, path=str(target.relative_to(out))))
            print(split, name, len(intervals), flush=True)
    if subjects['train'] & subjects['val'] or subjects['test'] & (subjects['train'] | subjects['val']):
        raise ValueError('Subject leakage across splits')
    if not val_subjects <= subjects['val']:
        raise ValueError('Not all validation subjects present')
    class_counts = {split: {str(c): sum(r['split'] == split and r['label'] == c for r in records)
                            for c in range(11)} for split in ('train', 'val', 'test')}
    manifest = dict(classes=11, class_mapping='CSV 1..11 mapped to 0..10, including Other',
                    interval='[start_us,end_us), normalized by annotation duration',
                    subjects={k: sorted(v) for k,v in subjects.items()}, overlapping_intervals=overlaps,
                    class_counts=class_counts, records=records)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
