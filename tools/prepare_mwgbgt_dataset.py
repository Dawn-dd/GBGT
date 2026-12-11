"""Quality-check one trusted local NPY dataset for the original MWGBGT loader.

No samples are selected using model performance. Keep all ROI positions; remove
whole records with invalid windows and audit every original row. Python 3.8+.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def prepare(source, output, layout='SNT', ratios=(.4, .5, .6), windows=3):
    source, output = Path(source), Path(output)
    audit = output.with_suffix('.audit.csv')
    report = output.with_suffix('.report.json')
    if output.resolve() == source.resolve() or any(p.exists() for p in (output, audit, report)):
        raise FileExistsError('Use a new output path; original data and existing outputs are never overwritten')
    if windows < 1 or not ratios or any(not 0 < r <= 1 for r in ratios):
        raise ValueError('Invalid window count or ratios')
    raw = np.load(source, allow_pickle=True).item()  # Only load your trusted local dataset.
    series = np.asarray(raw.get('timeseires', raw.get('timeseries')), dtype=np.float32)
    if layout == 'STN':
        series = series.transpose(0, 2, 1)
    labels = np.asarray(raw['label']).reshape(-1)
    if series.ndim != 3 or len(series) != len(labels):
        raise ValueError('Expected [records, ROI, time] and one label per record')
    bounds = [(0, series.shape[-1])]
    for ratio in ratios:
        width = int(series.shape[-1] * ratio)
        starts = np.floor(np.linspace(0, series.shape[-1]-width, windows)).astype(int)
        if width < 8 or len(set(starts)) != windows:
            raise ValueError('Window length < 8 or repeated windows; adjust ratios/count')
        bounds.extend((int(s), int(s+width)) for s in starts)
    bounds = sorted(set(bounds))
    groups = {}
    fingerprints = []
    for i, x in enumerate(series):
        fingerprint = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        fingerprints.append(fingerprint)
        groups.setdefault(fingerprint, []).append(i)
    decisions, kept = {}, []
    for rows in groups.values():
        if len(set(labels[rows].tolist())) != 1:
            for row in rows:
                decisions[row] = ('exclude_conflicting_labels', '')
            continue
        x = series[rows[0]]
        failures = []
        for start, end in bounds:
            view = x[:, start:end]
            if not np.isfinite(view).all():
                failures.append('{}:{} nonfinite'.format(start, end))
            else:
                roi = np.flatnonzero(view.std(-1) < 1e-6)
                if len(roi):
                    failures.append('{}:{} ROI={}'.format(start, end, roi.tolist()))
        if failures:
            for row in rows:
                decisions[row] = ('exclude_invalid_roi', '; '.join(failures))
            continue
        kept.append(rows[0])
        decisions[rows[0]] = ('retain', '')
        for row in rows[1:]:
            decisions[row] = ('exclude_exact_duplicate', 'representative={}'.format(rows[0]))
    kept.sort()
    if not kept:
        raise ValueError('No valid records remain')
    clean = series[kept]
    # Check in float32 after the exact global normalization used by the old loader.
    standardized = ((clean - clean.mean()) / clean.std()).astype(np.float32)
    for start, end in bounds:
        view = standardized[..., start:end]
        if not np.isfinite(view).all() or (view.std(-1) < 1e-6).any():
            raise ValueError('Near-constant ROI remains after loader normalization; inspect source precision')
    # Preserve every sample-aligned metadata array, including genuine site labels.
    result = {}
    for key, value in raw.items():
        if isinstance(value, (np.ndarray, list, tuple)) and np.ndim(value) > 0 and len(value) == len(series):
            result[key] = np.asarray(value)[kept]
        else:
            result[key] = value
    corr = np.stack([np.corrcoef(x) for x in clean]).astype(np.float32)
    result.update(timeseires=clean, corr=corr, adj=corr, label=labels[kept],
                  source_row_index=np.array(kept),
                  record_group_id=np.array([fingerprints[i] for i in kept]))
    if 'timeseries' in result:
        result['timeseries'] = clean
    if 'site' not in result:
        result['site'] = np.zeros(len(kept), dtype=int)
    counts = {name: sum(d[0] == name for d in decisions.values())
              for name in sorted(set(d[0] for d in decisions.values()))}
    summary = {'source': str(source.resolve()), 'output': str(output.resolve()),
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'input_records': len(series), 'retained_records': len(kept),
               'output_layout': 'SNT', 'ratios': list(ratios), 'windows': windows,
               'decisions': counts, 'class_counts': {str(c): int((labels[kept] == c).sum()) for c in np.unique(labels)},
               'identity_basis': 'exact_timeseries_groups_not_verified_subject_ids'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        np.save(f, result, allow_pickle=True)
    with audit.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['source_row_index', 'label', 'decision', 'details'])
        writer.writerows((i, labels[i], *decisions[i]) for i in range(len(series)))
    with report.open('x', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layout', choices=['SNT', 'STN'], default='SNT')
    parser.add_argument('--ratios', type=float, nargs='+', default=[.4, .5, .6])
    parser.add_argument('--windows', type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output, args.layout, args.ratios, args.windows),
                     ensure_ascii=False, indent=2))
