"""Paired-seed MWGBGT comparisons using the original training entry point.

Preview by default; --run explicitly launches training. Summaries use validation
metrics only, never choose configurations or epochs using test performance.
"""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    'baseline': 'mwgbgt',
    'mean': 'mwgbgt_mean',
    'full': 'mwgbgt_full',
    'long_window': 'mwgbgt_long_window',
    'dec16': 'mwgbgt_dec16',
    'norm': 'mwgbgt_norm',
}


def command(variant, seed, dataset, output, grouped=False):
    return [sys.executable, '-m', 'alter', 'model=' + VARIANTS[variant],
            'dataset=ABIDE_grouped' if grouped else 'dataset=ABIDE',
            *(['dataset.path=' + json.dumps(dataset.as_posix(), ensure_ascii=False)]
              if dataset is not None else []),
            'seed=' + str(seed), 'repeat_time=1', 'preprocess.continus=false',
            'dataset.drop_last=false', 'model.progress_every=0',
            'log_path=' + json.dumps(output.as_posix(), ensure_ascii=False),
            'hydra.run.dir=' + json.dumps((output / 'hydra').as_posix(), ensure_ascii=False),
            'hydra.job.chdir=false']


def best_validation_row(history):
    if not len(history):
        raise ValueError('Empty training history')
    if not all(math.isfinite(float(r['Val AUC'])) for r in history):
        raise ValueError('Nonfinite validation AUC')
    # First maximum matches the trainer's strict-improvement selection rule.
    row = max(history, key=lambda r: float(r['Val AUC']))
    return {'best_epoch': int(row['Epoch']), 'val_auc': float(row['Val AUC']),
            'val_loss': float(row['Val Loss'])}


def aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['variant'], []).append(row)
    result = []
    for variant, records in grouped.items():
        values = [r['val_auc'] for r in records]
        result.append({'variant': variant, 'runs': len(values),
                       'val_auc_mean': statistics.mean(values),
                       'val_auc_std': statistics.stdev(values) if len(values) > 1 else None})
    return result


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS,
                        default=['baseline', 'mean', 'full'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--dataset', default=None,
                        help='Optional data path; by default use the original ABIDE configuration')
    parser.add_argument('--output', default='result/mwgbgt_comparison')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--group-exact-duplicates', action='store_true',
                        help='Keep identical time series within one split; retain all rows')
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Variants and seeds must be unique')
    dataset = Path(args.dataset).resolve() if args.dataset is not None else None
    output = Path(args.output).resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    jobs = [(variant, seed, output / variant / ('seed_' + str(seed)))
            for variant in args.variants for seed in args.seeds]
    if not args.run:
        print(json.dumps([{'variant': v, 'seed': s, 'argv': command(v, s, dataset, p, args.group_exact_duplicates)}
                          for v, s, p in jobs], indent=2))
        return
    if dataset is not None and not dataset.is_file():
        parser.error('Dataset does not exist: ' + str(dataset))
    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT),
                              capture_output=True, text=True)
    manifest = {'revision': revision.stdout.strip() if revision.returncode == 0 else None,
                'dataset': str(dataset) if dataset is not None else None,
                'dataset_source': 'override' if dataset is not None else 'ABIDE configuration',
                'selection_metric': 'validation_auc_only',
                'jobs': [{'variant': v, 'seed': s, 'argv': command(v, s, dataset, p, args.group_exact_duplicates)}
                         for v, s, p in jobs]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    env = dict(os.environ, WANDB_MODE='disabled', PYTHONUNBUFFERED='1')
    rows = []
    print('Results directory: ' + str(output), flush=True)
    for variant, seed, destination in jobs:
        destination.mkdir(parents=True, exist_ok=False)
        log_path = destination / 'console.log'
        with log_path.open('w', encoding='utf-8') as log:
            completed = subprocess.run(command(variant, seed, dataset, destination, args.group_exact_duplicates),
                                       cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError('Training failed; see ' + str(log_path))
        histories = list(destination.glob('*/training_process.npy'))
        if len(histories) != 1:
            raise RuntimeError('Expected one completed training history in ' + str(destination))
        # Only load this script's locally produced training artifact.
        history = np.load(histories[0], allow_pickle=True)
        checkpoint = histories[0].parent / 'model.pt'
        if not checkpoint.is_file():
            raise RuntimeError('Missing best-model checkpoint: ' + str(checkpoint))
        row = {'variant': variant, 'seed': seed, **best_validation_row(history),
               'checkpoint': str(checkpoint)}
        rows.append(row)
        write_csv(output / 'validation_runs.csv', rows)
        write_csv(output / 'validation_summary.csv', aggregate(rows))
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
