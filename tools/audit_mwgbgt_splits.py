"""Inspect actual ABIDE loader splits without training or changing records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from alter.dataset import dataset_factory


def describe(labels, sites, indices):
    labels, sites = labels[indices], sites[indices]
    return {'count': len(indices), 'positive_rate': float(np.mean(labels == 1)),
            'sites': {str(site): {'count': int(np.sum(sites == site)),
                                 'positive_count': int(np.sum((sites == site) & (labels == 1)))}
                      for site in np.unique(sites)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default=None)
    parser.add_argument('--group-exact-duplicates', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--output', default='result/mwgbgt_split_audit.json')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    overrides = ['model=mwgbgt',
                 'dataset=ABIDE_grouped' if args.group_exact_duplicates else 'dataset=ABIDE',
                 'dataset.drop_last=false']
    if args.dataset is not None:
        overrides.append('dataset.path=' + json.dumps(Path(args.dataset).resolve().as_posix()))
    with initialize_config_dir(version_base=None, config_dir=str(root / 'alter/conf')):
        cfg = compose(config_name='config', overrides=overrides)
    source = np.load(cfg.dataset.path, allow_pickle=True).item()
    labels = np.asarray(source['label']).reshape(-1)
    sites = np.asarray(source['site']).reshape(-1)
    hashes = {}
    for i, series in enumerate(source['timeseires']):
        digest = hashlib.sha256(np.ascontiguousarray(series).tobytes()).hexdigest()
        hashes.setdefault(digest, []).append(i)
    duplicates = [ids for ids in hashes.values() if len(ids) > 1]
    report = {'dataset': str(Path(cfg.dataset.path).resolve()),
              'stratification': 'site only' if cfg.dataset.stratified else 'random',
              'note': 'Exact row duplicates are not verified subject identifiers.', 'seeds': {}}
    for seed in args.seeds:
        cfg.seed = seed
        loaders = dataset_factory(cfg)
        splits = {name: np.array([int(row[3]) for row in loader.dataset])
                  for name, loader in zip(['train', 'validation', 'test'], loaders)}
        joined = np.concatenate(list(splits.values()))
        if len(joined) != len(labels) or len(np.unique(joined)) != len(labels):
            raise ValueError('Splits must retain every row exactly once')
        ownership = {int(i): name for name, ids in splits.items() for i in ids}
        report['seeds'][str(seed)] = {
            'splits': {name: describe(labels, sites, ids) for name, ids in splits.items()},
            'row_ids': {name: ids.tolist() for name, ids in splits.items()},
            'cross_split_exact_duplicates': [ids for ids in duplicates
                                            if len({ownership[i] for i in ids}) > 1]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(str(output.resolve()))
    for seed, result in report['seeds'].items():
        print(seed, {name: {'count': row['count'], 'positive_rate': row['positive_rate']}
                     for name, row in result['splits'].items()},
              'cross_split_duplicates=', result['cross_split_exact_duplicates'])


if __name__ == '__main__':
    main()
