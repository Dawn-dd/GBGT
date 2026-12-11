"""Export existing QC cohorts to the original dataset loaders' NPY format."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    source_dir = ROOT / 'MW-GBGT/data/prepared_v1'
    output = ROOT / 'data/mwgbgt'
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in ('abide', 'ADHD', 'ADNI_Multiclass'):
        source = source_dir / (name + '.npz')
        target = output / (name + '.npy')
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite {target}')
        with np.load(source, allow_pickle=False) as prepared:
            series = prepared['timeseries'].astype(np.float32)
            labels = prepared['label']
            rows = prepared['source_row_index']
            groups = prepared['record_group_id']
            raw = np.load(ROOT / 'alter' / (name + '.npy'), allow_pickle=True).item()
            if not np.array_equal(np.asarray(raw['label']).reshape(-1)[rows], labels):
                raise ValueError(f'Source label mapping mismatch: {name}')
            site = np.asarray(raw.get('site', np.zeros(len(raw['label'])))).reshape(-1)[rows]
            del raw
            corr = np.stack([np.corrcoef(x) for x in series]).astype(np.float32)
            if not np.isfinite(corr).all():
                raise ValueError(f'Nonfinite correlation: {name}')
            # Keep all exported series in BNT format, including other GBGT baselines.
            np.save(target, {'timeseires': series, 'corr': corr, 'adj': corr,
                             'label': labels, 'site': site, 'source_row_index': rows,
                             'record_group_id': groups, 'atlas': str(prepared['atlas'])})
            report[name] = {'path': str(target), 'records': len(labels),
                            'shape': list(series.shape), 'layout': 'SNT',
                            'classes': {str(c): int((labels == c).sum()) for c in np.unique(labels)},
                            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                            'identity_basis': str(prepared['identity_basis']),
                            'site': 'original site retained; zeros only when original source has no site'}
            print(f'{name}: {len(labels)} records -> {target}', flush=True)
    (output / 'export_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
