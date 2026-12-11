"""Software check on all original ABIDE records, without deletion or deduplication.

Run from project root: python -m tools.verify_mwgbgt_raw
This is not a held-out classification experiment.
"""
import contextlib
import io
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf
from alter.dataset import dataset_factory
from alter.models import model_factory


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cfg = OmegaConf.create({
        'device': 'cpu', 'seed': 0, 'dataset': {
            'name': 'abide', 'path': 'alter/abide.npy', 'node_sz': 200,
            'stratified': True, 'train_set': .7, 'val_set': .1,
            'batch_size': 16, 'drop_last': True},
        'datasz': {'percentage': 1.}, 'training': {'epochs': 1},
        'model': {'name': 'MWGBGT', 'constant_roi_policy': 'mask'}})
    loaders = dataset_factory(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_factory(cfg)
    report = {'evidence_type': 'REAL_DATA_SOFTWARE_CHECK', 'splits': {},
              'records': 0, 'affected_records': 0, 'invalid_windows': 0, 'fully_invalid_records': 0}
    q_train, examples, targets = [], [], []
    for name, loader in zip(('train', 'validation', 'test'), loaders):
        report['splits'][name] = len(loader.dataset)
        for ts, fc, y, sid in loader.dataset:
            windows = model.prepare([ts])[0]
            affected = any(not w['valid_nodes'].all() for w in windows)
            n_invalid = sum(not bool(w['valid_nodes'].any()) for w in windows)
            report['records'] += 1
            report['affected_records'] += int(affected)
            report['invalid_windows'] += n_invalid
            report['fully_invalid_records'] += int(n_invalid == len(windows))
            if name == 'train':
                q_train.extend(w['q'] for w in windows)
                if affected and len(examples) < 2:
                    examples.append(ts)
                    targets.append(y)
        print('{}: {} records checked'.format(name, len(loader.dataset)), flush=True)
    model.scaler.fit(torch.cat(q_train))
    if not examples:
        examples = [loaders[0].dataset[0][0]]
        targets = [loaders[0].dataset[0][2]]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    with contextlib.redirect_stdout(io.StringIO()):
        out = model.forward_prepared(model.prepare(examples))
    loss = torch.nn.functional.cross_entropy(out['logits'], torch.stack(targets).float()) + out['pooling_loss']
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    report['masked_training_batch_size'] = len(examples)
    report['training_loss'] = float(loss.detach())
    report['finite'] = bool(torch.isfinite(loss))
    assert report['finite']
    output = Path('output/mwgbgt_masking')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'raw_abide.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
