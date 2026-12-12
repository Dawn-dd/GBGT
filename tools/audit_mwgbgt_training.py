"""Audit original ABIDE inputs and MWGBGT gradients; not an accuracy benchmark."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from alter.dataset import dataset_factory
from alter.models import model_factory
from alter.components import optimizers_factory


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = OmegaConf.create({
        'device': 'cpu', 'seed': 0,
        'dataset': {'name': 'abide', 'path': 'alter/abide.npy', 'node_sz': 200,
                    'stratified': True, 'train_set': .7, 'val_set': .1,
                    'batch_size': 16, 'drop_last': False},
        'datasz': {'percentage': 1.}, 'training': {'epochs': 1},
        'model': {'name': 'MWGBGT'}, 'preprocess': {'continus': False},
    })
    loaders = dataset_factory(cfg)
    split_ids = [{int(row[3]) for row in loader.dataset} for loader in loaders]
    assert not any(split_ids[i] & split_ids[j] for i in range(3) for j in range(i))
    source = np.load(cfg.dataset.path, allow_pickle=True).item()
    duplicates = {}
    for i, ts in enumerate(source['timeseires']):
        key = hashlib.sha256(np.ascontiguousarray(ts).tobytes()).hexdigest()
        duplicates.setdefault(key, []).append(i)
    duplicates = [ids for ids in duplicates.values() if len(ids) > 1]
    names = ['train', 'validation', 'test']
    report = {'type': 'software_audit_not_accuracy_experiment',
              'split_counts': dict(zip(names, map(len, split_ids))),
              'split_row_ids_disjoint': True,
              'exact_duplicate_rows': [{'rows': ids, 'splits': [next(names[j] for j in range(3) if i in split_ids[j]) for i in ids]}
                                       for ids in duplicates]}
    model = model_factory(cfg)
    model.fit_training_data(loaders[0])
    optimizer = optimizers_factory(model, OmegaConf.load('alter/conf/optimizer/adam.yaml'))[0]
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert all(id(p) in optimized for p in model.parameters() if p.requires_grad)
    report['all_trainable_parameters_in_optimizer'] = True
    rows = [loaders[0].dataset[i] for i in range(8)]
    x, fc, y, ids = [torch.stack([row[k] for row in rows]) for k in range(4)]
    model.eval()
    with torch.no_grad():
        logits = model(x, fc, ids)[0]
        order = torch.tensor([7, 0, 5, 2, 6, 1, 4, 3])
        permuted = model(x[order], fc[order], ids[order])[0]
        individual = torch.cat([model(x[i:i+1], fc[i:i+1], ids[i:i+1])[0] for i in range(len(x))])
        torch.testing.assert_close(logits[order], permuted, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(logits, individual, rtol=1e-4, atol=1e-5)
        report['batch_vs_individual_max_error'] = float((logits-individual).abs().max())
        report['permutation_max_error'] = float((logits[order]-permuted).abs().max())
        report['logits_vary_across_records'] = bool(logits.std(0).max() > 0)
    model.train()
    logits, _, aux = model(x, fc, ids)
    ce = torch.nn.functional.cross_entropy(logits, y.float(), reduction='sum')
    dec = model.loss(aux)
    (ce+dec).backward()
    report['initial_ce_per_sample'] = float(ce.detach()/len(x))
    report['initial_ce_sum'] = float(ce.detach())
    report['initial_dec_mean'] = float(dec.detach())
    report['gradient_norms'] = {}
    for name, module in [('encoder', model.encoder), ('fusion', model.fusion), ('classifier', model.classifier)]:
        gradients = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        norm = sum(float(g.square().sum()) for g in gradients)**.5
        assert norm > 0
        report['gradient_norms'][name] = norm
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    report['parameters_without_gradient'] = missing
    old_weight = next(model.classifier.parameters()).detach().clone()
    # Factory starts at zero LR; the real trainer sets it through the scheduler.
    for group in optimizer.param_groups:
        group['lr'] = 1e-4
    optimizer.step()
    report['classifier_updated'] = not torch.equal(old_weight, next(model.classifier.parameters()))
    assert report['classifier_updated']
    path = Path('output/mwgbgt_audit/training_audit.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
