import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from alter.models.MWGBGT import MWGBGT
from alter.models.MWGBGT.windows import masked_pearson

torch.set_num_threads(2)


def model(**options):
    return MWGBGT(OmegaConf.create({'dataset': {'node_sz': 12, 'num_classes': 2},
                                   'model': {'dyn_min_granule_size': 2, **options}}))


def test_masked_correlations_keep_valid_values():
    x = torch.randn(1, 12, 40)
    x[:, 2] = 5
    corr, valid = masked_pearson(x)
    assert not valid[0, 2] and valid.sum() == 11
    assert not corr[:, 2].any() and not corr[:, :, 2].any()
    indices = valid[0]
    np.testing.assert_allclose(corr[0][indices][:, indices], np.corrcoef(x[0, indices]), atol=1e-6)


@pytest.mark.parametrize('fixed', [False, True])
def test_window_masks_attention_pooling_and_backward(fixed):
    torch.manual_seed(8)
    m = model(fixed_granules=fixed)
    x = torch.randn(2, 12, 40)
    x[:, 0] = 0
    x[:, 1, :20] = 4  # Invalid in first window only.
    records = m.prepare(x)
    assert len(records) == 2
    for r in records:
        assert not r[0]['valid_nodes'][0, 1]
        assert r[2]['valid_nodes'][0, 1]
        for w in r:
            torch.testing.assert_close(w['mask'].sum(1), w['valid_nodes'].float())
            assert not w['mask'][:, :, 0].any()
    m.scaler.fit(torch.cat([w['q'] for r in records for w in r]))
    out = m.forward_prepared(records)
    loss = torch.nn.functional.cross_entropy(out['logits'], torch.tensor([0, 1])) + out['pooling_loss']
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert m.fusion.q_map.weight.grad.abs().sum() > 0
    # Invalid constant values must not influence features or logits.
    m.eval()
    other = x.clone()
    other[:, 0] = 50
    other[:, 1, :20] = 4  # Don't change valid later-window signal values.
    with torch.no_grad():
        torch.testing.assert_close(m.forward_prepared(records)['logits'], m.forward_prepared(m.prepare(other))['logits'])
    # Invalid ROIs have exactly zero DEC assignments and cannot enter pooling.
    w = records[0][0]
    raw = m.encoder(w['ts'], w['corr'], corr_matrix=w['corr'], return_features=True,
                    supplied_granules=(w['mask'], w['sizes']), valid_nodes=w['valid_nodes'])
    assignments = [a for a in raw['assignments'] if a is not None]
    assert not assignments[0][:, ~w['valid_nodes'][0]].any()


@pytest.mark.parametrize('fusion', ['structure', 'mean', 'attention', 'max', 'concat'])
def test_empty_windows_keep_samples_without_fake_features(fusion):
    m = model(fusion=fusion)
    x = torch.randn(2, 12, 40)
    x[0] = 0
    x[1, :, :20] = 0
    records = m.prepare(x)
    m.scaler.fit(torch.cat([w['q'] for r in records for w in r]))
    out = m.forward_prepared(records)
    assert out['logits'].shape == (2, 2)
    assert torch.isfinite(out['logits']).all()
    assert not out['window_valid'][0].any()
    assert not out['window_valid'][1, 0]
    assert not out['window_features'][0].any()
    if out['weights'] is not None:
        assert not out['weights'][0].any()
        assert out['weights'][1, 0] == 0
        torch.testing.assert_close(out['weights'][1].sum(), torch.tensor(1.))
    out['logits'].sum().backward()


def test_error_mode_still_available():
    with pytest.raises(ValueError, match='Constant'):
        model(constant_roi_policy='error').prepare(torch.ones(1, 12, 40))


def test_training_statistics_skip_empty_windows_without_removing_samples():
    from torch.utils.data import TensorDataset, DataLoader
    m = model()
    x = torch.randn(3, 12, 40)
    x[0] = 0
    x[1, 0] = 3
    loader = DataLoader(TensorDataset(x, torch.zeros(3, 12, 12),
                                     torch.tensor([0, 1, 0]), torch.arange(3)),
                        batch_size=2, drop_last=True)
    m.fit_training_data(loader)
    records = m.prepare(x)
    qs = [w['q'] for r in records for w in r if w['valid_nodes'].any()]
    torch.testing.assert_close(m.scaler.mean, torch.cat(qs).mean(0))
    assert len(loader.dataset) == len(records) == 3
    assert m.forward_prepared(records)['logits'].shape == (3, 2)
