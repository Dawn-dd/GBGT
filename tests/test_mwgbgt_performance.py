import torch
import pytest
from omegaconf import OmegaConf
from alter.models.MWGBGT import MWGBGT


def build(**options):
    return MWGBGT(OmegaConf.create({'dataset': {'node_sz': 12, 'num_classes': 2},
                                   'model': {'dyn_min_granule_size': 2, 'cpu_threads': 2, **options}}))


@pytest.mark.parametrize('normalize', [False, True])
def test_batched_matches_sequential_outputs_losses_and_gradients(normalize):
    torch.manual_seed(23)
    model = build(window_layer_norm=normalize).eval()  # Disable dropout for equivalence.
    x = torch.randn(5, 12, 40)
    x[:2, 0] = 0  # Same masked pattern must support batching too.
    x[2, 2] = 1   # A different pattern goes into another compatible group.
    x[4] = 0      # Keep fully empty records.
    records = model.prepare(x)
    model.scaler.fit(torch.cat([w['q'] for r in records for w in r]))
    slow = model.forward_prepared_sequential(records)
    (slow['logits'].square().mean()+slow['pooling_loss']).backward()
    gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    fast = model.forward_prepared(records)
    assert torch.count_nonzero(fast['window_features'][4]) == 0
    assert torch.count_nonzero(fast['weights'][4]) == 0
    for key in ('logits', 'window_features', 'weights', 'pooling_loss'):
        torch.testing.assert_close(fast[key], slow[key], rtol=1e-4, atol=1e-5)
    (fast['logits'].square().mean()+fast['pooling_loss']).backward()
    for n, p in model.named_parameters():
        if n in gradients:
            torch.testing.assert_close(p.grad, gradients[n], rtol=2e-3, atol=2e-5)


def test_cache_reuses_preprocessing_only_for_identical_contents(monkeypatch):
    model = build(cache_records=2)
    original = model.prepare
    calls = []
    def counted(series):
        calls.append(1)
        return original(series)
    monkeypatch.setattr(model, 'prepare', counted)
    x = torch.randn(1, 12, 40)
    first = model.prepare_cached(x)
    second = model.prepare_cached(x.clone())
    assert len(calls) == 1
    assert first[0] is second[0]
    changed = x.clone()
    changed[:, 0, :10] += 2
    third = model.prepare_cached(changed)
    assert len(calls) == 2
    assert not torch.allclose(first[0][0]['corr'], third[0][0]['corr'])
    model.prepare_cached(x, allow_cache=False)
    assert len(calls) == 3
    model.prepare_cached(torch.randn_like(x))
    assert len(model._prepared_cache) == 2
    assert all(v.device.type == 'cpu' for r in model._prepared_cache.values()
               for w in r for v in w.values() if torch.is_tensor(v))
    assert not any('cache' in k for k in model.state_dict())
