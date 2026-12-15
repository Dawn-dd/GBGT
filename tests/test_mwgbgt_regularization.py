import torch
from omegaconf import OmegaConf
from alter.models.MWGBGT import MWGBGT


def test_shared_settings_match_dynamic_gbgt():
    from hydra import compose, initialize_config_dir
    from pathlib import Path
    from alter.models.MWGBGT.model import make_config

    with initialize_config_dir(version_base=None, config_dir=str(Path('alter/conf').resolve())):
        reference = compose(config_name='config', overrides=['model=gbgt_hypergranular_dynamic'])
        current = compose(config_name='config', overrides=['model=mwgbgt'])
    assert current.optimizer == reference.optimizer
    assert current.training == reference.training
    model = OmegaConf.merge(make_config(200, 2), current).model
    for key in ('dyn_method', 'dyn_homogeneity_threshold', 'dyn_max_split_depth',
                'dyn_min_granule_size', 'dyn_corr_threshold', 'dyn_use_timeseries',
                'max_granules', 'granular_walk_length', 'pooling', 'pooling_output_dim',
                'lim_dropout', 'head_dropout', 'dim_reduction_dim', 'orthogonal',
                'freeze_center', 'project_assignment', 'use_lim_dual_attention',
                'use_cross_attention'):
        assert model[key] == reference.model[key], key


def test_compact_model_retains_masked_samples_and_has_finite_gradients():
    def build(**options):
        return MWGBGT(OmegaConf.create({
            'dataset': {'node_sz': 12, 'num_classes': 2},
            'model': {'dyn_min_granule_size': 2, 'cpu_threads': 2, **options},
        }))

    torch.manual_seed(17)
    original = build()
    model = build(dec_hidden_size=8, classifier_hidden_size=64,
                  classifier_dropout=0.5)
    assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in original.parameters())
    x = torch.randn(3, 12, 40)
    x[0, 0] = 0
    x[2] = 0
    records = model.prepare(x)
    model.scaler.fit(torch.cat([w['q'] for r in records for w in r]))
    model.train()
    output = model.forward_prepared(records)
    assert output['logits'].shape == (3, 2)
    loss = torch.nn.functional.cross_entropy(output['logits'], torch.tensor([0, 1, 0]))
    (loss + output['pooling_loss']).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    features = torch.randn(32, model.feature_dimension)
    assert not torch.equal(model.classifier(features), model.classifier(features))
    model.eval()
    torch.testing.assert_close(model.classifier(features), model.classifier(features))
