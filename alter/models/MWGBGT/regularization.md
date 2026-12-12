# Compact regularization experiment

Keep the same data, split, seed, window construction, and fusion as the previous
run. This is a capacity/regularization experiment, not a demonstrated accuracy gain.

```bash
WANDB_MODE=disabled python -m alter \
  model=mwgbgt dataset=ABIDE dataset.path=alter/abide.npy \
  seed=0 preprocess.continus=false dataset.drop_last=false \
  model.progress_every=0 \
  +model.dec_hidden_size=8 +model.classifier_hidden_size=64 \
  +model.classifier_dropout=0.5 \
  +model.head_dropout=0.5 +model.lim_dropout=0.2 \
  optimizer.0.weight_decay=0.001 training.label_smoothing=0.05
```

For ABIDE (200 ROIs, two classes), this reduces trainable and frozen parameters
combined from 4,632,515 to 2,603,795. The DEC encoder bottleneck changes from 32 to
8; classifier hidden width changes from 256 to 64. Explicit dropout is applied
after both classifier hidden activations. Existing `head_dropout` affects feature
reduction/readout but does not add dropout to the default classifier.

All new settings are opt-in; old architecture defaults remain unchanged. Start a
fresh run: compact weights have different shapes from original checkpoints.
Sample retention and original training/dataset interfaces remain unchanged.
Select checkpoints/settings by validation AUC, not test metrics. Current MWGBGT
defaults stop after 15 epochs without improvement (`model.early_stopping_patience`).
Compare the best validation AUC with the previous run;
epochs 13–18 alone do not establish whether the previous run improved overall.
