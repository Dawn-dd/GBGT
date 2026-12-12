# Training audit (2026-12-12)

Update after this audit: MWGBGT now uses a fixed reference batch size of 16.
The reported objective is CE_mean + dec_loss_weight / 16 * DEC_mean, and backward
uses 16 times that objective. Full reference batches retain the original objective;
short batches no longer alter the CE/DEC balance. Other models retain their original
loss contracts. The nonstratified split now also respects cfg.seed.
The audit below describes the preceding revision.

Confirmed defect: the original trainer used summed cross entropy, then treated
that batch sum as a per-sample mean when updating its weighted loss meter.
The displayed loss depended on batch size and weighted short final batches
incorrectly. Reporting now divides the summed objective by batch size before
updating the meter. The backward objective remains unchanged. Training loss
includes DEC; evaluation loss is classification only, as before. LR is printed
in scientific notation so small nonzero rates do not appear as 0.0000.

This reporting fix cannot change predictions or cure overfitting. Previous
accuracy/AUC values are not invalidated by the reporting defect. Classification
uses summed CE while MWGBGT DEC uses a record/window mean; their relative scale
depends on training batch size. This is retained for compatibility, not silently
changed during diagnosis.

Verification:

```bash
python -m pytest tests/test_training_loss_reporting.py tests/test_mwgbgt_models.py tests/test_mwgbgt_performance.py tests/test_mwgbgt_masking.py tests/test_mwgbgt_regularization.py -q -p no:cacheprovider
python -m tools.audit_mwgbgt_training
```

24 tests passed on local CPU. The audit used original ABIDE, original model
capacity, seed 0, original dataset/optimizer factories, and no deleted records:

- Train/validation/test: 706/100/203, disjoint row IDs.
- Exact duplicate rows 261 and 500 both belong to training at this seed.
  Disjoint row IDs and exact-content checks do not establish unique subjects;
  verified subject identifiers are unavailable in this audit.
- All trainable parameters are included in the optimizer.
- On eight training records, batched vs individual evaluation max error was
  2.98e-8; reordering records changed corresponding outputs by 0.
- Encoder, fusion and classifier gradients were finite and nonzero. No trainable
  parameter had a missing gradient; an optimizer step changed classifier weights.
- Initial CE per sample 0.70013046; summed CE 5.60104370; mean DEC 0.00037363.

These are software checks, not held-out performance evidence. They do not exclude
all defects or prove that the architecture generalizes. The Linux server, CUDA
execution and saved trained checkpoints were not available for this local audit.
Do not claim that correcting loss reporting will improve AUC.
