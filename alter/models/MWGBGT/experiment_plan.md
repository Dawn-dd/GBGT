# Original MWGBGT evaluation

Retain the original model: three 50% windows, structure-aware fusion, DEC width
32, and the original classifier and learning-rate schedule. The unused named
mean/full/long-window/normalization/DEC16/short-schedule presets were removed.
Historical experiment logs and checkpoints are retained, but normalization
checkpoints require the historical code revision to reload.

## Run

```bash
WANDB_MODE=disabled python -m alter model=mwgbgt dataset=ABIDE_grouped seed=0 preprocess.continus=false dataset.drop_last=false
```

For multiple seeds with final validation summaries only:

```bash
python -m tools.run_mwgbgt_comparison --seeds 0 1 2 --group-exact-duplicates --run
```

The runner retains its old filename for compatibility; only baseline is supported.
It uses the existing ABIDE path configuration without overriding dataset.path.
Explicit --dataset remains optional. Without --run it only previews commands.

## Retained corrections

CPU graph preparation, preprocessing caching, batched encoding, constant-ROI
masking, batch-consistent loss weights, correct loss reporting, actual scheduler
step counts, and validation-AUC early stopping remain enabled.
ABIDE_grouped keeps exact duplicate time series in one split, retaining every
record. Local ABIDE has 1009 rows; split sizes can change slightly. This does
not establish subject independence without verified subject identifiers.
Audit the configured dataset with:

```bash
python -m tools.audit_mwgbgt_splits --group-exact-duplicates
```

Select checkpoints using validation AUC and report all seeds, including poor
runs. Summaries report validation mean and sample standard deviation; complete
logs retain test metrics. Historical test sets have been repeatedly inspected,
so these remain development results, not independent confirmation. Restoring
the original model does not itself solve generalization.
