# MWGBGT revised experiment plan

Keep the current corrected MWGBGT implementation as the baseline. The goal is
to identify whether fusion or window length limits generalization; no improvement
in accuracy or AUC is claimed before running these experiments.

## Fixed settings

Use original ABIDE records, original masking, original dataset and training
factories, batch size 16, drop_last=false, mixup=false, original model dimensions,
original dropout/weight decay, 200-epoch cosine horizon and validation-AUC early
stopping with patience 15. Do not combine the decay30 or compact configurations
with this comparison. Keep the loss-scale fix and reference batch size 16.
Use the same seeds across variants; each seed determines both split and model
randomness. Different seeds therefore measure split and optimization variation,
not just initialization variation. No subject-independent guarantee can be made
without verified subject identifiers; exact duplicates remain in the dataset.

## Stage 1: diagnosis

| Runner name | Model config | Change from baseline |
|---|---|---|
| baseline | mwgbgt | none |
| mean | mwgbgt_mean | arithmetic mean instead of learned window fusion |
| full | mwgbgt_full | encode the full sequence as a single graph |

The full-sequence control shares the MWGBGT backbone; it is not a reproduction
of the published GBGT method. With one window, fusion naturally reduces to that
window's representation. All samples remain included.

Run the three variants at seed 0:

```bash
python -m tools.run_mwgbgt_comparison --run
```

The runner uses the original ABIDE configuration without overriding `dataset.path`. For another path, pass
`--dataset /path/to/abide.npy`. Without `--run`, it only prints planned commands.
It launches jobs sequentially, sets WANDB_MODE=disabled, writes full training
logs to each job's console.log, and prints only the validation result when a job
finishes. It stops on failures instead of mixing incomplete results into a ranking.
Each invocation uses a new directory and does not overwrite previous results.

## Stage 2: confirm before modifying architecture

Do not conclude superiority from seed 0. If mean fusion looks promising, compare
it against the baseline on the same three seeds:

```bash
python -m tools.run_mwgbgt_comparison --variants baseline mean --seeds 0 1 2 --run
```

If full-sequence input looks promising, compare baseline, full and the longer
window configuration (ratio 0.7, otherwise unchanged):

```bash
python -m tools.run_mwgbgt_comparison --variants baseline full long_window --seeds 0 1 2 --run
```

Select which direction to pursue using paired validation AUCs and their spread.
Three seeds are a screening check, not a significance claim. If differences are
inconsistent, keep the simpler baseline and avoid declaring a winner. Do not
choose seeds or epochs based on test metrics. A simplified DEC encoder is a
later, separate experiment if neither fusion nor window length helps.

## Outputs and evaluation

The output directory contains manifest.json (commands and source revision),
validation_runs.csv (best validation epoch and checkpoint for each run), and
validation_summary.csv (mean and sample standard deviation; blank standard
deviation for a single seed). Checkpoint selection uses the first maximum of
validation AUC, matching the trainer. These summaries intentionally exclude test
metrics; original training logs still contain them.

ACC additionally depends on threshold. Any threshold tuning must use validation
predictions only, be frozen before testing, and be reported separately from the
default argmax rule. This plan does not implement threshold tuning and it cannot
improve AUC by changing a threshold.

The current test set has already been consulted repeatedly. Treat these runs as
development experiments; final performance claims require an untouched evaluation
set or an appropriate nested evaluation protocol. Do not relabel reused test
results as independent confirmation. Do not claim that avoiding 100% training
accuracy is itself evidence of improvement.
