# GBGT

## Abstract

---

## Dependencies

- python=3.9
- cudatoolkit=11.3
- torchvision=0.13.1
- pytorch=1.12.1
- torchaudio=0.12.1
- wandb=0.13.1
- scikit-learn=1.1.1
- pandas=1.4.3
- hydra-core=1.2.0

## Installation

```bash
conda create --name alter python=3.9
conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch
conda install -c conda-forge wandb
```

## Usage

Run the following commands to train common model variants.

```bash
python -m alter model=lrbgt dataset=ABIDE
python -m alter model=cwnt dataset=ABIDE_complex
python -m alter model=gbgt dataset=ABIDE
python -m alter model=gbgt_abide_granular dataset=ABIDE

WANDB_MODE=disabled python -m alter model=gbgt_no_granule dataset=ABIDE
WANDB_MODE=disabled python -m alter model=gbgt_static_granule dataset=ABIDE
WANDB_MODE=disabled python -m alter model=gbgt_hypergranular_readout dataset=ABIDE
```

Useful environment flags:

```bash
export WANDB_MODE=disabled
export WANDB_MODE=run
export HYDRA_FULL_ERROR=1
```

## GBGT Hypergranular Readout

The `gbgt_hypergranular_readout` configuration enables the first-stage
granule-level disease-token readout without changing the main GBGT encoder,
data loader, or training flow.

Key settings:

- `pooling: [false, false]`
- `pooling_strategy: disease_token`
- `use_cross_attention: true`
- `use_lim_dual_attention: true`
- `use_granular: true`
- `use_granule_reg: true`
- `intra_loss_weight: 0.01`
- `inter_loss_weight: 0.01`

This readout first aggregates node features into granule tokens, then uses a
learnable disease token as the query for cross-attention over non-empty
granules. Empty granules are masked out before attention.

## Dynamic Granule Experiments

Use the dynamic configurations below for experiments that should not read a
pre-generated `ABIDE_granules.npy` file. These configs set
`use_dynamic_granules: true`, clear `granule_cache_path`, and use
`CachedDynamicGranuleConstructor` so granules are generated dynamically and
cached within the current training process.

```bash
WANDB_MODE=disabled python -m alter model=gbgt_dynamic dataset=ABIDE seed=0
WANDB_MODE=disabled python -m alter model=gbgt_granule_aware_pooling_dynamic dataset=ABIDE seed=0
WANDB_MODE=disabled python -m alter model=gbgt_hypergranular_dynamic dataset=ABIDE seed=0
```

When dynamic mode starts, the model should print
`Dynamic granule construction enabled`. It should not print
`Loading precomputed granules from: ABIDE_granules.npy`.
