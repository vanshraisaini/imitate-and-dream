# Training the latent dynamics ensemble

`scripts/world_model/train_dynamics.py` trains `LatentDynamicsEnsemble`
(`models/world_model/latent_dynamics.py`): M residual MLPs that roll the encoder's latent `z`
forward under an action chunk. The spread across members is the uncertainty `σ` used for
ranking (report Sec. 2.4 and 2.7).

The encoder stays frozen. Its latents are computed once and cached, so training runs on 256-D
vectors instead of images and takes about 40 s per epoch on a laptop RTX 5060.

## Prerequisites

- A trained encoder checkpoint from [04_train_wm_encoder.md](04_train_wm_encoder.md).
- The datasets that encoder was trained on (demonstrations, random-action data, policy rollouts).

## Run

```bash
# 1. encode every episode once (uses the train/val split stored in the encoder checkpoint)
python -m scripts.world_model.cache_latents \
    --encoder checkpoints/world_model_encoder/wm_encoder_best.pt \
    --out datasets/latents/square_wm_encoder_best.pt

# 2. train the ensemble
python -m scripts.world_model.train_dynamics \
    --latents datasets/latents/square_wm_encoder_best.pt --epochs 15

# 3. score candidates on imagined futures next to the true ones
python -m scripts.world_model.true_future_ranking --out-dir results/tfr_dynamics run \
    --encoder checkpoints/world_model_encoder/wm_encoder_best.pt \
    --dynamics checkpoints/world_model/dynamics_best.pt --num-seeds 20 --k 8
python -m scripts.world_model.true_future_ranking --out-dir results/tfr_dynamics analyze --lam 1.0
```

`cache_latents` accepts `--amp` (bf16) for speed. It changes latents by up to about 0.1 per
dimension, which adds a small noise floor to the targets. Leave it off for final runs.

The cache depends on the encoder. Re-run step 1 whenever the encoder changes. The dynamics
checkpoint records which encoder it was trained on, and `true_future_ranking` refuses to pair it
with a different one.

## What it does

- **Data:** `LatentSequenceData` (`scripts/datasets/latent_sequence_dataset.py`) cuts each
  episode into windows of `z_t`, `z_{t-1}`, the actions `a_t .. a_{t+H-1}`, and the real future
  `z_{t+1} .. z_{t+H}`. Windows never cross episode boundaries. Batches are balanced by
  `--demo_frac` and `--policy_frac`, with random-action windows making up the rest.
- **Model:** each member predicts `z_{t+1} = z_t + f(z_t, z_t - z_{t-1}, a_t)`. The output layer
  starts at zero, so an untrained model predicts "z does not change". Members share no
  parameters: each has its own linear layers and its own LayerNorm gain and bias
  (`EnsembleLayerNorm`). Checkpoints from before this change stored one LayerNorm shared by all
  members; `load_dynamics_checkpoint` copies it to every member, so they still load unchanged.
- **Multi-step loss (Eq. 3):** the model rolls out all H steps, feeding its own predictions back
  in, and the error is discounted by `--gamma` per step. Training on its own predictions is
  what keeps imagined latents close to real ones over the chunk.
- **Bootstrap:** each member weights episodes by its own Poisson(1) counts, so members see
  different resamples. `--no_bootstrap` turns this off.
- **Progress head on imagined latents (Eq. 4):** a copy of the encoder's progress head is trained
  on real latents and on the (detached) imagined ones, so it can read `z_hat` at decision time.
  `--lambda_prog 0` keeps the encoder's head unchanged.

## Main arguments

| Argument | Default | Meaning |
|---|---|---|
| `--latents` | `datasets/latents/square_latents.pt` | Output of `cache_latents` |
| `--horizon` | 16 | Rollout length H (the policy's chunk) |
| `--ensemble_size` | 5 | Members M |
| `--hidden_dim` / `--num_layers` | 512 / 3 | Per-member MLP |
| `--gamma` | 0.95 | Per-step discount of the rollout error |
| `--lambda_prog` | 1.0 | Progress-head loss weight (0 = keep the encoder's head) |
| `--demo_frac` / `--policy_frac` | 0.4 / 0.4 | Share of each data kind in a batch |
| `--epochs` / `--batch_size` / `--lr` | 50 / 256 / 3e-4 | 15 epochs is enough on Square: val loss is flat from epoch 6 and rises after ~20 |
| `--out` | `checkpoints/world_model/dynamics.pt` | Also writes `<out>_best.pt` (lowest val loss) |

## Metrics

All validation metrics use episodes the encoder never saw, and are computed on the ensemble mean
unless noted.

- `val/rel_mse_h{1,4,8,16}`: prediction error after h steps divided by the copy baseline
  (`z_hat = z_t`). Below 1 means the model predicts motion. The epoch-0 evaluation prints the
  baseline itself.
- `val_{demo,random,policy}/rel_mse_hH`: the same at step H for each data kind. Policy rollouts
  matter most, because ranking scores the policy's own samples.
- `val/calib_spearman`: rank correlation between the ensemble's `σ` and its actual error at
  step H. The ranking's fallback relies on `σ` meaning something, so this should be clearly
  positive.
- `val/g_mae_hH`, `val/g_pearson_hH`: the progress head on imagined vs real latents at step H.
- `val/aux_imag_*` vs `val/aux_real_*`: nut and gripper position decoded from imagined vs real
  latents (meters). The gap shows how much geometry is lost during imagination.

A 3-epoch run on Square gave `rel_mse_h16` 0.42, `calib_spearman` 0.72, and a nut-position error
from imagined latents of 1.46 cm, against 1.32 cm from real ones.

## Using the model

```python
from models.world_model.latent_dynamics import load_dynamics_checkpoint
from models.world_model.latent_encoder import load_encoder_checkpoint

dynamics, progress_head, ckpt = load_dynamics_checkpoint("checkpoints/world_model/dynamics_best.pt", "cuda")
encoder, _, _, _ = load_encoder_checkpoint(ckpt["encoder_ckpt"], "cuda")
z_hat = dynamics.rollout(z, z_prev, actions)      # (M, K, H, d) for K candidate chunks
g = progress_head.predict(z_hat)                  # (M, K, H)
```

## Encoder fine-tuning

The encoder stays frozen on purpose. Multi-step training and training the progress head on
imagined latents handle the mismatch between real and imagined latents. Training the encoder
through the prediction loss would add a collapse risk, because the easiest way to make `z`
predictable is to make it carry less information. Joint training (report Sec. 2.6: EMA target,
stop-gradient, aux loss) remains a later ablation.
