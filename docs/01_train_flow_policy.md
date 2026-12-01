# Training the flow-matching policy

`scripts/imitation_policy/train_policy.py` trains `FlowMatchingPolicy`
(`models/imitation_policy/policy.py`) on robomimic image demonstrations. The policy maps
an observation to a chunk of 16 future actions.

## Prerequisites

- The environment from [00_local_setup.md](00_local_setup.md).
- An image dataset, e.g. `datasets/square_image_v15.hdf5` or `datasets/lift_image_v15.hdf5`
  (see [00_local_setup.md](00_local_setup.md) and `datasets/README.md`).

## Run

From the repository root:

```bash
python -m scripts.imitation_policy.train_policy \
    --dataset ./datasets/square_image_v15.hdf5 \
    --epochs 3000 --lr 1e-4 --warmup_steps 1000 --ema_decay 0.995 --save_every 1000
```

These are the settings used on the cluster (`nautilus/job.yaml`). The defaults
(`--dataset` is Lift, 100 epochs) are only meant for a quick run.

## What it does

- **Data:** `RoboMimicDataset` (`scripts/datasets/robomimic_dataset.py`). Each sample is
  the agent-view image, the wrist image, a 9-D proprio vector (eef pos, eef quat, gripper)
  and the next 16 actions. Chunks that run past the end of a demo are zero-padded and masked.
- **Model:** a vision encoder for the two cameras plus a proprio MLP. Their tokens condition a
  transformer that predicts the flow velocity for the action chunk. The vision encoder is set
  with `--vision_encoder`:
  - `dinov2` (default): one pretrained DINOv2 (`models/common/dinov2_encoder.py`) shared by both
    cameras, with a linear projection for each camera. DINOv2 is frozen unless
    `--finetune_dino` is passed, which trains it with its own learning rate `--dino_lr`.
  - `vit`: a separate small ViT for each camera, trained from scratch (the original setup).
- **Objective:** flow matching. With t = 0 as noise and t = 1 as data, the target velocity is
  `actions - noise`. Random-shift augmentation (±4 px) is applied during training.
- **Optimization:** AdamW, linear warmup then cosine decay, grad-norm clip 1.0. An EMA copy of
  the weights is updated every step.
- **Validation:** the last `--val_frac` (5%) of samples, which is roughly the last demos.
  It runs on the EMA weights.

## Main arguments

| Argument | Default | Meaning |
|---|---|---|
| `--dataset` | `./datasets/lift_image_v15.hdf5` | Demonstration HDF5 |
| `--epochs` | 100 | Passes over the training samples |
| `--batch_size` | 64 | |
| `--lr` / `--weight_decay` | 1e-4 / 1e-4 | AdamW |
| `--warmup_steps` | 500 | Linear LR warmup |
| `--ema_decay` | 0.995 | EMA of the weights, used for evaluation and rollouts |
| `--workers` | 0 | DataLoader workers (e.g. 4 to 8; each opens its own HDF5 handle) |
| `--val_frac` / `--eval_every` | 0.05 / 5 | Held-out fraction, eval frequency in epochs |
| `--save_every` | 10 | Checkpoint frequency in epochs |
| `--vision_encoder` | `dinov2` | `dinov2` (pretrained) or `vit` (from scratch) |
| `--dino_model` | `dinov2_vits14` | torch.hub DINOv2 variant |
| `--dino_image_size` | 84 | DINOv2 input size, a multiple of 14 (84 gives 6x6 = 36 tokens per camera) |
| `--finetune_dino` / `--dino_lr` | off / 1e-5 | Fine-tune DINOv2 instead of freezing it |
| `--out` | `checkpoints/imitation_policy/policy.pt` | Checkpoint path |
| `--wandb_mode` | `online` | `offline` or `disabled` to skip uploading |

## Outputs

- `--out`: the latest checkpoint, `{policy, ema, config, epoch}`. Load it with
  `FlowMatchingPolicy.from_checkpoint(path)`. Checkpoints saved before the DINOv2 option
  have no `vision_encoder` in their config and load as `vit`.
- `<out>_best.pt`: the best checkpoint by `val/action_mse`.
- wandb project `flow-matching-policy`: metrics, a code snapshot, and both checkpoints as a
  model artifact.

## Metrics

- `train/loss`: flow-matching loss on augmented training batches.
- `val/flow_loss`: the same loss on held-out data, without augmentation.
- `val/action_mse`: MSE between one sampled chunk (10 Euler steps) and the demo chunk.
  It is noisy because the policy is multimodal. Use it for trends, not as a success measure.
- `val/action_mse_dim{i}`: the same error for each action dimension.

Task success is only measured by rollouts.

## Evaluate in simulation

Both scripts are configured with constants at the top of the file (`CHECKPOINT_NAME`,
`DATASET_PATH`, `NUM_ROLLOUTS`, `EXECUTION_HORIZON`, ...):

```bash
python -m scripts.imitation_policy.test_policy                 # success rate over NUM_ROLLOUTS episodes
./scripts/imitation_policy/test_oracle_success.sh 4            # pass@K oracle, 4 workers
```

Rollouts use the EMA weights and run 8 of every 16 predicted actions before replanning.
