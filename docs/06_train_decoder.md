# Latent decoder and dream videos

`LatentDecoder` (`models/world_model/latent_decoder.py`) maps a world-model latent `z` back to
both camera images. It is a probe: it is trained after the fact on real latents of the frozen
encoder and changes nothing else. `scripts/world_model/dream_video.py` uses it to decode what the
dynamics ensemble imagines and renders it next to the recorded episode. This shows how good the
world model is in a form you can look at.

## What to expect

The encoder is trained only on the aux state and progress losses (see
[04_train_wm_encoder.md](04_train_wm_encoder.md)), so `z` keeps what those need: the nut, the gripper
and the arm pose. It drops textures and fine detail. Decoded frames are blurry but should place
the nut and gripper correctly. Something missing from the decoded frames is missing from `z`, so
the dynamics model cannot predict it either.

## Run

```bash
# 1. train the decoder on the same latent cache as the dynamics model
python -m scripts.world_model.train_decoder \
    --latents datasets/latents/square_wm_encoder_best.pt --epochs 30 --amp

# 2. render dreams of held-out episodes
python -m scripts.world_model.dream_video \
    --decoder checkpoints/world_model/decoder_best.pt \
    --dynamics checkpoints/world_model/dynamics_best.pt \
    --kinds policy demo random --episodes 2 --out-dir videos/dreams
```

The decoder, the dynamics model and the latent cache must all come from the same encoder.
`dream_video` checks this and refuses mismatched checkpoints. Re-train the decoder whenever the
encoder changes.

## Reading the videos

One column per camera (agent view, wrist), and three rows:

| Row | Content | Shows |
|---|---|---|
| real | recorded frames | ground truth |
| decoded | `Decoder(z_t)`, real latents | what `z` keeps (the best a dream can look) |
| dreamed | `Decoder(ẑ_t)`, ensemble mean | what the world model predicts |

- **real vs decoded** is information the encoder discards. The dynamics model is not to blame for it.
- **decoded vs dreamed** is the dynamics error. Look for the gripper lagging, the nut staying put
  when it should move, or the scene drifting late in a chunk.
- `--members` also decodes every ensemble member and switches to a side-by-side layout: one
  column each for real, decoded, the ensemble mean and members 0 to M-1, and one row per camera.
  Each dream column is labelled with its PSNR against the decoded frame, so you can see which
  member drifts and when. Where the members disagree, `σ` should be high. `--layout rows` keeps
  the stacked layout, and `--scale 2` keeps the wide video a manageable size.

The header shows the step, `h` (steps since the dream was last grounded on a real latent), `σ`,
and the PSNR of dreamed against decoded. A gold border on the dreamed row marks a grounding frame.

## Rollout modes

- `--reground N` (default: the dynamics horizon, 16): restart from the real latent every N steps,
  as at decision time when each policy chunk is scored from the current observation.
- `--reground 0`: one open-loop dream over the whole episode. This is a stress test well beyond
  the training horizon. Expect drift.
- `--start` and `--length` select a window. `--names demo_12 ...` picks specific episodes.

## Metrics

Each video gets a JSON file with per-step metrics. The script also prints the mean over all
rendered episodes, by steps since grounding:

- `recon/real`: PSNR of decoded against real, the decoder's ceiling.
- `dream/recon`: PSNR of dreamed against decoded. This is the number to watch: it isolates the
  dynamics model.
- `dream/real`: the end-to-end PSNR.
- `latent mse` and `sigma`: the same errors in latent space, as in `train_dynamics`.

## Training details

| Argument | Default | Meaning |
|---|---|---|
| `--latents` | `datasets/latents/square_latents.pt` | Output of `cache_latents` |
| `--stride` | 2 | Keep every stride-th frame. Images are kept in RAM (about 3 GB for Square at 2) |
| `--channels` | 256 256 128 64 32 | Coarsest to finest. Stages run 6, 11, 21, 42 and 84 px |
| `--loss` | `l1` | `l1`, `mse` or `l1_mse` |
| `--demo_frac` / `--policy_frac` | 0.34 / 0.33 | Share of each data kind in a batch |
| `--epochs` / `--batch_size` / `--lr` | 30 / 128 / 1e-3 | |
| `--out` | `checkpoints/world_model/decoder.pt` | Also writes `<out>_best.pt` (lowest val loss) |

Validation reports PSNR overall, per camera and per data kind, and logs real-vs-decoded image
grids to wandb.

The decoder is trained only on real latents, never imagined ones. Training on imagined latents
would teach it to cover up the dynamics model's mistakes.
