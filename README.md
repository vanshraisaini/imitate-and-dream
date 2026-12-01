# Imitate and Dream

**Uncertainty-aware ranking for world-model-guided generative robot policies.**

A flow-matching policy trained on demonstrations proposes several candidate action chunks.
A cheap latent world model imagines each one and scores it, and its own uncertainty decides
how much to trust that score. Candidates are ranked over an ensemble of
latent dynamics models. The policy itself is never retrained.

Experiments use robosuite (Franka Panda) with robomimic image demonstrations on **Lift** and
**Square** (nut assembly).

## Architecture

![Architecture: the frozen policy proposes K action chunks, the encoder maps the observation to a latent z, an ensemble of latent dynamics models imagines each chunk, the progress head scores the imagined latents, and candidates are ranked by μ − λσ with a fallback to the default sample.](assets/architecture.svg)

| Component | What it is | Status |
|---|---|---|
| **Flow-matching policy** | A pretrained DINOv2 (configurable; a small from-scratch ViT per camera is the alternative) plus a proprio MLP condition an action transformer that predicts a chunk of 16 actions with flow matching. | Trained on Lift and Square |
| **Encoder** | Frozen DINOv2 patch tokens from both cameras plus a proprio token are fused by a transformer into one 256-D latent `z`. It is trained with an auxiliary privileged-state head and a progress head, on demonstrations and random-action data. | Trained on Square |
| **Progress head** | `g(z) ∈ [0, 1]`: task progress (`t / T` on demonstrations, 0 on random-action data). It scores imagined states. | Trained with the encoder |
| **Latent dynamics ensemble** | M residual MLPs that roll `z` forward under a candidate action chunk. Their disagreement is the uncertainty `σ`. Trained on cached latents of the frozen encoder. | Implemented, first runs on Square |
| **Ranking** | Sample K chunks, imagine each with every ensemble member, score with `μ − λσ`, and fall back to the default sample when `σ` exceeds a threshold. | Planned |

## Results so far

Rollouts of the trained flow-matching policy (agent view | wrist view).

| Lift | Square (nut assembly) |
|---|---|
| [![Lift rollout](assets/lift.gif)](assets/lift.gif) | [![Square rollout](assets/square_nut_assembly.gif)](assets/square_nut_assembly.gif) |

## Documentation

Read them in this order:

0. [Local setup](docs/00_local_setup.md): virtual environment, rendering, and preparing the demonstration datasets
1. [Train the flow-matching policy](docs/01_train_flow_policy.md): training, metrics, and evaluating in simulation
2. [Random-action data collection](docs/02_random_data_collection.md): collector usage and the HDF5 layout
3. [Random-data validation](docs/03_random_data_validation.md): simulator checks for the collected data
4. [Train the world-model encoder](docs/04_train_wm_encoder.md): data, losses, and which metrics to watch
5. [Train the latent dynamics ensemble](docs/05_train_dynamics.md): caching latents, multi-step training, and its metrics
6. [Latent decoder and dream videos](docs/06_train_decoder.md): decoding latents to images to inspect the world model
7. [Closed-loop ranking](docs/07_closed_loop_ranking.md): the full method end to end, and how to read its results

- [Datasets](datasets/README.md): where the datasets come from and how they are prepared

## Repository layout

```
models/
  imitation_policy/   flow-matching policy (vision encoder choice, action transformer)
  world_model/        latent encoder, fusion transformer, aux and progress heads, dynamics ensemble
  common/             shared parts (DINOv2 tokenizer, proprio encoder, random-shift augmentation)
scripts/
  datasets/           dataset classes and the random-action collector
  imitation_policy/   policy training, rollouts, pass@K oracle
  world_model/        encoder and dynamics training, latent caching, true-future ranking
docs/                 setup and training guides
nautilus/             cluster job for policy training
```
