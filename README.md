# Imitate and Dream

**Uncertainty-aware ranking for world-model-guided generative robot policies.**

A flow-matching policy trained on demonstrations proposes several candidate action chunks.
A cheap latent world model imagines each one and scores it, and its own uncertainty decides
how much to trust that score. Candidates are ranked over an ensemble of
latent dynamics models. The policy itself is never retrained.

Experiments use robosuite (Franka Panda) with robomimic image demonstrations on **Lift** and
**Square** (nut assembly).

## Architecture

![Architecture: the frozen policy proposes K action chunks, the encoder maps the observation to a latent z, an ensemble of latent dynamics models imagines each chunk, a value critic scores the imagined latents, and candidates are ranked by μ − λσ.](assets/architecture.svg)

| Component | What it is |
|---|---|
| **Flow-matching policy** | Frozen DINOv2 features from both cameras plus a proprio token condition an action transformer that predicts a chunk of 16 actions with flow matching. A small ViT per camera trained from scratch is the alternative backbone. |
| **Encoder** | Frozen DINOv2 patch tokens from both cameras plus a proprio token, fused by a transformer into one 256-D latent `z`. Trained with an auxiliary privileged-state head (nut and gripper pose) and a progress head, on demonstrations, random-action episodes and balanced successful/failed policy rollouts. |
| **Latent dynamics ensemble** | 5 residual MLPs that roll `z` forward 16 steps under a candidate chunk. Their disagreement is the uncertainty `σ`. Trained with a multi-step loss on cached latents of the frozen encoder. |
| **Value critic** | `V(z) ∈ [0, 1]`: discounted probability of success, trained with BCE on real and imagined latents. It scores where each imagined chunk ends up. |
| **Ranking** | Sample K = 8 chunks, imagine each with every ensemble member, execute the first 8 actions of the chunk with the best `μ − λσ`, and repeat. |

## Results

All results are on robosuite **Square** (nut assembly), from the same 100 start states × 3 runs
for every method, with identical policy noise, so methods differ only in which chunk they execute.
Brackets are 95% bootstrap confidence intervals.

### Closed-loop ranking

| | Success | Δ vs policy alone (paired) | ms / decision |
|---|---|---|---|
| Policy alone (K = 1) | 83.7% [80, 88] | – | 23.5 |
| Random of K = 8 | 80.0% [75, 84] | −3.7 [−10, +2] | 28.9 |
| Rank, WM + progress head | 90.3% [87, 94] | +6.7 [+2, +11] | 39.5 |
| **Rank, WM + value critic** | **93.7% [91, 96]** | **+10.0 [+6, +15]** | 45.5 |

![Closed-loop success of both policies with 95% confidence intervals](assets/results_success.png)

- Ranking removes about 60% of the DINOv2 policy's failures, runs in real time (45 ms per decision against a
  400 ms replanning interval), and also solves episodes faster (median 131 vs 143 steps).
- A random pick among the same 8 samples does not help: it saves 35 episodes but breaks 46. The ranker saves 40
  and breaks 10, so most of its value comes from rejecting bad samples.
- On the weaker ViT-from-scratch policy, ranking improves success from 53.0% to 66.3% (+13.3 [+7, +20]).
- Ablations: K = 16 performs the same as K = 8 (−0.7 [−4.3, +3.0]) at 1.6× the cost, and penalizing
  uncertainty (λ > 0) does not help significantly.

Same start state and policy noise. The policy alone holds the nut but never seats it and times out at 800 steps;
with ranking (progress head, λ = 1) the robot picks different chunks from the same samples and succeeds at step 172:

![Policy alone vs ranked rollout from the same start state](assets/closed_loop.gif)

### How much room is there? Oracle pass@K

![pass@K of the ViT and DINOv2 policies](assets/pass_at_k.png)

If any of K independent rollouts counts as a success, the DINOv2 policy reaches 100% at K = 10, so every start
state is solvable by some sample. The ViT policy saturates at 77% and never succeeds from 23 start states.

### World model

Decoding latents back to images (with a probe decoder that is not used for ranking) shows what the world model
imagines. Left: the real frame. Middle: the decoded real latent `z`, which is what the encoder keeps.
Right: the decoded imagined latent `ẑ`, re-grounded on the real latent every 16 steps, as at decision time:

![Real, decoded and dreamed frames of a held-out policy rollout](assets/dream.gif)

| Metric (held-out episodes) | Value |
|---|---|
| Nut position decoded from `z`: demonstrations / policy rollouts | 2.8 mm / 12.5 mm |
| Latent prediction error relative to "nothing moves", h = 1 / 4 / 8 / 16 | 0.88 / 0.65 / 0.53 / 0.40 |
| Same at h = 16: demonstrations / policy rollouts / random actions | 0.17 / 0.44 / 0.59 |
| Spearman(σ, actual error) on policy rollouts | 0.83 |
| Nut position from real vs imagined latents (h = 16) | 1.08 cm vs 1.47 cm |
| Decoder PSNR, agent / wrist view | 25.8 / 21.9 dB |

### Scoring: value critic vs progress head

![AUROC of the value critic and the progress head by time step](assets/critic_auroc.png)

How well each scorer separates states of eventually-successful from eventually-failed held-out rollouts
(AUROC). The value critic is better overall (0.940 vs 0.903 on imagined latents) and most of all in the first
50 steps (0.824 vs 0.745), when the grasp is decided. In closed loop it breaks half as many episodes as
the progress head (10 vs 20).

### Policy rollouts

The flow-matching policy on its own (agent view | wrist view).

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
  world_model/        encoder, dynamics, decoder and value-critic training, closed-loop ranking, videos
  report/             figures for the report and the README
docs/                 setup and training guides
assets/               README images
nautilus/             cluster job for policy training
```
