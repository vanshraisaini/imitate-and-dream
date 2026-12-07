# Closed-loop ranking (the full method)

`scripts/world_model/closed_loop_ranking.py` runs Algorithm 1 of the report end to end, as it
would run at deployment. At every replan:

1. sample K action chunks from the frozen flow policy (candidate 0 is the policy's default sample),
2. encode the current observation (and the previous one, for velocity) with the frozen encoder,
3. roll every chunk 16 steps through the M-member latent dynamics ensemble,
4. score each member's imagined trajectory with the progress head, `r = max_h g(ẑ_{t+h})`,
5. pick `argmax μ − λσ` over candidates, or the default sample when the winner's `σ > τ`,
6. execute the first 8 actions and repeat until success or the 800-step budget.

Nothing looks at the true future, so its success rate is the end-to-end result. This differs from
`true_future_ranking.py`, an offline diagnostic that ranks at a few decision points and executes
every candidate in the simulator to find out which one was actually best.

## Run

```bash
python -m scripts.world_model.closed_loop_ranking run \
    --dynamics checkpoints/world_model/dynamics_v2.pt --seed-filter mixed --num-seeds 40 --runs 4
python -m scripts.world_model.closed_loop_ranking analyze
```

The dynamics checkpoint names its encoder, so only one model path is needed. The progress head
used for scoring is the one stored in the dynamics checkpoint (fine-tuned on imagined latents).

Or shard over workers and analyze in one go with the wrapper (everything after `--` goes to `run`;
logs land in `OUT_DIR/log_w*.txt`):

```bash
./scripts/world_model/closed_loop_ranking.sh results/closed_loop_ranking_dinov2_mixed 3 -- \
    --policy checkpoints/imitation_policy/dino_v2_fm_nut_assembly_policy.pt \
    --seed-filter mixed --pass-at-k-dir results/pass_at_k_dinov2 --num-seeds 100 --runs 4 --lams 0 --random
```

With `--seed-filter mixed`, point `--pass-at-k-dir` at the pass@K results of the same policy.

Shard across processes with `--worker w --num-workers N`. Each worker needs about 1.4 GB of GPU (2.6 GB with the DINOv2 policy)
memory; 3 workers either way fit on an 8 GB laptop GPU. Finished episodes are skipped, so an interrupted
run resumes where it stopped.

## Methods

Every method runs from the same start states, with the same noise seed per (seed, run):

| Method | What it does |
|---|---|
| `default` | K = 1: the policy on its own, the baseline |
| `rank_l<λ>` | K candidates ranked by `μ − λσ`, one method per value in `--lams` (default 0 and 1) |

`--tau` adds the fallback to every ranking method. `--score final|exec` scores the last step, or
the step after the executed part, instead of the best step in the chunk.

`--seed-filter mixed` (the default) keeps only start states where the pass@K run sometimes
succeeded and sometimes failed. Ranking can't change the result where the policy always succeeds
or always fails, so these are the states that matter.

## Reading `analyze`

- `success` with a bootstrap CI over episodes.
- `Δ vs default (paired)`: per start state, the method's success rate minus the default's,
  averaged, with a CI over start states. This is the number that says whether ranking helps.
- `ms/dec`: wall-clock time per decision, including sampling and imagination.
- `fallback`: how often `σ > τ` sent the decision back to the default sample.
- `picks #0`: how often the ranker chose the default sample anyway. 1/K means its choice is
  unrelated to the default.
- The `σ` percentiles of chosen candidates, to set `--tau`. For example, the 90th percentile
  falls back on the 10% most uncertain decisions.
