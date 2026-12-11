"""
Videos of closed-loop ranking episodes, chosen from a closed_loop_ranking.py results folder.

Every episode there is reproducible from (seed, run, method): the start state comes from the seed
and the policy noise from BASE_SEED + seed * 1000 + run, the same for every method. This script
re-runs chosen episodes with rendering on and writes one video per (seed, run):

    top row     the baseline method (default: the policy alone)
    bottom row  the ranking method (default: rank_l1)
    columns     agent view | wrist view

Two groups are written, each in its own folder under --out-dir:
    saved/          the baseline failed and the ranker succeeded
    ranker_fails/   the ranker failed (the baseline may or may not have)

The re-run outcome is compared with the recorded one and printed (and kept in the file name),
so a mismatch from GPU nondeterminism is visible instead of silently mislabelled.

python -m scripts.world_model.closed_loop_videos \
    --results-dir results/closed_loop_ranking_dinov2_wm_lam \
    --policy checkpoints/imitation_policy/dino_v2_fm_nut_assembly_policy.pt \
    --dynamics checkpoints/world_model/dynamics_v2.pt --num 5
"""
import argparse
import os
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.world_model.closed_loop_ranking import load_episodes, run_episode

CAMERAS = ("agentview", "robot0_eye_in_hand")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--dynamics", required=True)
    ap.add_argument("--method", default="rank_l1", help="ranking method to show (rank_l<lambda>)")
    ap.add_argument("--baseline", default="default")
    ap.add_argument("--num", type=int, default=5, help="videos per group")
    ap.add_argument("--groups", nargs="+", default=["saved", "ranker_fails"], choices=["saved", "ranker_fails"])
    ap.add_argument("--k", type=int, default=8, help="must match the results folder")
    ap.add_argument("--size", type=int, default=256, help="pixels per camera view")
    ap.add_argument("--fps", type=int, default=40, help="40 = 2x real time (control runs at 20 Hz)")
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--out-dir", default="videos/closed_loop")
    ap.add_argument("--seed", type=int, default=0, help="which cases are picked when there are more than --num")
    return ap.parse_args()


def pick_cases(recs, method, baseline, group, num, seed):
    """(seed, run) pairs for a group, at most one per start state first, then the rest."""
    pairs = sorted({(s, r) for (s, r, m) in recs if m == method and (s, r, baseline) in recs})
    if group == "saved":
        pairs = [p for p in pairs if not recs[(*p, baseline)]["success"] and recs[(*p, method)]["success"]]
    else:
        pairs = [p for p in pairs if not recs[(*p, method)]["success"]]
    rng = np.random.default_rng(seed)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    first, rest, seen = [], [], set()
    for p in pairs:
        (rest if p[0] in seen else first).append(p)
        seen.add(p[0])
    return (first + rest)[:num], len(pairs)


def label(img, text, color=(255, 255, 255), y=22, scale=0.6):
    for c, t in (((0, 0, 0), 4), (color, 1)):
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, t, cv2.LINE_AA)


def record(env, policy, encoder, world_model, seed, run, method, args):
    """Run one episode with rendering. Returns (frames, record)."""
    frames = []
    step = env.step

    def render():
        views = [env.sim.render(camera_name=c, width=args.size, height=args.size)[::-1] for c in CAMERAS]
        return np.ascontiguousarray(np.concatenate(views, axis=1))

    def step_and_render(action):
        out = step(action)
        frames.append(render())
        return out

    env.step = step_and_render          # instance attribute: only this episode is recorded
    try:
        run_args = SimpleNamespace(k=args.k, tau=None, score="max", max_steps=args.max_steps)
        rec = run_episode(env, policy, encoder, world_model, seed, run, method, run_args)
    finally:
        del env.step
    return frames, rec


def compose(rows, titles, outcomes):
    """Stack per-method frame lists as rows; the shorter one holds its last frame."""
    n = max(len(f) for f in rows)
    h, w = rows[0][0].shape[:2]
    for t in range(n):
        tiles = []
        for frames, title, ok in zip(rows, titles, outcomes):
            done = t >= len(frames) - 1
            img = frames[min(t, len(frames) - 1)].copy()
            label(img, f"{title}   step {min(t, len(frames) - 1) + 1}")
            if done:
                label(img, "SUCCESS" if ok else "FAIL (timeout)", (80, 255, 80) if ok else (80, 80, 255),
                      y=h - 14, scale=0.9)
            tiles.append(img)
        yield np.concatenate(tiles, axis=0)


def write_video(path, frames, fps):
    import imageio.v2 as imageio
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", quality=8,
                            macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def main():
    args = parse_args()
    recs = load_episodes(args.results_dir)
    if not any(m == args.method for (_, _, m) in recs):
        raise SystemExit(f"no {args.method} episodes in {args.results_dir}")

    import torch  # noqa: F401  (imported by the modules below; kept explicit for clarity)
    from models.world_model.latent_dynamics import load_dynamics_checkpoint
    from scripts.imitation_policy.test_oracle_success import DEVICE, check_reset_seeding, create_environment, load_model
    from scripts.world_model.true_future_ranking import load_encoder

    policy = load_model(args.policy)
    dynamics, head, ckpt = load_dynamics_checkpoint(args.dynamics, DEVICE)
    encoder, _ = load_encoder(ckpt["encoder_ckpt"])
    world_model = (dynamics, head)
    env = create_environment()
    try:
        check_reset_seeding(env)
        for group in args.groups:
            cases, total = pick_cases(recs, args.method, args.baseline, group, args.num, args.seed)
            out = os.path.join(args.out_dir, group)
            os.makedirs(out, exist_ok=True)
            print(f"\n{group}: {total} episodes in the results, rendering {len(cases)} -> {out}")
            for seed, run in cases:
                rows, outcomes, tags = [], [], []
                for m in (args.baseline, args.method):
                    frames, rec = record(env, policy, encoder, world_model, seed, run, m, args)
                    expected = recs[(seed, run, m)]["success"]
                    match = rec["success"] == expected
                    rows.append(frames)
                    outcomes.append(rec["success"])
                    tags.append(f"{m}-{'ok' if rec['success'] else 'fail'}{'' if match else '-MISMATCH'}")
                    print(f"  seed {seed:3d} run {run} {m:<8} {'SUCCESS' if rec['success'] else 'fail   '} "
                          f"steps {rec['env_steps']:3d}  (recorded: {'SUCCESS' if expected else 'fail'}"
                          f"{'' if match else ', MISMATCH'})", flush=True)
                path = os.path.join(out, f"seed{seed:03d}_run{run}_{'_'.join(tags)}.mp4")
                write_video(path, compose(rows, [args.baseline, args.method], outcomes), args.fps)
                print(f"  -> {path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
