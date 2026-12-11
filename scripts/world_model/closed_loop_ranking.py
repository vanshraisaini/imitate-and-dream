"""
Closed-loop evaluation of the full method (report Algorithm 1): at EVERY replan, sample K chunks
from the frozen policy, imagine each with the latent dynamics ensemble, score the imagined latents
with the progress head, pick the best by mu - lambda * sigma (falling back to the policy's default
sample when sigma > tau), execute EXECUTION_HORIZON actions and repeat until success or the budget.

Unlike true_future_ranking.py (an offline diagnostic that ranks at a few decision points and
executes every candidate in the simulator), nothing here looks at the true future: this is what
deployment would do, and its success rate is the end-to-end number.

Methods, all run from the same start states with the same noise seeds:
    default        K = 1, the policy on its own (the baseline)
    rank_l<lam>    K candidates ranked by mu - lam * sigma   (one per value in --lams)
    random         K candidates, one picked uniformly at random (control: should match default)

Usage:
    python -m scripts.world_model.closed_loop_ranking run \
        --dynamics checkpoints/world_model/dynamics_v2.pt --seed-filter mixed --num-seeds 30 --runs 4
    python -m scripts.world_model.closed_loop_ranking analyze

Shard with --worker w --num-workers N (same seed split as true_future_ranking); `analyze` merges.
Finished (seed, run, method) episodes are skipped, so an interrupted run can be resumed.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from models.world_model.latent_dynamics import load_dynamics_checkpoint
from scripts.imitation_policy.test_oracle_success import (
    DEVICE,
    EXECUTION_HORIZON,
    NUM_EVAL_STEPS,
    check_reset_seeding,
    create_environment,
    load_model,
    reset_env,
)
from scripts.world_model.true_future_ranking import (
    POLICY_CKPT,
    imagined_progress,
    load_encoder,
    policy_chunk,
    sample_chunks,
    seed_torch,
    select_seeds,
    step_until,
)

OUT_DIR = "results/closed_loop_ranking"
BASE_SEED = 4242


# ------------------------------------------------------------------ the decision rule
def choose(g_imag, lam, tau=None, score="max"):
    """
    Report Eq. 7-8 and the fallback of Algorithm 1.

    g_imag: (K, M, H + 1) progress of the imagined latents, index 0 = the real current latent.
    score:  "max" credits progress anywhere in the chunk (Eq. 7), "final" the last step,
            "exec" the step after the executed part.
    Returns (index of the chunk to execute, info). Candidate 0 is the policy's default sample.
    """
    g = np.asarray(g_imag, dtype=np.float64)
    if score == "max":
        r = g[:, :, 1:].max(-1)
    elif score == "final":
        r = g[:, :, -1]
    elif score == "exec":
        r = g[:, :, EXECUTION_HORIZON]
    else:
        raise ValueError(f"unknown score {score!r}")
    mu, sigma = r.mean(1), r.std(1)                     # over ensemble members, (K,)
    s = mu - lam * sigma
    best = int(s.argmax())
    fallback = tau is not None and sigma[best] > tau
    return (0 if fallback else best), {
        "best": best, "fallback": bool(fallback), "sigma_best": float(sigma[best]),
        "score_spread": float(s.max() - s.min()),
    }


def load_value_head(path, dyn_ckpt, device):
    """The train_value.py critic, checked against the dynamics checkpoint it was trained with."""
    from models.world_model.progress_head import ProgressHead

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if os.path.abspath(ckpt["encoder_ckpt"]) != os.path.abspath(dyn_ckpt["encoder_ckpt"]):
        raise SystemExit(f"{path} was trained on latents of {ckpt['encoder_ckpt']}, "
                         f"but the dynamics model uses {dyn_ckpt['encoder_ckpt']}")
    head = ProgressHead(ckpt["latent_dim"], ckpt["hidden_dim"])
    head.load_state_dict(ckpt["value_head"])
    return head.to(device).eval()


# ------------------------------------------------------------------ episodes
def method_names(lams, random=False):
    return ["default"] + [f"rank_l{lam:g}" for lam in lams] + (["random"] if random else [])


def run_episode(env, policy, encoder, world_model, seed, run, method, args):
    obs = reset_env(env, seed)
    prev_obs = obs                                      # zero velocity at the first frame
    seed_torch(BASE_SEED + seed * 1000 + run)           # same noise stream for every method
    lam = float(method[len("rank_l"):]) if method.startswith("rank_l") else None
    pick_rng = np.random.default_rng(BASE_SEED + seed * 1000 + run)   # only used by "random"
    success, decisions = False, []
    for _ in range(NUM_EVAL_STEPS):
        if env.timestep >= args.max_steps:
            break
        t0 = time.perf_counter()
        if method == "default":
            chunk, info = policy_chunk(policy, obs), None
        elif method == "random":
            chunks = sample_chunks(policy, obs, args.k)
            k = int(pick_rng.integers(len(chunks)))
            chunk, info = chunks[k], {"best": k, "fallback": False}
        else:
            chunks = sample_chunks(policy, obs, args.k)
            g = imagined_progress(encoder, world_model, obs, prev_obs, chunks)   # (K, M, H + 1)
            k, info = choose(g, lam, args.tau, args.score)
            chunk = chunks[k]
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        decisions.append({"ms": round(ms, 1), **({} if info is None else {
            "pick": info["best"], "fb": info["fallback"],
            **({} if "sigma_best" not in info else {"sig": round(info["sigma_best"], 4),
                                                    "spread": round(info["score_spread"], 4)})})})

        obs_list, success = step_until(env, chunk[:EXECUTION_HORIZON], args.max_steps)
        if success or not obs_list:
            break
        prev_obs = obs_list[-2] if len(obs_list) > 1 else obs
        obs = obs_list[-1]
    return {"seed": seed, "run": run, "method": method, "k": 1 if method == "default" else args.k,
            "lam": lam, "tau": args.tau, "score": args.score, "success": bool(success),
            "env_steps": int(env.timestep), "decisions": decisions}


# ------------------------------------------------------------------ commands
def result_files(out_dir):
    return sorted(glob.glob(os.path.join(out_dir, "episodes_w*.jsonl")))


def load_episodes(out_dir):
    recs = {}
    for path in result_files(out_dir):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # truncated last line of an interrupted run
                    continue
                recs[(r["seed"], r["run"], r["method"])] = r
    return recs


def cmd_run(args):
    if not 0 <= args.worker < args.num_workers:
        raise SystemExit(f"--worker must be in [0, {args.num_workers - 1}]")
    os.makedirs(args.out_dir, exist_ok=True)
    seeds = select_seeds(args)
    methods = args.methods or method_names(args.lams, args.random)
    done = set(load_episodes(args.out_dir))
    todo = [(s, r, m) for s in seeds for r in range(args.runs) for m in methods if (s, r, m) not in done]
    print(f"[worker {args.worker}/{args.num_workers}] {len(seeds)} seeds x {args.runs} runs x {methods} "
          f"| K={args.k} score={args.score} tau={args.tau} | {len(todo)} episodes to run")

    policy = load_model(args.policy)
    dynamics, head, ckpt = load_dynamics_checkpoint(args.dynamics, DEVICE)
    encoder, _ = load_encoder(ckpt["encoder_ckpt"])   # the encoder the dynamics was trained on
    if args.value:
        head = load_value_head(args.value, ckpt, DEVICE)   # score with V(z_hat) instead of the progress head
    world_model = (dynamics, head)
    env = create_environment()
    out_path = os.path.join(args.out_dir, f"episodes_w{args.worker}.jsonl")
    try:
        check_reset_seeding(env)
        with open(out_path, "a") as f:
            for i, (seed, run, method) in enumerate(todo):
                t0 = time.time()
                rec = run_episode(env, policy, encoder, world_model, seed, run, method, args)
                rec["dynamics"] = os.path.abspath(args.dynamics)
                if args.value:
                    rec["value"] = os.path.abspath(args.value)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                ms = np.mean([d["ms"] for d in rec["decisions"]]) if rec["decisions"] else 0
                print(f"[w{args.worker}] {i + 1}/{len(todo)} seed {seed:3d} run {run} {method:<10} "
                      f"{'SUCCESS' if rec['success'] else 'fail   '} steps {rec['env_steps']:3d} "
                      f"| {ms:.0f} ms/decision | {time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()


def bootstrap_ci(vals, n=2000, seed=0):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), (n, len(vals)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def cmd_analyze(args):
    recs = list(load_episodes(args.out_dir).values())
    if not recs:
        raise SystemExit(f"no episodes in {args.out_dir}")
    methods = sorted({r["method"] for r in recs}, key=lambda m: (m != "default", m))
    # per seed, the success rate of each method (seeds are the unit of the paired comparison)
    per_seed = {}
    for r in recs:
        per_seed.setdefault(r["method"], {}).setdefault(r["seed"], []).append(r["success"])
    rate = {m: {s: np.mean(v) for s, v in d.items()} for m, d in per_seed.items()}

    print(f"{len(recs)} episodes, {len({r['seed'] for r in recs})} seeds\n")
    print(f"  {'method':<12} {'episodes':>8} {'success':>8} {'95% CI':>15} {'Δ vs default (paired)':>24} "
          f"{'ms/dec':>7} {'fallback':>9} {'picks #0':>9}")
    for m in methods:
        mr = [r for r in recs if r["method"] == m]
        succ = [r["success"] for r in mr]
        lo, hi = bootstrap_ci(succ)
        delta = "-"
        if m != "default" and "default" in rate:
            common = sorted(set(rate[m]) & set(rate["default"]))
            if common:
                d = [rate[m][s] - rate["default"][s] for s in common]
                dlo, dhi = bootstrap_ci(d)
                delta = f"{np.mean(d):+.3f} [{dlo:+.2f}, {dhi:+.2f}]"
        dec = [d for r in mr for d in r["decisions"]]
        ms = np.mean([d["ms"] for d in dec]) if dec else float("nan")
        ranked = [d for d in dec if "pick" in d]
        fb = f"{np.mean([d['fb'] for d in ranked]):.1%}" if ranked else "-"
        p0 = f"{np.mean([d['pick'] == 0 for d in ranked]):.1%}" if ranked else "-"
        print(f"  {m:<12} {len(mr):>8} {np.mean(succ):>8.3f} {f'[{lo:.2f}, {hi:.2f}]':>15} {delta:>24} "
              f"{ms:>7.1f} {fb:>9} {p0:>9}")
    print("\nΔ: mean over seeds of (method success rate - default success rate), bootstrap CI over seeds.")
    print("picks #0: how often the ranker chose the policy's own default sample (1/K = random).")

    ranked = [d for r in recs for d in r["decisions"] if "sig" in d]
    if ranked:
        sig = np.array([d["sig"] for d in ranked])
        print(f"\nσ of the chosen candidate: median {np.median(sig):.4f}, 75th pct {np.percentile(sig, 75):.4f}, "
              f"90th pct {np.percentile(sig, 90):.4f}  (pick --tau from these to fall back on the most uncertain)")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run")
    p.add_argument("--policy", default=POLICY_CKPT)
    p.add_argument("--dynamics", default="checkpoints/world_model/dynamics_v2.pt",
                   help="train_dynamics.py checkpoint; its encoder and progress head are used too")
    p.add_argument("--value", default=None,
                   help="train_value.py checkpoint: rank by the critic V(z_hat) instead of the progress head "
                        "(use with --score final or exec; it must come from the same --dynamics)")
    p.add_argument("--k", type=int, default=8, help="candidates per decision")
    p.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0], help="one ranking method per value")
    p.add_argument("--random", action="store_true", help="also run the random-pick control")
    p.add_argument("--methods", nargs="+", default=None,
                   help="run only these methods (e.g. random), overriding --lams/--random")
    p.add_argument("--tau", type=float, default=None, help="fall back to the default sample when σ > tau")
    p.add_argument("--score", choices=["max", "final", "exec"], default="max")
    p.add_argument("--num-seeds", type=int, default=30)
    p.add_argument("--runs", type=int, default=4, help="episodes per (seed, method)")
    p.add_argument("--seed-filter", choices=["all", "mixed", "not-perfect"], default="mixed",
                   help="restrict to start states by their pass@K success rate (mixed: 0 < rate < 1)")
    p.add_argument("--pass-at-k-dir", default="results/pass_at_k_iteration2")
    p.add_argument("--max-steps", type=int, default=NUM_EVAL_STEPS * EXECUTION_HORIZON)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("analyze")
    p.set_defaults(fn=cmd_analyze)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.fn(args)
