"""
Train a state-value critic V(z) ~ P(success from this state), discounted by the time to success,
on cached latents of the frozen world-model encoder, for ranking candidate chunks by the value
of the state the dynamics ensemble imagines they lead to.

Labels, per latent z_t of an episode with T actions (z_0 .. z_T):
    successful episode, success after action s:   gamma^(s + 1 - t)   (1 at the success state)
    demonstration (succeeds at its last action):  gamma^(T - t)
    failed policy rollout / random actions:       0

Unlike the progress labels (t / t_success, 0 for failures), early frames of successful and failed
rollouts get different targets, so the critic has a reason to learn what predicts failure.

Training: the encoder and the dynamics ensemble are frozen. Each batch is a window z_t .. z_{t+H}
with the recorded actions; the critic is trained with BCE on soft targets, on the real latents
and on the imagined z_hat_{t+1 .. t+H} of every ensemble member (what it scores at decision time).

Data:
    --latents         cache with demos and random-action episodes (policy episodes in it are skipped)
    --policy_latents  cache of policy rollouts (e.g. all raw DINOv2 rollouts)
Policy episodes are split by start seed: seeds the encoder held out stay held out here, seeds it
trained on stay in training, and seeds it never saw are split with --val_frac.

Example:
  python -m scripts.world_model.train_value \
      --latents datasets/latents/square_wm_encoder_best.pt \
      --policy_latents datasets/latents/square_policy_dinov2_raw_latents.pt \
      --dynamics checkpoints/world_model/dynamics_v2.pt
"""
import argparse
import math
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from scipy.stats import rankdata
from tqdm import tqdm

from models.world_model.latent_dynamics import load_dynamics_checkpoint
from models.world_model.progress_head import ProgressHead, _pearson, _rank
from scripts.datasets.encoder_wm_dataset import KIND_INDEX, kind_balanced_weights
from scripts.datasets.latent_sequence_dataset import LatentSequenceData

AUROC_BUCKETS = ((0, 50), (50, 100), (100, 200), (200, 400))


# ------------------------------------------------------------------ data
def value_labels(info, gamma):
    """(T + 1,) value targets for z_0 .. z_T of one episode."""
    T = info["length"]
    t = torch.arange(T + 1, dtype=torch.float64)
    if info["kind"] == "demo":
        s = T - 1
    elif info["success"] and info["success_step"] >= 0:
        s = info["success_step"]
    else:
        return torch.zeros(T + 1)
    return (gamma ** (s + 1 - t).clamp_min(0)).float()


def start_seeds(path, names):
    with h5py.File(path, "r") as f:
        return {n: int(f["data"][n].attrs["start_seed"]) for n in names}


def merge_caches(base, policy, gamma, val_frac, split_seed):
    """One cache dict (cache_latents format) with value labels in "progress"."""
    keep = [i for i, e in enumerate(base["episodes"]) if e["kind"] != "policy"]
    # seeds of the encoder's policy episodes (train / val) from the base cache
    enc_split = {}
    by_src = {}
    for e in base["episodes"]:
        if e["kind"] == "policy":
            by_src.setdefault(e["source"], []).append(e)
    for src, eps in by_src.items():
        seeds = start_seeds(src, [e["name"] for e in eps])
        for e in eps:
            enc_split[seeds[e["name"]]] = e["split"]

    rng = np.random.default_rng(split_seed)
    pol_eps = policy["episodes"]
    pol_seeds = {}
    for src in {e["source"] for e in pol_eps}:
        pol_seeds[src] = start_seeds(src, [e["name"] for e in pol_eps if e["source"] == src])

    parts = [(base, i) for i in keep] + [(policy, i) for i in range(len(pol_eps))]
    episodes, z, actions, labels, aux = [], [], [], [], []
    counts = {"enc_train": 0, "enc_val": 0, "new_train": 0, "new_val": 0}
    for cache, i in parts:
        e = dict(cache["episodes"][i])
        if cache is policy:
            seed = pol_seeds[e["source"]][e["name"]]
            e["start_seed"] = seed
            if seed in enc_split:
                e["split"] = enc_split[seed]
                counts[f"enc_{e['split']}"] += 1
            else:
                e["split"] = "val" if rng.random() < val_frac else "train"
                counts[f"new_{e['split']}"] += 1
        zo, ao = cache["z_offsets"], cache["a_offsets"]
        z.append(cache["z"][zo[i]:zo[i + 1]])
        actions.append(cache["actions"][ao[i]:ao[i + 1]])
        aux.append(cache["aux"][zo[i]:zo[i + 1]])
        labels.append(value_labels(e, gamma))
        episodes.append(e)
    lengths = torch.tensor([e["length"] for e in episodes])
    merged = {
        "encoder_ckpt": base["encoder_ckpt"], "episodes": episodes,
        "z": torch.cat(z), "actions": torch.cat(actions), "progress": torch.cat(labels), "aux": torch.cat(aux),
        "z_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths + 1, 0)]),
        "a_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, 0)]),
    }
    return merged, counts


def sample_weights(data, demo_frac, policy_frac):
    """Kind fractions as in train_dynamics, and inside policy windows half successes, half failures."""
    w = kind_balanced_weights(data.kind.cpu(), demo_frac, policy_frac)
    pol = (data.kind == KIND_INDEX["policy"]).cpu()
    succ = data.success.cpu()
    for mask in (pol & succ, pol & ~succ):
        if mask.any():
            w[mask] = w[pol].sum() / 2 / mask.sum()
    return w


# ------------------------------------------------------------------ metrics
def auroc(score, label):
    """P(score of a positive > score of a negative) + P(tie) / 2: Mann-Whitney on average ranks,
    so a head that gives many frames the same (saturated) score is not credited for tie order."""
    label = label.bool().cpu().numpy()
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if not n_pos or not n_neg:
        return float("nan")
    r = rankdata(score.double().cpu().numpy())   # 1-based, ties get their average rank
    return float((r[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def evaluate(head, dynamics, data, horizon, batch_size=2048):
    """
    On held-out windows:
      bce_real / bce_imag     loss on real z_t..z_{t+H} / imagined z_hat_{t+1..t+H}
      spearman_real           rank correlation of V(z_t) with its value label
      auroc_real_t{a}-{b}     policy windows starting at a <= t < b: does V(z_t) separate episodes
                              that succeed from ones that fail?  (the early warning ranking needs)
      auroc_imag_t{a}-{b}     the same for V(z_hat_{t+H}), ensemble mean: the score ranking uses
    """
    head.eval()
    v_real, v_imag, y_real, y_imag_lbl, bce_r, bce_i, t_start, succ, kind = ([] for _ in range(9))
    for i in range(0, len(data), batch_size):
        idx = torch.arange(i, min(i + batch_size, len(data)))
        b = data.get(idx)
        z_real = torch.cat([b["z"][:, None], b["z_future"]], dim=1)
        z_hat = dynamics.rollout(b["z"], b["z_prev"], b["actions"])             # (M, B, H, d)
        lr, li = head(z_real), head(z_hat)
        bce_r.append(F.binary_cross_entropy_with_logits(lr, b["progress"], reduction="none").mean(1))
        tgt = b["progress"][None, :, 1:].expand_as(li)
        bce_i.append(F.binary_cross_entropy_with_logits(li, tgt, reduction="none").mean((0, 2)))
        v_real.append(torch.sigmoid(lr[:, 0]))
        v_imag.append(torch.sigmoid(li[:, :, -1]).mean(0))
        y_real.append(b["progress"][:, 0])
        t_start.append(data.zi[idx.to(data.device)] - data.zi_episode_start[idx.to(data.device)])
        succ.append(b["success"])
        kind.append(b["kind"])
    v_real, v_imag, y_real = torch.cat(v_real), torch.cat(v_imag), torch.cat(y_real)
    t_start, succ, kind = torch.cat(t_start), torch.cat(succ), torch.cat(kind)
    m = {"val/bce_real": torch.cat(bce_r).mean().item(), "val/bce_imag": torch.cat(bce_i).mean().item(),
         "val/spearman_real": _pearson(_rank(v_real), _rank(y_real))}
    pol = kind == KIND_INDEX["policy"]
    m["val/auroc_real"] = auroc(v_real[pol], succ[pol])
    m["val/auroc_imag"] = auroc(v_imag[pol], succ[pol])
    for a, bnd in AUROC_BUCKETS:
        sel = pol & (t_start >= a) & (t_start < bnd)
        m[f"val/auroc_real_t{a}-{bnd}"] = auroc(v_real[sel], succ[sel])
        m[f"val/auroc_imag_t{a}-{bnd}"] = auroc(v_imag[sel], succ[sel])
    return m


def summary_line(m):
    buckets = " ".join(f"{m[f'val/auroc_imag_t{a}-{b}']:.3f}" for a, b in AUROC_BUCKETS)
    return (f"  bce real {m['val/bce_real']:.4f} imag {m['val/bce_imag']:.4f} | spearman {m['val/spearman_real']:.3f} | "
            f"policy success AUROC real {m['val/auroc_real']:.3f} imag {m['val/auroc_imag']:.3f} | "
            f"imag by t {[f'{a}-{b}' for a, b in AUROC_BUCKETS]}: {buckets}")


# ------------------------------------------------------------------ training
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", default="datasets/latents/square_wm_encoder_best.pt",
                    help="cache with demos and random episodes (its policy episodes are skipped)")
    ap.add_argument("--policy_latents", default="datasets/latents/square_policy_dinov2_raw_latents.pt")
    ap.add_argument("--dynamics", default="checkpoints/world_model/dynamics_v2.pt")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount per step to the success")
    ap.add_argument("--val_frac", type=float, default=0.15, help="for policy seeds the encoder never saw")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--imag_weight", type=float, default=1.0, help="weight of the loss on imagined latents")
    ap.add_argument("--demo_frac", type=float, default=0.2)
    ap.add_argument("--policy_frac", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps_per_epoch", type=int, default=None, help="default: train windows / batch size")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/world_model/value.pt")
    ap.add_argument("--wandb_project", default="world-model-value")
    ap.add_argument("--wandb_name", default=None)
    ap.add_argument("--wandb_mode", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def add_episode_starts(data, cache):
    """zi_episode_start: index of z_0 of each window's episode (for the window's time step t)."""
    by_info = {id(e): k for k, e in enumerate(cache["episodes"])}
    starts = torch.tensor([int(cache["z_offsets"][by_info[id(e)]]) for e in data.episodes], device=data.device)
    data.zi_episode_start = starts[data.ep]


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    base = torch.load(args.latents, map_location="cpu", weights_only=False)
    policy = torch.load(args.policy_latents, map_location="cpu", weights_only=False)
    dynamics, old_head, dyn_ckpt = load_dynamics_checkpoint(args.dynamics, device)
    for name, c in (("latents", base), ("policy_latents", policy)):
        if os.path.abspath(c["encoder_ckpt"]) != os.path.abspath(dyn_ckpt["encoder_ckpt"]):
            raise SystemExit(f"--{name} was encoded with {c['encoder_ckpt']}, "
                             f"but the dynamics model uses {dyn_ckpt['encoder_ckpt']}")
    dynamics.requires_grad_(False)
    H = dyn_ckpt["horizon"]

    cache, counts = merge_caches(base, policy, args.gamma, args.val_frac, args.split_seed)
    train = LatentSequenceData(cache, "train", H, device)
    val = LatentSequenceData(cache, "val", H, device)
    add_episode_starts(train, cache)
    add_episode_starts(val, cache)
    n_pol = lambda d, s: int(((d.kind == KIND_INDEX["policy"]) & (d.success == s)).sum())
    print(f"policy episodes by split source: {counts}")
    print(f"train: {len(train)} windows {train.kind_counts()} (policy success {n_pol(train, True)} / fail "
          f"{n_pol(train, False)}) | val: {len(val)} windows {val.kind_counts()} | H={H}, gamma={args.gamma}")

    # baseline: the dynamics checkpoint's progress head on the same metrics (scores, not BCE, matter)
    base_m = evaluate(old_head, dynamics, val, H)
    print("baseline (current progress head g):")
    print(summary_line(base_m))

    head = ProgressHead(train.latent_dim, args.hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    steps_per_epoch = args.steps_per_epoch or max(1, len(train) // args.batch_size)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / args.warmup_steps if s < args.warmup_steps
                                              else 0.5 * (1 + math.cos(math.pi * (s - args.warmup_steps)
                                                                       / max(1, total - args.warmup_steps))))
    weights = sample_weights(train, args.demo_frac, args.policy_frac)
    gen = torch.Generator().manual_seed(args.seed)

    run = wandb.init(project=args.wandb_project, name=args.wandb_name, mode=args.wandb_mode,
                     config={**vars(args), "horizon": H, "train_windows": len(train), "val_windows": len(val),
                             **{f"split_{k}": v for k, v in counts.items()}})
    run.summary.update({f"baseline/{k.split('/', 1)[1]}": v for k, v in base_m.items()})
    code = wandb.Artifact("wm-value-code", type="code")
    code.add_file(os.path.abspath(__file__), name=os.path.basename(__file__))
    run.log_artifact(code)

    root, ext = os.path.splitext(args.out)
    best_path, best, best_epoch, step = f"{root}_best{ext}", -1.0, None, 0

    def save(path, epoch, m):
        torch.save({"value_head": head.state_dict(), "latent_dim": train.latent_dim, "hidden_dim": args.hidden_dim,
                    "gamma": args.gamma, "dynamics_ckpt": os.path.abspath(args.dynamics),
                    "encoder_ckpt": dyn_ckpt["encoder_ckpt"], "horizon": H, "epoch": epoch, "metrics": m,
                    "baseline_metrics": base_m, "train_args": vars(args)}, path)

    for epoch in range(1, args.epochs + 1):
        head.train()
        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}")
        run_loss = 0.0
        for _ in pbar:
            b = train.get(torch.multinomial(weights, args.batch_size, replacement=True, generator=gen))
            with torch.no_grad():
                z_hat = dynamics.rollout(b["z"], b["z_prev"], b["actions"])          # (M, B, H, d)
            z_real = torch.cat([b["z"][:, None], b["z_future"]], dim=1)
            l_real = F.binary_cross_entropy_with_logits(head(z_real), b["progress"])
            tgt = b["progress"][None, :, 1:].expand(z_hat.shape[0], -1, -1)
            l_imag = F.binary_cross_entropy_with_logits(head(z_hat), tgt)
            loss = l_real + args.imag_weight * l_imag
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if step % args.log_every == 0:
                wandb.log({"train/loss": loss.item(), "train/bce_real": l_real.item(), "train/bce_imag": l_imag.item(),
                           "train/grad_norm": gn.item(), "train/lr": sched.get_last_lr()[0], "epoch": epoch}, step=step)
        m = evaluate(head, dynamics, val, H)
        print(f"epoch {epoch}/{args.epochs}  loss {run_loss / steps_per_epoch:.4f}")
        print(summary_line(m))
        wandb.log({**m, "train/epoch_loss": run_loss / steps_per_epoch, "epoch": epoch}, step=step)
        if m["val/auroc_imag"] > best:   # the score ranking uses: value of the imagined state
            best, best_epoch = m["val/auroc_imag"], epoch
            save(best_path, epoch, m)
            run.summary["best/val_auroc_imag"], run.summary["best/epoch"] = best, epoch
    save(args.out, args.epochs, m)
    print(f"saved {args.out} (best: {best_path}, epoch {best_epoch}, imagined AUROC {best:.3f}; "
          f"baseline g {base_m['val/auroc_imag']:.3f})")
    art = wandb.Artifact("wm-value-model", type="model", metadata={"best_epoch": best_epoch, "best_auroc_imag": best})
    art.add_file(args.out, name=os.path.basename(args.out))
    art.add_file(best_path, name=os.path.basename(best_path))
    run.log_artifact(art, aliases=["latest"])
    wandb.finish()


if __name__ == "__main__":
    main()
