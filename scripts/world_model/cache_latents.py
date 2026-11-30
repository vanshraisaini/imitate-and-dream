"""
Encode every episode once with the frozen world-model encoder and save the latents, so the
dynamics ensemble trains on vectors instead of running DINOv2 on every frame of every window.

For an episode with T actions, T + 1 latents are stored: z_0 .. z_{T-1} from obs and z_T from
the last next_obs. Progress labels and aux targets are stored per latent too.

The train/val split is taken from the encoder checkpoint, so validation episodes are ones the
encoder never saw. Sources that are not in the checkpoint's split are split with --val_frac.

Example:
  python -m scripts.world_model.cache_latents \
      --encoder checkpoints/world_model_encoder/wm_encoder_best.pt \
      --out datasets/latents/square_wm_encoder_best.pt --amp
"""
import argparse
import os

import h5py
import numpy as np
import torch
from tqdm import tqdm

from models.world_model.aux_head import build_aux_targets
from models.world_model.latent_encoder import load_encoder_checkpoint
from models.world_model.progress_head import progress_labels
from scripts.datasets.encoder_wm_dataset import (
    AGENT_KEY,
    PROPRIO_KEYS,
    WRIST_KEY,
    Source,
    _episode_outcome,
    split_episodes,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="checkpoints/world_model_encoder/wm_encoder_best.pt")
    ap.add_argument("--out", default="datasets/latents/square_latents.pt")
    ap.add_argument("--demo_datasets", nargs="*", default=None,
                    help="override the sources stored in the encoder checkpoint")
    ap.add_argument("--random_datasets", nargs="*", default=None)
    ap.add_argument("--policy_datasets", nargs="*", default=None)
    ap.add_argument("--val_frac", type=float, default=0.15,
                    help="held-out fraction for sources that are not in the checkpoint's split")
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=512, help="frames per encoder forward pass")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA only)")
    return ap.parse_args()


def select_sources(args, split):
    """Sources and {path: 'train'/'val'} per episode name."""
    overrides = (args.demo_datasets, args.random_datasets, args.policy_datasets)
    if any(o is not None for o in overrides):
        sources = ([Source(p, "demo") for p in args.demo_datasets or []]
                   + [Source(p, "random") for p in args.random_datasets or []]
                   + [Source(p, "policy") for p in args.policy_datasets or []])
    else:
        sources = [Source(s["path"], s["kind"]) for s in split["sources"]]

    new = [s for s in sources if s.path not in split["train"]]
    fresh_train, fresh_val = split_episodes(new, args.val_frac, args.split_seed) if new else ({}, {})
    train = {**split["train"], **fresh_train}
    val = {**split["val"], **fresh_val}
    return sources, train, val


def episode_arrays(group):
    """Images (T + 1, 3, H, W) uint8 for both cameras, proprio (T + 1, P), plus raw state for aux."""
    obs, nxt = group["obs"], group["next_obs"]

    def frames(key):
        return np.concatenate([obs[key][:], nxt[key][-1:]], axis=0)

    def proprio():
        parts = [np.asarray(frames(k), dtype=np.float32).reshape(len(obs[AGENT_KEY]) + 1, -1)
                 for k in PROPRIO_KEYS]
        return np.concatenate(parts, axis=1)

    return {
        "agent": frames(AGENT_KEY).transpose(0, 3, 1, 2),
        "wrist": frames(WRIST_KEY).transpose(0, 3, 1, 2),
        "proprio": proprio(),
        "aux": build_aux_targets(frames("object"), frames("robot0_eef_pos"), frames("robot0_eef_quat")),
    }


@torch.no_grad()
def encode_episode(encoder, arrays, device, batch_size, amp):
    zs = []
    n = len(arrays["proprio"])
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        obs = {
            "agent_image": torch.from_numpy(np.ascontiguousarray(arrays["agent"][sl])).to(device).float() / 255.0,
            "wrist_image": torch.from_numpy(np.ascontiguousarray(arrays["wrist"][sl])).to(device).float() / 255.0,
            "proprio": torch.from_numpy(arrays["proprio"][sl]).to(device),
        }
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            zs.append(encoder(obs).float().cpu())
    return torch.cat(zs)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, _, _, ckpt = load_encoder_checkpoint(args.encoder, device)
    sources, train, val = select_sources(args, ckpt["split"])

    episodes, z, actions, progress, aux = [], [], [], [], []
    for src in sources:
        names = [(n, "train") for n in train.get(src.path, [])] + [(n, "val") for n in val.get(src.path, [])]
        with h5py.File(src.path, "r") as f:
            for name, part in tqdm(names, desc=os.path.basename(src.path)):
                group = f["data"][name]
                T = len(group["actions"])
                success, success_step = _episode_outcome(src, group)
                arrays = episode_arrays(group)
                z.append(encode_episode(encoder, arrays, device, args.batch_size, args.amp and device == "cuda"))
                actions.append(torch.from_numpy(np.asarray(group["actions"][:], dtype=np.float32)))
                labels = progress_labels(T, src.kind, success_step)
                progress.append(torch.from_numpy(np.append(labels, labels[-1])))
                aux.append(torch.from_numpy(arrays["aux"]))
                episodes.append({"source": src.path, "kind": src.kind, "name": name, "split": part,
                                 "length": T, "success": success, "success_step": success_step})

    lengths = torch.tensor([e["length"] for e in episodes])
    out = {
        "encoder_ckpt": os.path.abspath(args.encoder),
        "encoder_config": ckpt["encoder_config"],
        "episodes": episodes,
        "z": torch.cat(z),                      # (sum(T + 1), d)
        "actions": torch.cat(actions),          # (sum(T), A)
        "progress": torch.cat(progress),        # (sum(T + 1),)
        "aux": torch.cat(aux),                  # (sum(T + 1), 21)
        "z_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths + 1, 0)]),
        "a_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, 0)]),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(out, args.out)
    n_val = sum(e["split"] == "val" for e in episodes)
    print(f"saved {len(episodes)} episodes ({n_val} val), {len(out['z'])} latents to {args.out}")


if __name__ == "__main__":
    main()
