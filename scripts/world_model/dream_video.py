"""
Render what the world model imagines: roll the dynamics ensemble forward on an episode's recorded
actions, decode the imagined latents with the latent decoder, and write a video next to the truth.

Each video has one column per camera and three rows:

    real      the recorded frames o_t
    decoded   Decoder(z_t), z_t = Encoder(o_t)     what the latent keeps (the decoder's ceiling)
    dreamed   Decoder(z_hat_t), ensemble mean       what the dynamics model predicts

decoded vs dreamed isolates the dynamics error; real vs decoded is what the encoder throws away.
With --members, every ensemble member is decoded too, shown side by side with the others
(--layout columns: real | decoded | mean | member 0 .. M-1, one row per camera), each labelled
with its own PSNR against the decoded frame, to see where and when the members disagree.

The rollout starts from the real latent at --start and is re-grounded on the real latent every
--reground steps (default: the dynamics' training horizon, i.e. one policy chunk, as at decision
time). --reground 0 never re-grounds: a pure open-loop dream of the whole episode.

Per-step metrics (PSNR in dB, latent error, ensemble sigma) are written next to each video as
JSON, and averaged over all rendered episodes by steps since the last re-grounding.

Example:
  python -m scripts.world_model.dream_video \
      --decoder checkpoints/world_model/decoder_best.pt \
      --dynamics checkpoints/world_model/dynamics_best.pt \
      --kinds policy demo --episodes 2 --out-dir videos/dreams
"""
import argparse
import json
import os

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from models.world_model.latent_decoder import load_decoder_checkpoint, psnr
from models.world_model.latent_dynamics import load_dynamics_checkpoint
from scripts.datasets.latent_image_dataset import episode_frames

CAMERAS = ("agent", "wrist")
REPORT_STEPS = (1, 4, 8, 16, 32, 64)
LABEL_W, HEADER_H = 90, 28


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="checkpoints/world_model/decoder_best.pt")
    ap.add_argument("--dynamics", default="checkpoints/world_model/dynamics_best.pt")
    ap.add_argument("--latents", default=None, help="default: the cache the dynamics model was trained on")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--kinds", nargs="+", default=["policy", "demo", "random"])
    ap.add_argument("--episodes", type=int, default=2, help="random episodes per kind")
    ap.add_argument("--names", nargs="*", default=None,
                    help="specific episode names (e.g. demo_12), overrides --episodes")
    ap.add_argument("--start", type=int, default=0, help="first step of the dream")
    ap.add_argument("--length", type=int, default=None, help="steps to dream (default: to the episode end)")
    ap.add_argument("--reground", type=int, default=None,
                    help="re-ground on the real latent every N steps (default: dynamics horizon, 0 = never)")
    ap.add_argument("--members", action="store_true", help="also decode every ensemble member")
    ap.add_argument("--layout", choices=["auto", "rows", "columns"], default="auto",
                    help="rows: one row per source; columns: one column per source, one row per camera "
                         "(auto: columns with --members, else rows)")
    ap.add_argument("--scale", type=int, default=3, help="pixel upscaling of the 84x84 frames")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out-dir", default="videos/dreams")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def same_path(a, b):
    return a is not None and b is not None and os.path.abspath(a) == os.path.abspath(b)


def pick_episodes(cache, args):
    rng = np.random.default_rng(args.seed)
    eligible = [e for e, info in enumerate(cache["episodes"])
                if info["split"] == args.split and info["kind"] in args.kinds and info["length"] > args.start]
    if args.names:
        chosen = [e for e in eligible if cache["episodes"][e]["name"] in args.names]
        if not chosen:
            raise ValueError(f"none of {args.names} is a {args.split} episode of kind {args.kinds}")
        return chosen
    chosen = []
    for kind in args.kinds:
        pool = [e for e in eligible if cache["episodes"][e]["kind"] == kind]
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), min(args.episodes, len(pool)), replace=False))]
    return chosen


@torch.no_grad()
def dream(dynamics, z_real, actions, start, length, reground):
    """
    z_real (T + 1, d), actions (T, A). Returns z_hat (M, length + 1, d) for steps start..start+length
    (index 0 is the real z_start) and steps_since_ground (length + 1,).
    """
    seg = reground if reground > 0 else length
    out = [z_real[start].expand(dynamics.ensemble_size, 1, -1)]
    since = [0]
    for s in range(start, start + length, seg):
        n = min(seg, start + length - s)
        z, z_prev = z_real[s:s + 1], z_real[max(s - 1, 0):max(s - 1, 0) + 1]
        out.append(dynamics.rollout(z, z_prev, actions[None, s:s + n])[:, 0])     # (M, n, d)
        since += list(range(1, n + 1))
    return torch.cat(out, dim=1), torch.tensor(since)


@torch.no_grad()
def decode(decoder, z, batch_size=128):
    """z (..., d) -> uint8 images (..., cams, 3, H, W) on the CPU."""
    flat = z.reshape(-1, z.shape[-1])
    imgs = torch.cat([decoder(flat[i:i + batch_size]) for i in range(0, len(flat), batch_size)])
    imgs = (imgs.clamp(0, 1) * 255).round().byte().cpu()
    return imgs.view(*z.shape[:-1], *imgs.shape[1:])


def to_hwc(img, scale):
    """(3, H, W) uint8 tensor -> (H * scale, W * scale, 3) numpy."""
    x = img.permute(1, 2, 0).numpy()
    return cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def label(img_h, text, color=(255, 255, 255)):
    pad = np.zeros((img_h, LABEL_W, 3), np.uint8)
    cv2.putText(pad, text, (6, img_h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return pad


def compose(rows, header, grounded, scale):
    """rows: [(name, (cams, 3, H, W) uint8)] -> one RGB frame, padded to a multiple of 16."""
    lines = []
    for name, imgs in rows:
        tiles = [to_hwc(c, scale) for c in imgs]
        if grounded and name == "dreamed":
            tiles = [cv2.rectangle(t.copy(), (0, 0), (t.shape[1] - 1, t.shape[0] - 1), (255, 200, 0), 3)
                     for t in tiles]
        lines.append(np.concatenate([label(tiles[0].shape[0], name)] + tiles, axis=1))
    body = np.concatenate(lines, axis=0)
    top = np.zeros((HEADER_H, body.shape[1], 3), np.uint8)
    cv2.putText(top, header, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    frame = np.concatenate([top, body], axis=0)
    h, w = frame.shape[:2]
    return np.pad(frame, ((0, -h % 16), (0, -w % 16), (0, 0)))


def compose_columns(cols, header, grounded, scale, cam_names=CAMERAS):
    """
    cols: [(label, (cams, 3, H, W) uint8, is_dream)] -> one RGB frame with one column per source and
    one row per camera, padded to a multiple of 16. Dream columns get a gold border on grounding frames.
    """
    col_imgs = []
    for _, imgs, is_dream in cols:
        tiles = [to_hwc(c, scale) for c in imgs]
        if grounded and is_dream:
            tiles = [cv2.rectangle(t.copy(), (0, 0), (t.shape[1] - 1, t.shape[0] - 1), (255, 200, 0), 3)
                     for t in tiles]
        col_imgs.append(np.concatenate(tiles, axis=0))
    tile_h, tile_w = col_imgs[0].shape[0] // len(cam_names), col_imgs[0].shape[1]
    sep = np.zeros((col_imgs[0].shape[0], 2, 3), np.uint8)
    body = np.concatenate([x for c in col_imgs for x in (c, sep)][:-1], axis=1)
    side = np.concatenate([label(tile_h, n) for n in cam_names], axis=0)
    body = np.concatenate([side, body], axis=1)

    names = np.zeros((HEADER_H, body.shape[1], 3), np.uint8)
    for j, (text, _, _) in enumerate(cols):
        x = LABEL_W + j * (tile_w + 2) + 4
        cv2.putText(names, text, (x, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    top = np.zeros((HEADER_H, body.shape[1], 3), np.uint8)
    cv2.putText(top, header, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    frame = np.concatenate([top, names, body], axis=0)
    h, w = frame.shape[:2]
    return np.pad(frame, ((0, -h % 16), (0, -w % 16), (0, 0)))


def render_episode(args, cache, e, decoder, dynamics, reground, device):
    info = cache["episodes"][e]
    lo, hi = int(cache["z_offsets"][e]), int(cache["z_offsets"][e + 1])
    z_real = cache["z"][lo:hi].float().to(device)                                  # (T + 1, d)
    a_lo = int(cache["a_offsets"][e])
    actions = cache["actions"][a_lo:a_lo + info["length"]].float().to(device)       # (T, A)
    length = min(args.length or info["length"], info["length"] - args.start)

    z_hat, since = dream(dynamics, z_real, actions, args.start, length, reground)  # (M, L + 1, d)
    z_true = z_real[args.start:args.start + length + 1]
    z_mean = z_hat.mean(0)

    with h5py.File(info["source"], "r") as f:
        real = torch.from_numpy(episode_frames(f["data"][info["name"]]))[args.start:args.start + length + 1]
    recon = decode(decoder, z_true)
    dreamed = decode(decoder, z_mean)
    members = decode(decoder, z_hat) if args.members else None

    f32 = lambda x: x.float() / 255.0
    stats = {
        "step": list(range(args.start, args.start + length + 1)),
        "steps_since_ground": since.tolist(),
        "psnr_recon_vs_real": psnr(f32(recon), f32(real)).mean(-1).tolist(),
        "psnr_dream_vs_real": psnr(f32(dreamed), f32(real)).mean(-1).tolist(),
        "psnr_dream_vs_recon": psnr(f32(dreamed), f32(recon)).mean(-1).tolist(),
        "latent_mse": ((z_mean - z_true) ** 2).mean(-1).cpu().tolist(),
        "sigma": z_hat.std(0).mean(-1).cpu().tolist(),
    }
    if members is not None:
        stats["psnr_member_vs_recon"] = psnr(f32(members), f32(recon)[None]).mean(-1).tolist()   # (M, L + 1)
        stats["latent_mse_member"] = ((z_hat - z_true) ** 2).mean(-1).cpu().tolist()

    layout = args.layout if args.layout != "auto" else ("columns" if members is not None else "rows")

    frames = []
    for i in range(length + 1):
        h = int(since[i])
        header = (f"{info['kind']} {info['name']}  t={args.start + i}  "
                  f"h={h}{'/' + str(reground) if reground else ''}  sigma={stats['sigma'][i]:.3f}  "
                  f"PSNR dream vs decoded {stats['psnr_dream_vs_recon'][i]:.1f} dB")
        if layout == "columns":
            cols = [("real", real[i], False), ("decoded", recon[i], False),
                    (f"mean {stats['psnr_dream_vs_recon'][i]:.1f}dB", dreamed[i], True)]
            if members is not None:
                cols += [(f"m{m} {stats['psnr_member_vs_recon'][m][i]:.1f}dB", members[m, i], True)
                         for m in range(len(members))]
            frames.append(compose_columns(cols, header, grounded=(h == 0), scale=args.scale))
        else:
            rows = [("real", real[i]), ("decoded", recon[i]), ("dreamed", dreamed[i])]
            if members is not None:
                rows += [(f"member {m}", members[m, i]) for m in range(len(members))]
            frames.append(compose(rows, header, grounded=(h == 0), scale=args.scale))

    stem = f"{info['kind']}_{info['name']}_s{args.start}_rg{reground}{'_members' if members is not None else ''}"
    os.makedirs(args.out_dir, exist_ok=True)
    video = os.path.join(args.out_dir, f"{stem}.mp4")
    imageio.mimsave(video, frames, fps=args.fps, macro_block_size=1)
    with open(os.path.join(args.out_dir, f"{stem}.json"), "w") as fh:
        json.dump({"episode": info, "reground": reground, **stats}, fh, indent=1)
    return video, stats


def summarize(all_stats, reground):
    """Mean of each metric over all episodes, by steps since the last re-grounding."""
    keys = ("psnr_recon_vs_real", "psnr_dream_vs_recon", "psnr_dream_vs_real", "latent_mse", "sigma")
    since = np.concatenate([s["steps_since_ground"] for s in all_stats])
    vals = {k: np.concatenate([s[k] for s in all_stats]) for k in keys}
    steps = [h for h in REPORT_STEPS if (since == h).any()]
    if reground and reground not in steps and (since == reground).any():
        steps.append(reground)
    print(f"\n{'h':>4} {'recon/real':>11} {'dream/recon':>12} {'dream/real':>11} {'latent mse':>11} {'sigma':>7}")
    for h in steps:
        m = since == h
        print(f"{h:>4} {vals[keys[0]][m].mean():>11.2f} {vals[keys[1]][m].mean():>12.2f} "
              f"{vals[keys[2]][m].mean():>11.2f} {vals[keys[3]][m].mean():>11.4f} {vals[keys[4]][m].mean():>7.4f}")
    print("PSNR in dB (higher is better); h = steps since the dream was last grounded on a real latent")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder, dec_ckpt = load_decoder_checkpoint(args.decoder, device)
    dynamics, _, dyn_ckpt = load_dynamics_checkpoint(args.dynamics, device)
    latents = args.latents or dyn_ckpt.get("latents") or dec_ckpt["latents"]
    cache = torch.load(latents, map_location="cpu", weights_only=False)

    for name, ckpt in (("decoder", dec_ckpt), ("dynamics", dyn_ckpt)):
        if not same_path(ckpt["encoder_ckpt"], cache["encoder_ckpt"]):
            raise ValueError(f"the {name} was trained on latents of {ckpt['encoder_ckpt']}, "
                             f"but {latents} comes from {cache['encoder_ckpt']}")

    reground = dyn_ckpt.get("horizon", 16) if args.reground is None else args.reground
    episodes = pick_episodes(cache, args)
    print(f"dreaming {len(episodes)} {args.split} episodes, re-grounding "
          f"{'every ' + str(reground) + ' steps' if reground else 'never (open loop)'}")

    all_stats = []
    for e in episodes:
        video, stats = render_episode(args, cache, e, decoder, dynamics, reground, device)
        all_stats.append(stats)
        print(f"  {video}  ({len(stats['step'])} frames, mean PSNR dream vs decoded "
              f"{np.mean(stats['psnr_dream_vs_recon'][1:]):.2f} dB)")
    summarize(all_stats, reground)


if __name__ == "__main__":
    main()
