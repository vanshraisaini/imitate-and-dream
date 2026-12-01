"""
Train the latent decoder (models/world_model/latent_decoder.py) on cached latents of a frozen
encoder (scripts/world_model/cache_latents.py) and the images they were encoded from.

  images_hat = Decoder(z)                       (B, 2, 3, H, W), both cameras
  loss       = L1(images_hat, images)           (--loss l1 | mse | l1_mse)

The decoder is a probe: it only ever sees real latents, so decoded imagined latents show the
dynamics model's mistakes instead of a decoder trained to hide them. Use
scripts/world_model/dream_video.py to render real vs decoded vs imagined videos.

Example:
  python -m scripts.world_model.train_decoder --latents datasets/latents/square_wm_encoder_best.pt
"""
import argparse
import glob
import inspect
import math
import os

import torch
import wandb
from tqdm import tqdm

from models.world_model.latent_decoder import DecoderConfig, LatentDecoder, psnr, reconstruction_loss
from scripts.datasets.encoder_wm_dataset import KIND_INDEX, kind_balanced_weights
from scripts.datasets.latent_image_dataset import LatentImageData

CAMERAS = ("agent", "wrist")


def make_scheduler(opt, warmup_steps, total_steps):
    """Linear warmup, then cosine decay to 0."""

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def to_float(images, device):
    return images.to(device, non_blocking=True).float() / 255.0


@torch.no_grad()
def evaluate(args, model, data, device, batch_size=128):
    """Held-out loss and PSNR (dB), overall, per camera and per data kind."""
    model.eval()
    loss_sum, psnrs, kinds = 0.0, [], []
    for i in range(0, len(data), batch_size):
        b = data.get(torch.arange(i, min(i + batch_size, len(data))))
        target = to_float(b["images"], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            pred = model(b["z"].to(device))
        pred = pred.float()
        loss_sum += reconstruction_loss(pred, target, args.loss).item() * len(target)
        psnrs.append(psnr(pred, target).cpu())                                    # (B, cams)
        kinds.append(b["kind"].cpu())
    p, kind = torch.cat(psnrs), torch.cat(kinds)
    m = {"val/loss": loss_sum / len(data), "val/psnr": p.mean().item()}
    for c, name in enumerate(CAMERAS[:p.shape[1]]):
        m[f"val/psnr_{name}"] = p[:, c].mean().item()
    for k, idx in KIND_INDEX.items():
        mask = kind == idx
        if mask.any():
            m[f"val_{k}/psnr"] = p[mask].mean().item()
    return m


@torch.no_grad()
def sample_grid(model, data, idx, device):
    """(H', W', 3) uint8: for each sample, real | decoded for every camera, one row per sample."""
    b = data.get(idx)
    real = to_float(b["images"], device)
    pred = model(b["z"].to(device)).float()
    rows = []
    for r, p in zip(real, pred):                       # (cams, 3, H, W)
        rows.append(torch.cat([torch.cat([rc, pc], dim=-1) for rc, pc in zip(r, p)], dim=-1))
    grid = torch.cat(rows, dim=-2)                     # (3, n*H, cams*2*W)
    return (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()


# ------------------------------------------------------------------ setup
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", type=str, default="datasets/latents/square_latents.pt")
    ap.add_argument("--stride", type=int, default=2, help="keep every stride-th frame (memory)")
    ap.add_argument("--max_episodes", type=int, default=None, help="cap per kind and split (quick runs)")
    # model
    ap.add_argument("--channels", type=int, nargs="+", default=[256, 256, 128, 64, 32],
                    help="coarsest -> finest; len - 1 upsampling stages")
    ap.add_argument("--loss", choices=["l1", "mse", "l1_mse"], default="l1")
    # data / optimization
    ap.add_argument("--demo_frac", type=float, default=0.34)
    ap.add_argument("--policy_frac", type=float, default=0.33)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps_per_epoch", type=int, default=None, help="default: train frames / batch size")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA only)")
    ap.add_argument("--seed", type=int, default=0)
    # output / logging
    ap.add_argument("--out", type=str, default="checkpoints/world_model/decoder.pt")
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--num_samples", type=int, default=6, help="val images logged per eval")
    ap.add_argument("--wandb_project", type=str, default="world-model-decoder")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_name", type=str, default=None)
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def init_wandb(args, config):
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_name,
                     mode=args.wandb_mode, config={**vars(args), **config})
    code = wandb.Artifact("wm-decoder-code", type="code")
    for path in (inspect.getsourcefile(LatentDecoder), os.path.abspath(__file__),
                 inspect.getsourcefile(LatentImageData)):
        code.add_file(path, name=os.path.basename(path))
    run.log_artifact(code)
    return run


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, args, model, train, val, device, run, meta):
        self.args, self.model, self.train, self.val = args, model, train, val
        self.device, self.run, self.meta = device, run, meta
        self.weights = kind_balanced_weights(train.kind.cpu(), args.demo_frac, args.policy_frac)
        self.steps_per_epoch = args.steps_per_epoch or max(1, len(train) // args.batch_size)
        self.opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                     weight_decay=args.weight_decay)
        self.sched = make_scheduler(self.opt, args.warmup_steps, args.epochs * self.steps_per_epoch)
        self.gen = torch.Generator().manual_seed(args.seed)
        self.sample_idx = (torch.linspace(0, len(val) - 1, args.num_samples).long()
                           if val is not None and args.num_samples > 0 else None)
        root, ext = os.path.splitext(args.out)
        self.last_path, self.best_path = args.out, f"{root}_best{ext}"
        self.step = 0
        self.best_loss, self.best_epoch = float("inf"), None

    def train_epoch(self, epoch):
        args = self.args
        self.model.train()
        total = 0.0
        pbar = tqdm(range(self.steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}")
        for _ in pbar:
            idx = torch.multinomial(self.weights, args.batch_size, replacement=True, generator=self.gen)
            b = self.train.get(idx)
            target = to_float(b["images"], self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                pred = self.model(b["z"].to(self.device))
            loss = reconstruction_loss(pred.float(), target, args.loss)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.sched.step()

            self.step += 1
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if self.step % args.log_every == 0:
                self.log({"train/loss": loss.item(), "train/grad_norm": grad_norm.item(),
                          "train/lr": self.sched.get_last_lr()[0], "epoch": epoch})
        return total / self.steps_per_epoch

    def eval_epoch(self, epoch):
        m = evaluate(self.args, self.model, self.val, self.device)
        per_kind = " ".join(f"{k} {m[f'val_{k}/psnr']:.2f}" for k in KIND_INDEX if f"val_{k}/psnr" in m)
        print(f"  val loss {m['val/loss']:.4f} | psnr {m['val/psnr']:.2f} dB "
              f"(agent {m['val/psnr_agent']:.2f}, wrist {m['val/psnr_wrist']:.2f}) | {per_kind}")
        if self.sample_idx is not None:
            m["val/samples"] = wandb.Image(sample_grid(self.model, self.val, self.sample_idx, self.device),
                                           caption="per camera: real | decoded")
        self.log({**m, "epoch": epoch})
        if m["val/loss"] < self.best_loss:
            self.best_loss, self.best_epoch = m["val/loss"], epoch
            self.save(self.best_path, epoch)
            self.run.summary["best/val_loss"] = self.best_loss
            self.run.summary["best/val_psnr"] = m["val/psnr"]
            self.run.summary["best/epoch"] = epoch

    def fit(self):
        args = self.args
        for epoch in range(1, args.epochs + 1):
            loss = self.train_epoch(epoch)
            print(f"epoch {epoch}/{args.epochs}  loss {loss:.4f}")
            self.log({"train/epoch_loss": loss, "epoch": epoch})
            if self.val is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
                self.eval_epoch(epoch)
            if epoch % args.save_every == 0:
                self.save(self.last_path, epoch)
        self.save(self.last_path, args.epochs)
        print(f"saved to {self.last_path}" + (f" (best: {self.best_path}, epoch {self.best_epoch})"
                                               if self.best_epoch is not None else ""))
        self.upload_model()

    def log(self, metrics):
        wandb.log(metrics, step=self.step)

    def save(self, path, epoch):
        """Restore with models.world_model.latent_decoder.load_decoder_checkpoint(path)."""
        torch.save({"decoder": self.model.state_dict(), "decoder_config": self.model.config_dict(),
                    **self.meta, "epoch": epoch}, path)

    def upload_model(self):
        has_best = self.best_epoch is not None
        artifact = wandb.Artifact(
            "wm-decoder-model", type="model",
            metadata={**self.model.config_dict(), "final_epoch": self.args.epochs,
                      "best_epoch": self.best_epoch, "best_val_loss": self.best_loss if has_best else None},
        )
        artifact.add_file(self.last_path, name=os.path.basename(self.last_path))
        if has_best:
            artifact.add_file(self.best_path, name=os.path.basename(self.best_path))
        self.run.log_artifact(artifact, aliases=["latest"])


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.amp = args.amp and device == "cuda"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cache = torch.load(args.latents, map_location="cpu", weights_only=False)
    # images stay on the CPU (several GB); batches are moved to the GPU
    train = LatentImageData(cache, "train", args.stride, max_episodes=args.max_episodes)
    try:
        val = LatentImageData(cache, "val", args.stride, max_episodes=args.max_episodes)
    except ValueError:
        val = None

    cfg = DecoderConfig(latent_dim=train.latent_dim, image_size=train.image_size,
                        num_cameras=train.num_cameras, channels=tuple(args.channels))
    model = LatentDecoder(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"train: {len(train)} frames from {train.num_episodes} episodes {train.kind_counts()} | "
          f"val: {len(val) if val else 0} frames | {n_params / 1e6:.2f}M decoder parameters | device={device}")

    meta = {"encoder_ckpt": cache["encoder_ckpt"], "encoder_config": cache.get("encoder_config"),
            "latents": os.path.abspath(args.latents), "train_args": vars(args)}
    run = init_wandb(args, {**model.config_dict(), "n_params": n_params, "train_frames": len(train),
                            "val_frames": len(val) if val else 0})
    Trainer(args, model, train, val, device, run, meta).fit()
    wandb.finish()


if __name__ == "__main__":
    main()
