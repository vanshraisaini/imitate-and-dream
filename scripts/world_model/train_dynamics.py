"""
Train the latent dynamics ensemble (report Sec. 2.4 and Eq. 3) on cached latents of a frozen
encoder (scripts/world_model/cache_latents.py).

  z_hat = Ensemble.rollout(z_t, z_{t-1}, a_{t:t+H})              (M, B, H, d), predictions fed back
  loss  = sum_h gamma^(h-1) || z_hat_{t+h} - z_{t+h} ||^2          each member on its own bootstrap
        + lambda_prog * [ progress_loss(g(z_real)) + progress_loss(g(z_hat)) ]   (report Eq. 4)

Multi-step rollouts train the dynamics on its own predictions, and the progress head g is trained
on imagined latents as well as real ones, so g can read z_hat at decision time. The imagined
latents are detached for the progress term: g adapts to the dynamics, not the other way round.
g starts from the encoder checkpoint's progress head.

Example:
  python -m scripts.world_model.train_dynamics --latents datasets/latents/square_wm_encoder_best.pt
"""
import argparse
import copy
import glob
import inspect
import math
import os

import torch
import wandb
from tqdm import tqdm

from models.world_model.aux_head import eval_metrics as aux_metrics
from models.world_model.latent_dynamics import DynamicsConfig, LatentDynamicsEnsemble, consistency_loss
from models.world_model.latent_encoder import load_encoder_checkpoint
from models.world_model.progress_head import _pearson, _rank, progress_loss
from scripts.datasets.encoder_wm_dataset import KIND_INDEX
from scripts.datasets.latent_sequence_dataset import LatentSequenceData

REPORT_STEPS = (1, 4, 8, 16)


def make_scheduler(opt, warmup_steps, total_steps):
    """Linear warmup, then cosine decay to 0."""

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def spearman(a, b):
    return _pearson(_rank(a.float()), _rank(b.float()))


def progress_losses(args, head, batch, z_hat):
    """Progress loss on the real latents z_t..z_{t+H} and on the imagined z_hat_{t+1..t+H}."""
    z_real = torch.cat([batch["z"][:, None], batch["z_future"]], dim=1)             # (B, H + 1, d)
    l_real, _ = progress_loss(head, z_real, batch["progress"], kind=args.progress_loss)
    target = batch["progress"][None, :, 1:].expand(z_hat.shape[0], -1, -1)           # (M, B, H)
    l_imag, _ = progress_loss(head, z_hat.detach(), target, kind=args.progress_loss)
    return l_real, l_imag


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(args, model, prog_head, aux_head, data, batch_size=1024):
    """
    Held-out metrics, all computed on the ensemble mean unless noted:
      mse_h{h}       error to the real latent after h steps
      rel_mse_h{h}   the same divided by the copy baseline (z_hat = z_t); < 1 means it learned something
      sigma_*        ensemble std (mean over dims); calib_spearman = corr(sigma, actual error) at step H
      g_*            progress head on imagined vs real latents at step H
      aux_*          privileged state decoded from imagined vs real latents at step H
    """
    model.eval()
    prog_head.eval()
    H = args.horizon
    errs, copy_errs, sigmas, kinds, g_imag, g_real, z_hat_H, z_real_H, aux_H = ([] for _ in range(9))
    loss_sum = 0.0
    for i in range(0, len(data), batch_size):
        b = data.get(torch.arange(i, min(i + batch_size, len(data))))
        z_hat = model.rollout(b["z"], b["z_prev"], b["actions"])                     # (M, B, H, d)
        loss, _ = consistency_loss(z_hat, b["z_future"], args.gamma)
        loss_sum += loss.item() * len(b["z"])
        mean = z_hat.mean(0)
        errs.append(((mean - b["z_future"]) ** 2).mean(-1))                           # (B, H)
        copy_errs.append(((b["z"][:, None] - b["z_future"]) ** 2).mean(-1))
        sigmas.append(z_hat.std(0).mean(-1))                                          # (B, H)
        kinds.append(b["kind"])
        g_imag.append(prog_head.predict(z_hat[:, :, -1]).mean(0))
        g_real.append(prog_head.predict(b["z_future"][:, -1]))
        z_hat_H.append(mean[:, -1])
        z_real_H.append(b["z_future"][:, -1])
        aux_H.append(b["aux"][:, -1])
    err, copy_err, sigma, kind = torch.cat(errs), torch.cat(copy_errs), torch.cat(sigmas), torch.cat(kinds)
    g_imag, g_real = torch.cat(g_imag), torch.cat(g_real)

    m = {"val/loss": loss_sum / len(data)}
    for h in REPORT_STEPS:
        if h <= H:
            mse, base = err[:, h - 1].mean().item(), copy_err[:, h - 1].mean().item()
            m[f"val/mse_h{h}"], m[f"val/copy_mse_h{h}"], m[f"val/rel_mse_h{h}"] = mse, base, mse / max(base, 1e-12)
    m["val/sigma_hH"] = sigma[:, -1].mean().item()
    m["val/calib_spearman"] = spearman(sigma[:, -1], err[:, -1])
    for k, idx in KIND_INDEX.items():
        mask = kind == idx
        if mask.any():
            m[f"val_{k}/rel_mse_hH"] = err[mask, -1].mean().item() / max(copy_err[mask, -1].mean().item(), 1e-12)
            m[f"val_{k}/sigma_hH"] = sigma[mask, -1].mean().item()
            m[f"val_{k}/calib_spearman"] = spearman(sigma[mask, -1], err[mask, -1])
    m["val/g_mae_hH"] = (g_imag - g_real).abs().mean().item()
    m["val/g_pearson_hH"] = _pearson(g_imag, g_real)
    aux_t = torch.cat(aux_H)
    for name, z in (("imag", torch.cat(z_hat_H)), ("real", torch.cat(z_real_H))):
        a = aux_metrics(aux_head, z, aux_t)
        for key in ("nut_pos_rmse_m", "nut_rel_pos_rmse_m", "eef_pos_rmse_m"):
            m[f"val/aux_{name}_{key}"] = a[key]
    return m


def summary_line(m, H):
    return (f"  val loss {m['val/loss']:.4f} | rel mse h1 {m.get('val/rel_mse_h1', float('nan')):.3f} "
            f"h{H} {m.get(f'val/rel_mse_h{H}', float('nan')):.3f} (copy baseline = 1) | "
            f"sigma calib {m['val/calib_spearman']:.3f} | g mae {m['val/g_mae_hH']:.3f} | "
            f"nut pos imag {m['val/aux_imag_nut_pos_rmse_m'] * 100:.2f} cm vs real "
            f"{m['val/aux_real_nut_pos_rmse_m'] * 100:.2f} cm")


# ------------------------------------------------------------------ setup
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", type=str, default="datasets/latents/square_latents.pt")
    ap.add_argument("--horizon", type=int, default=16, help="rollout length H (the policy's chunk)")
    # model
    ap.add_argument("--ensemble_size", type=int, default=5)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=3)
    ap.add_argument("--no_bootstrap", action="store_true", help="all members see the same data")
    # loss
    ap.add_argument("--gamma", type=float, default=0.95, help="discount over rollout steps (Eq. 3)")
    ap.add_argument("--lambda_prog", type=float, default=1.0,
                    help="weight of the progress head loss on real + imagined latents (0 keeps g frozen)")
    ap.add_argument("--progress_loss", choices=["mse", "bce"], default="mse")
    # data / optimization
    ap.add_argument("--demo_frac", type=float, default=0.4)
    ap.add_argument("--policy_frac", type=float, default=0.4,
                    help="ranking judges the policy's own samples, so rollouts get a large share")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps_per_epoch", type=int, default=None, help="default: train windows / batch size")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    # output / logging
    ap.add_argument("--out", type=str, default="checkpoints/world_model/dynamics.pt")
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--wandb_project", type=str, default="world-model-dynamics")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_name", type=str, default=None)
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def init_wandb(args, config):
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_name,
                     mode=args.wandb_mode, config={**vars(args), **config})
    code = wandb.Artifact("wm-dynamics-code", type="code")
    src_dir = os.path.dirname(inspect.getsourcefile(LatentDynamicsEnsemble))
    for path in sorted(glob.glob(os.path.join(src_dir, "*.py"))):
        code.add_file(path, name=f"world_model/{os.path.basename(path)}")
    for path in (os.path.abspath(__file__), inspect.getsourcefile(LatentSequenceData)):
        code.add_file(path, name=os.path.basename(path))
    run.log_artifact(code)
    return run


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, args, model, prog_head, aux_head, train, val, device, run, meta):
        self.args, self.device, self.run, self.meta = args, device, run, meta
        self.model, self.prog_head, self.aux_head = model, prog_head, aux_head
        self.train, self.val = train, val
        self.weights = train.sample_weights(args.demo_frac, args.policy_frac)
        self.boot = None if args.no_bootstrap else train.bootstrap_weights(args.ensemble_size, args.seed)
        self.steps_per_epoch = args.steps_per_epoch or max(1, len(train) // args.batch_size)

        self.params = list(model.parameters()) + (list(prog_head.parameters()) if args.lambda_prog > 0 else [])
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        self.sched = make_scheduler(self.opt, args.warmup_steps, args.epochs * self.steps_per_epoch)
        self.gen = torch.Generator().manual_seed(args.seed)

        root, ext = os.path.splitext(args.out)
        self.last_path, self.best_path = args.out, f"{root}_best{ext}"
        self.step = 0
        self.best_loss, self.best_epoch = float("inf"), None

    def train_epoch(self, epoch):
        args = self.args
        self.model.train()
        self.prog_head.train()
        total = 0.0
        pbar = tqdm(range(self.steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs}")
        for _ in pbar:
            idx = torch.multinomial(self.weights, args.batch_size, replacement=True, generator=self.gen)
            b = self.train.get(idx)
            z_hat = self.model.rollout(b["z"], b["z_prev"], b["actions"])
            member_w = self.boot[:, b["episode"]] if self.boot is not None else None
            l_cons, step_err = consistency_loss(z_hat, b["z_future"], args.gamma, member_w)
            loss = l_cons
            logs = {"loss_cons": l_cons.detach()}
            if args.lambda_prog > 0:
                l_real, l_imag = progress_losses(args, self.prog_head, b, z_hat)
                loss = loss + args.lambda_prog * (l_real + l_imag)
                logs.update(loss_prog_real=l_real.detach(), loss_prog_imag=l_imag.detach())

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
            self.sched.step()

            self.step += 1
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", cons=f"{l_cons.item():.4f}")
            if self.step % args.log_every == 0:
                self.log({
                    "train/loss": loss.item(),
                    **{f"train/{k}": v.item() for k, v in logs.items()},
                    **{f"train/mse_h{h}": step_err[h - 1].item() for h in REPORT_STEPS if h <= args.horizon},
                    "train/grad_norm": grad_norm.item(),
                    "train/lr": self.sched.get_last_lr()[0],
                    "epoch": epoch,
                })
        return total / self.steps_per_epoch

    def eval_epoch(self, epoch):
        m = evaluate(self.args, self.model, self.prog_head, self.aux_head, self.val)
        print(summary_line(m, self.args.horizon))
        self.log({**m, "epoch": epoch})
        if m["val/loss"] < self.best_loss:
            self.best_loss, self.best_epoch = m["val/loss"], epoch
            self.save(self.best_path, epoch)
            self.run.summary["best/val_loss"] = self.best_loss
            self.run.summary["best/epoch"] = self.best_epoch

    def fit(self):
        args = self.args
        if self.val is not None:
            print("before training (zero-initialised = copy baseline):")
            self.eval_epoch(0)
        for epoch in range(1, args.epochs + 1):
            loss = self.train_epoch(epoch)
            print(f"epoch {epoch}/{args.epochs}  loss {loss:.4f}")
            self.log({"train/epoch_loss": loss, "epoch": epoch})
            if self.val is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
                self.eval_epoch(epoch)
            if epoch % args.save_every == 0:
                self.save(self.last_path, epoch)
        self.save(self.last_path, args.epochs)
        print(f"saved to {self.last_path}")
        self.upload_model()

    def log(self, metrics):
        wandb.log(metrics, step=self.step)

    def save(self, path, epoch):
        """Restore with models.world_model.latent_dynamics.load_dynamics_checkpoint(path)."""
        torch.save({
            "dynamics": self.model.state_dict(),
            "dynamics_config": self.model.config_dict(),
            "progress_head": self.prog_head.state_dict(),
            "progress_head_trained": self.args.lambda_prog > 0,
            **self.meta,
            "epoch": epoch,
        }, path)

    def upload_model(self):
        has_best = self.best_epoch is not None
        artifact = wandb.Artifact(
            "wm-dynamics-model", type="model",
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
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cache = torch.load(args.latents, map_location="cpu", weights_only=False)
    train = LatentSequenceData(cache, "train", args.horizon, device)
    try:
        val = LatentSequenceData(cache, "val", args.horizon, device)
    except ValueError:
        val = None
    _, enc_prog_head, aux_head, enc_ckpt = load_encoder_checkpoint(cache["encoder_ckpt"], device)
    prog_head = copy.deepcopy(enc_prog_head)  # fine-tuned on imagined latents if lambda_prog > 0
    if args.lambda_prog <= 0:
        prog_head.requires_grad_(False)

    cfg = DynamicsConfig(latent_dim=train.latent_dim, action_dim=train.action_dim,
                         ensemble_size=args.ensemble_size, hidden_dim=args.hidden_dim,
                         num_layers=args.num_layers)
    model = LatentDynamicsEnsemble(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"train: {len(train)} windows from {train.num_episodes} episodes {train.kind_counts()} | "
          f"val: {len(val) if val else 0} windows | H={args.horizon}, M={args.ensemble_size}, "
          f"{n_params / 1e6:.2f}M dynamics parameters | device={device}")
    meta = {"encoder_ckpt": cache["encoder_ckpt"], "encoder_config": enc_ckpt["encoder_config"],
            "head_hidden": enc_ckpt["head_hidden"], "latents": os.path.abspath(args.latents),
            "horizon": args.horizon, "train_args": vars(args)}
    run = init_wandb(args, {**cfg.__dict__, "n_params": n_params, "train_windows": len(train),
                            "val_windows": len(val) if val else 0})
    Trainer(args, model, prog_head, aux_head, train, val, device, run, meta).fit()
    wandb.finish()


if __name__ == "__main__":
    main()
