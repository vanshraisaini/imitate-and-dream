"""
Latent dynamics ensemble (report Sec. 2.4, Eq. 2-3).

M small residual MLPs, evaluated in parallel with stacked weights. Each member predicts the next
latent from the two most recent latents and the action:

    z_hat_{t+1}   = z_t         + f_m(z_t, z_{t-1}, a_t)
    z_hat_{t+h+1} = z_hat_{t+h} + f_m(z_hat_{t+h}, z_hat_{t+h-1}, a_{t+h})   (predictions fed back)

The last layer is zero-initialised, so an untrained model predicts "z does not change" (the copy
baseline the evaluation compares against).

Shapes: latents (B, d), actions (B, H, A). Rollouts return (M, B, H, d).
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class DynamicsConfig:
    latent_dim: int = 256
    action_dim: int = 7
    ensemble_size: int = 5
    hidden_dim: int = 512
    num_layers: int = 3       # hidden layers per member


class EnsembleLinear(nn.Module):
    """M independent linear layers applied in one batched matmul: (M, B, in) -> (M, B, out)."""

    def __init__(self, m, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(m, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(m, 1, d_out))
        bound = d_in ** -0.5  # same scale as nn.Linear's default init
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleLayerNorm(nn.Module):
    """LayerNorm over the last dim with a separate gain and bias per member: (M, B, d) -> (M, B, d)."""

    def __init__(self, m, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(m, 1, d))
        self.bias = nn.Parameter(torch.zeros(m, 1, d))

    def forward(self, x):
        x = nn.functional.layer_norm(x, x.shape[-1:], eps=self.eps)
        return x * self.weight + self.bias


def _upgrade_shared_layernorm(state_dict, model):
    """
    Checkpoints from before EnsembleLayerNorm stored one LayerNorm gain/bias of shape (d,) shared by
    all members. Copy it to every member so old checkpoints load (and behave exactly as before).
    """
    own = model.state_dict()
    out = dict(state_dict)
    for k, v in state_dict.items():
        if k in own and v.dim() == 1 and own[k].dim() == 3:
            out[k] = v.view(1, 1, -1).expand_as(own[k]).clone()
    return out


class LatentDynamicsEnsemble(nn.Module):
    def __init__(self, cfg: DynamicsConfig = DynamicsConfig()):
        super().__init__()
        self.cfg = cfg
        m, d, h = cfg.ensemble_size, cfg.latent_dim, cfg.hidden_dim
        # input: current latent, velocity (z_t - z_{t-1}) and action
        dims = [2 * d + cfg.action_dim] + [h] * cfg.num_layers
        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [EnsembleLinear(m, d_in, d_out), EnsembleLayerNorm(m, d_out), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)
        self.out = EnsembleLinear(m, h, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @property
    def ensemble_size(self):
        return self.cfg.ensemble_size

    def step(self, z, z_prev, a):
        """One step for every member. z, z_prev: (M, B, d), a: (M, B, A) -> (M, B, d)."""
        x = torch.cat([z, z - z_prev, a], dim=-1)
        return z + self.out(self.trunk(x))

    def rollout(self, z, z_prev, actions):
        """
        z, z_prev: (B, d) real latents at t and t-1 (pass z_prev = z at the first frame).
        actions:   (B, H, A).
        Returns (M, B, H, d): z_hat_{t+1..t+H} for every member.
        """
        m = self.ensemble_size
        z = z.unsqueeze(0).expand(m, *z.shape)
        z_prev = z_prev.unsqueeze(0).expand(m, *z_prev.shape)
        a = actions.unsqueeze(0).expand(m, *actions.shape)
        preds = []
        for h in range(actions.shape[1]):
            z, z_prev = self.step(z, z_prev, a[:, :, h]), z
            preds.append(z)
        return torch.stack(preds, dim=2)

    def config_dict(self):
        return asdict(self.cfg)


def consistency_loss(pred, target, gamma=0.95, member_weights=None):
    """
    Report Eq. 3 with a frozen encoder: discounted multi-step error to the real future latents.

    pred:   (M, B, H, d) imagined latents
    target: (B, H, d)    encoded real future (no gradient)
    member_weights: optional (M, B) bootstrap weights, so each member sees its own resample.
    Returns (loss, per-step error (H,) of the ensemble, detached).
    """
    H = pred.shape[2]
    err = ((pred - target.detach().unsqueeze(0)) ** 2).mean(-1)            # (M, B, H)
    disc = gamma ** torch.arange(H, device=pred.device, dtype=pred.dtype)
    per_sample = (err * disc).sum(-1) / disc.sum()                          # (M, B)
    if member_weights is None:
        loss = per_sample.mean()
    else:
        w = member_weights.to(per_sample.dtype)
        loss = ((per_sample * w).sum(-1) / w.sum(-1).clamp_min(1e-6)).mean()
    return loss, err.mean((0, 1)).detach()


def load_dynamics_checkpoint(path, device="cpu"):
    """
    Rebuild the ensemble and its progress head from a train_dynamics.py checkpoint.
    Returns (ensemble, progress_head, ckpt), in eval mode on `device`. ckpt["encoder_ckpt"] names
    the encoder whose latents the ensemble was trained on: use the same one at decision time.
    """
    from models.world_model.progress_head import ProgressHead

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = LatentDynamicsEnsemble(DynamicsConfig(**ckpt["dynamics_config"]))
    model.load_state_dict(_upgrade_shared_layernorm(ckpt["dynamics"], model))
    head = ProgressHead(ckpt["dynamics_config"]["latent_dim"], ckpt["head_hidden"])
    head.load_state_dict(ckpt["progress_head"])
    return model.to(device).eval(), head.to(device).eval(), ckpt
