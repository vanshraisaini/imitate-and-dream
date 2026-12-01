"""
Latent decoder: z -> camera images, a probe that shows what the world-model latent knows.

Trained after the fact on (z, image) pairs of the frozen encoder. Decoding real latents shows how
much of the scene z keeps. Decoding imagined latents from the dynamics ensemble shows what the
world model predicts. The gap between the two is the dynamics' error, in pixels.

    z (d) -> Linear -> C x s0 x s0 -> [upsample + 2 residual conv blocks] x n -> conv -> sigmoid
          -> (num_cameras, 3, H, W) in [0, 1]

Stage sizes halve (rounding up) from the output size, e.g. 84 -> 42 -> 21 -> 11 -> 6, so any
image size works without cropping. All cameras share the trunk and differ only in the output
channels.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecoderConfig:
    latent_dim: int = 256
    image_size: int = 84
    num_cameras: int = 2           # agent view, wrist
    channels: tuple = (256, 256, 128, 64, 32)   # coarsest -> finest; len - 1 upsampling stages


def stage_sizes(image_size, num_stages):
    """[s0, s1, ..., image_size] with each size half the next one, rounded up."""
    sizes = [image_size]
    for _ in range(num_stages):
        sizes.append(math.ceil(sizes[-1] / 2))
    return sizes[::-1]


def _groups(c):
    return math.gcd(c, 8)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(_groups(c_in), c_in), nn.SiLU(), nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(_groups(c_out), c_out), nn.SiLU(), nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        return self.skip(x) + self.body(x)


class LatentDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig = DecoderConfig()):
        super().__init__()
        self.cfg = cfg
        ch = tuple(cfg.channels)
        self.sizes = stage_sizes(cfg.image_size, len(ch) - 1)
        self.proj = nn.Linear(cfg.latent_dim, ch[0] * self.sizes[0] ** 2)
        self.stem = ResBlock(ch[0], ch[0])
        self.stages = nn.ModuleList(
            nn.Sequential(ResBlock(c_in, c_out), ResBlock(c_out, c_out)) for c_in, c_out in zip(ch[:-1], ch[1:])
        )
        self.head = nn.Sequential(nn.GroupNorm(_groups(ch[-1]), ch[-1]), nn.SiLU(),
                                  nn.Conv2d(ch[-1], 3 * cfg.num_cameras, 3, padding=1))

    def forward(self, z):
        """z (..., d) -> images (..., num_cameras, 3, H, W) in [0, 1]."""
        lead = z.shape[:-1]
        z = z.reshape(-1, z.shape[-1])
        x = self.proj(z).view(len(z), -1, self.sizes[0], self.sizes[0])
        x = self.stem(x)
        for size, stage in zip(self.sizes[1:], self.stages):
            x = stage(F.interpolate(x, size=(size, size), mode="nearest"))
        x = torch.sigmoid(self.head(x))
        s = self.cfg.image_size
        return x.view(*lead, self.cfg.num_cameras, 3, s, s)

    def config_dict(self):
        d = asdict(self.cfg)
        d["channels"] = list(d["channels"])
        return d


def reconstruction_loss(pred, target, kind="l1"):
    """pred, target: images in [0, 1] of the same shape."""
    if kind == "l1":
        return F.l1_loss(pred, target)
    if kind == "mse":
        return F.mse_loss(pred, target)
    if kind == "l1_mse":
        return F.l1_loss(pred, target) + F.mse_loss(pred, target)
    raise ValueError(f"unknown loss {kind!r}")


def psnr(pred, target, dims=(-3, -2, -1)):
    """Peak signal-to-noise ratio in dB for images in [0, 1], reduced over `dims`."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=dims)
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


def load_decoder_checkpoint(path, device="cpu"):
    """Rebuild the decoder from a train_decoder.py checkpoint. Returns (decoder, ckpt), eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["decoder_config"])
    cfg["channels"] = tuple(cfg["channels"])
    dec = LatentDecoder(DecoderConfig(**cfg))
    dec.load_state_dict(ckpt["decoder"])
    return dec.to(device).eval(), ckpt
