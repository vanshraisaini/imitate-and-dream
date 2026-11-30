"""
Training windows for the latent dynamics ensemble, built from a cache_latents.py file.

A window starting at step t of an episode holds
    z        (d,)          z_t
    z_prev   (d,)          z_{t-1}  (z_t at the first frame: zero velocity)
    actions  (H, A)        a_t .. a_{t+H-1}
    z_future (H, d)        z_{t+1} .. z_{t+H}           (real encoded future, the target)
    progress (H + 1,)      progress labels of z_t .. z_{t+H}
    aux      (H + 1, 21)   privileged state of z_t .. z_{t+H}
    kind, success, episode (scalars)

Everything lives in memory as tensors, and batches are gathered with vectorized indexing
(no DataLoader or per-item Python calls).
"""
import torch

from scripts.datasets.encoder_wm_dataset import KIND_INDEX, kind_balanced_weights


class LatentSequenceData:
    def __init__(self, cache, split, horizon, device="cpu"):
        """
        cache:   dict saved by cache_latents.py, or its path
        split:   "train" or "val"
        horizon: H, number of predicted steps per window
        """
        if not isinstance(cache, dict):
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        self.horizon = horizon
        self.encoder_ckpt = cache.get("encoder_ckpt")

        eps = cache["episodes"]
        z_off, a_off = cache["z_offsets"], cache["a_offsets"]
        zi, prev, ai, ep, kind, success = [], [], [], [], [], []
        self.episodes = []
        for e, info in enumerate(eps):
            T = info["length"]
            if info["split"] != split or T < horizon:
                continue
            n = T - horizon + 1  # t = 0 .. T - H, so that z_{t+H} (at most z_T) exists
            t = torch.arange(n)
            local = len(self.episodes)
            self.episodes.append(info)
            zi.append(z_off[e] + t)
            prev.append(z_off[e] + (t - 1).clamp_min(0))
            ai.append(a_off[e] + t)
            ep.append(torch.full((n,), local))
            kind.append(torch.full((n,), KIND_INDEX[info["kind"]]))
            success.append(torch.full((n,), bool(info["success"])))
        if not zi:
            raise ValueError(f"no {split} windows of length {horizon} in the cache")

        self.device = torch.device(device)
        to = lambda x: x.to(self.device)
        self.z, self.actions = to(cache["z"]), to(cache["actions"])
        self.progress, self.aux = to(cache["progress"]), to(cache["aux"])
        self.zi, self.prev, self.ai = to(torch.cat(zi)), to(torch.cat(prev)), to(torch.cat(ai))
        self.ep, self.kind, self.success = to(torch.cat(ep)), to(torch.cat(kind)), to(torch.cat(success))
        self.steps = torch.arange(horizon, device=self.device)

    def __len__(self):
        return len(self.zi)

    @property
    def num_episodes(self):
        return len(self.episodes)

    @property
    def latent_dim(self):
        return self.z.shape[1]

    @property
    def action_dim(self):
        return self.actions.shape[1]

    def get(self, idx):
        """idx: (B,) window indices -> batch dict (see module docstring)."""
        idx = idx.to(self.device)
        zi = self.zi[idx]
        fut = zi[:, None] + 1 + self.steps          # (B, H)
        cur_and_fut = torch.cat([zi[:, None], fut], dim=1)
        return {
            "z": self.z[zi],
            "z_prev": self.z[self.prev[idx]],
            "actions": self.actions[self.ai[idx][:, None] + self.steps],
            "z_future": self.z[fut],
            "progress": self.progress[cur_and_fut],
            "aux": self.aux[cur_and_fut],
            "kind": self.kind[idx],
            "success": self.success[idx],
            "episode": self.ep[idx],
        }

    def kind_counts(self):
        return {k: int((self.kind == i).sum()) for k, i in KIND_INDEX.items() if (self.kind == i).any()}

    def sample_weights(self, demo_frac, policy_frac=0.0):
        return kind_balanced_weights(self.kind.cpu(), demo_frac, policy_frac)

    def bootstrap_weights(self, ensemble_size, seed=0):
        """
        (M, num_episodes) Poisson(1) counts: each member trains on its own resample of the
        episodes (resampling whole episodes, not windows, so members do not share trajectories).
        """
        g = torch.Generator().manual_seed(seed)
        return torch.poisson(torch.ones(ensemble_size, self.num_episodes), generator=g).to(self.device)

