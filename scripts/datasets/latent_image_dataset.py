"""
(z, image) pairs for training the latent decoder, built from a cache_latents.py file and the HDF5
datasets it was encoded from.

Latents come from the cache. Images are read once from the HDF5 files and kept in memory as uint8,
in the same frame order as the cache: obs[0 .. T-1] followed by next_obs[T-1] (T + 1 frames per
episode). Consecutive frames are nearly identical, so --stride keeps every stride-th frame to save
memory (Square at stride 2 is about 3 GB).

    z       (B, d)                float, on `device`
    images  (B, 2, 3, H, W)       uint8, cameras in CAMERA_KEYS order, on `device`
    kind    (B,)                  int64 index into EPISODE_KINDS
"""
import h5py
import numpy as np
import torch
from tqdm import tqdm

from scripts.datasets.encoder_wm_dataset import AGENT_KEY, KIND_INDEX, WRIST_KEY

CAMERA_KEYS = (AGENT_KEY, WRIST_KEY)


def episode_frames(group, keys=CAMERA_KEYS):
    """(T + 1, num_cameras, 3, H, W) uint8 for one HDF5 episode group, aligned with cached latents."""
    obs, nxt = group["obs"], group["next_obs"]
    cams = [np.concatenate([obs[k][:], nxt[k][-1:]], axis=0) for k in keys]   # each (T + 1, H, W, 3)
    return np.stack(cams, axis=1).transpose(0, 1, 4, 2, 3)


class LatentImageData:
    def __init__(self, cache, split, stride=1, device="cpu", max_episodes=None, progress=True):
        """
        cache:        dict saved by cache_latents.py, or its path
        split:        "train" or "val"
        stride:       keep every stride-th frame of each episode
        max_episodes: optional cap per kind (quick runs)
        """
        if not isinstance(cache, dict):
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        self.encoder_ckpt = cache.get("encoder_ckpt")
        self.device = torch.device(device)

        picked, per_kind = [], {}
        for e, info in enumerate(cache["episodes"]):
            if info["split"] != split:
                continue
            if max_episodes is not None and per_kind.get(info["kind"], 0) >= max_episodes:
                continue
            per_kind[info["kind"]] = per_kind.get(info["kind"], 0) + 1
            picked.append(e)
        if not picked:
            raise ValueError(f"no {split} episodes in the cache")

        by_source = {}
        for e in picked:
            by_source.setdefault(cache["episodes"][e]["source"], []).append(e)

        z_off = cache["z_offsets"]
        zi, images, kind = [], [], []
        bar = tqdm(total=len(picked), desc=f"loading {split} images", disable=not progress)
        for path, eps in by_source.items():
            with h5py.File(path, "r") as f:
                for e in eps:
                    info = cache["episodes"][e]
                    frames = episode_frames(f["data"][info["name"]])
                    n = int(z_off[e + 1] - z_off[e])
                    if len(frames) != n:
                        raise ValueError(f"{path}:{info['name']}: {len(frames)} frames but {n} cached latents")
                    t = np.arange(0, n, stride)
                    images.append(torch.from_numpy(np.ascontiguousarray(frames[t])))
                    zi.append(z_off[e] + torch.from_numpy(t))
                    kind.append(torch.full((len(t),), KIND_INDEX[info["kind"]]))
                    bar.update()
        bar.close()

        zi = torch.cat(zi)
        self.z = cache["z"][zi].float().to(self.device)
        self.images = torch.cat(images).to(self.device)
        self.kind = torch.cat(kind).to(self.device)
        self.num_episodes = len(picked)

    def __len__(self):
        return len(self.z)

    @property
    def latent_dim(self):
        return self.z.shape[1]

    @property
    def image_size(self):
        return self.images.shape[-1]

    @property
    def num_cameras(self):
        return self.images.shape[1]

    def get(self, idx):
        idx = idx.to(self.device)
        return {"z": self.z[idx], "images": self.images[idx], "kind": self.kind[idx]}

    def kind_counts(self):
        return {k: int((self.kind == i).sum()) for k, i in KIND_INDEX.items() if (self.kind == i).any()}
