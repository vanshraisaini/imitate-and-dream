import h5py
import numpy as np
import torch

from models.world_model.latent_decoder import DecoderConfig, LatentDecoder, psnr, stage_sizes
from models.world_model.latent_dynamics import DynamicsConfig, LatentDynamicsEnsemble
from scripts.datasets.latent_image_dataset import LatentImageData, episode_frames
from scripts.world_model.dream_video import dream

D, S = 8, 12


def test_stage_sizes_reach_image_size():
    assert stage_sizes(84, 4) == [6, 11, 21, 42, 84]
    assert stage_sizes(64, 3) == [8, 16, 32, 64]


def test_decoder_shapes_and_range():
    dec = LatentDecoder(DecoderConfig(latent_dim=D, image_size=S, num_cameras=2, channels=(16, 8, 8)))
    out = dec(torch.randn(3, 4, D))
    assert out.shape == (3, 4, 2, 3, S, S)
    assert out.min() >= 0 and out.max() <= 1


def test_psnr():
    a = torch.zeros(2, 3, 4, 4)
    assert torch.allclose(psnr(a, a + 0.1), torch.full((2,), 20.0), atol=1e-4)


def make_h5(path, lengths):
    """Pixel value of frame t of episode e is e * 50 + t (obs) and next_obs is shifted by one."""
    with h5py.File(path, "w") as f:
        for e, T in enumerate(lengths):
            g = f.create_group(f"data/demo_{e}")
            for grp, shift in (("obs", 0), ("next_obs", 1)):
                for cam, off in (("agentview_image", 0), ("robot0_eye_in_hand_image", 120)):
                    vals = (off + e * 50 + np.arange(T) + shift).astype(np.uint8)
                    g[f"{grp}/{cam}"] = np.broadcast_to(vals[:, None, None, None], (T, S, S, 3)).copy()


def make_cache(path, lengths, splits):
    episodes, z = [], []
    for e, (T, split) in enumerate(zip(lengths, splits)):
        z.append((e * 50 + torch.arange(T + 1, dtype=torch.float32))[:, None].expand(T + 1, D))
        episodes.append({"source": str(path), "kind": "demo", "name": f"demo_{e}", "split": split,
                         "length": T, "success": True, "success_step": -1})
    lengths = torch.tensor(lengths)
    return {"encoder_ckpt": None, "episodes": episodes, "z": torch.cat(z),
            "z_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths + 1, 0)])}


def test_images_align_with_latents(tmp_path):
    path = tmp_path / "d.hdf5"
    lengths = (5, 7, 4)
    make_h5(path, lengths)
    with h5py.File(path, "r") as f:
        fr = episode_frames(f["data/demo_1"])
    assert fr.shape == (8, 2, 3, S, S)
    assert fr[-1, 0, 0, 0, 0] == 50 + 7                      # last frame is next_obs[T - 1]

    cache = make_cache(path, lengths, ("train", "val", "train"))
    data = LatentImageData(cache, "train", stride=2, progress=False)
    assert len(data) == 3 + 3                                 # frames 0,2,4 of 6 and 0,2,4 of 5
    b = data.get(torch.arange(len(data)))
    assert torch.equal(b["images"][:, 0, 0, 0, 0].float(), b["z"][:, 0])        # agent pixel == z value
    assert torch.equal(b["images"][:, 1, 0, 0, 0].float(), b["z"][:, 0] + 120)  # wrist camera
    assert LatentImageData(cache, "val", progress=False).images.shape[0] == 8


def test_dream_regrounds_on_real_latents():
    dyn = LatentDynamicsEnsemble(DynamicsConfig(latent_dim=D, action_dim=3, ensemble_size=2, hidden_dim=16))
    z_real = torch.randn(11, D)
    actions = torch.randn(10, 3)
    z_hat, since = dream(dyn, z_real, actions, start=1, length=9, reground=4)
    assert z_hat.shape == (2, 10, D)
    assert since.tolist() == [0, 1, 2, 3, 4, 1, 2, 3, 4, 1]
    # zero-initialised dynamics copies its starting latent: the grounding latents at steps 1, 5, 9
    assert torch.allclose(z_hat[0, :5], z_real[1].expand(5, D))
    assert torch.allclose(z_hat[0, 5:9], z_real[5].expand(4, D))
    assert torch.allclose(z_hat[0, 9], z_real[9])
    open_loop, since = dream(dyn, z_real, actions, start=0, length=10, reground=0)
    assert since.tolist() == list(range(11))
