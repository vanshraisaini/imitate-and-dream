import torch

from models.world_model.latent_dynamics import DynamicsConfig, LatentDynamicsEnsemble, consistency_loss
from scripts.datasets.latent_sequence_dataset import LatentSequenceData

D, A = 8, 3


def make_cache(lengths=(5, 7, 4), splits=("train", "train", "val"), kinds=("demo", "policy", "random")):
    """z of episode e at step t is e * 100 + t in every dim, so indices can be read off the values."""
    episodes, z, actions, progress, aux = [], [], [], [], []
    for e, (T, split, kind) in enumerate(zip(lengths, splits, kinds)):
        z.append((e * 100 + torch.arange(T + 1, dtype=torch.float32))[:, None].expand(T + 1, D))
        actions.append((e * 100 + torch.arange(T, dtype=torch.float32))[:, None].expand(T, A))
        progress.append(torch.linspace(0, 1, T + 1))
        aux.append(torch.zeros(T + 1, 21))
        episodes.append({"source": "x", "kind": kind, "name": f"demo_{e}", "split": split, "length": T,
                         "success": kind != "random", "success_step": -1})
    lengths = torch.tensor(lengths)
    return {
        "encoder_ckpt": None, "episodes": episodes,
        "z": torch.cat(z), "actions": torch.cat(actions), "progress": torch.cat(progress), "aux": torch.cat(aux),
        "z_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths + 1, 0)]),
        "a_offsets": torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, 0)]),
    }


def test_windows_stay_inside_episodes():
    H = 3
    data = LatentSequenceData(make_cache(), "train", H)
    assert len(data) == (5 - H + 1) + (7 - H + 1)
    b = data.get(torch.arange(len(data)))
    t = b["z"][:, 0] % 100
    ep = b["z"][:, 0] // 100
    assert torch.equal(b["z_future"][:, :, 0], b["z"][:, :1] + torch.arange(1, H + 1))      # z_{t+1..t+H}
    assert torch.equal(b["actions"][:, :, 0], b["z"][:, :1] + torch.arange(H))               # a_t..a_{t+H-1}
    assert torch.equal(b["z_prev"][:, 0], torch.where(t == 0, b["z"][:, 0], b["z"][:, 0] - 1))
    assert torch.equal(b["z_future"][:, :, 0] // 100, ep[:, None].expand(-1, H))              # never crosses episodes
    assert b["progress"].shape == (len(data), H + 1)


def test_val_split_and_short_episodes():
    val = LatentSequenceData(make_cache(), "val", 3)
    assert len(val) == 4 - 3 + 1
    assert val.kind_counts() == {"random": 2}
    long_only = LatentSequenceData(make_cache(), "train", 6)  # the 5-step episode is too short
    assert long_only.num_episodes == 1 and len(long_only) == 7 - 6 + 1


def test_untrained_model_is_copy_baseline():
    model = LatentDynamicsEnsemble(DynamicsConfig(latent_dim=D, action_dim=A, ensemble_size=4, hidden_dim=16))
    z = torch.randn(5, D)
    out = model.rollout(z, z, torch.randn(5, 6, A))
    assert out.shape == (4, 5, 6, D)
    assert torch.allclose(out, z[None, :, None].expand_as(out))


def test_bootstrap_weights_mask_members():
    pred = torch.zeros(2, 3, 4, D)
    target = torch.zeros(3, 4, D)
    target[0] = 1.0                                     # only sample 0 has error
    w = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])  # member 1 never sees sample 0
    loss, _ = consistency_loss(pred, target, gamma=1.0, member_weights=w)
    assert torch.isclose(loss, torch.tensor((1 / 3 + 0.0) / 2))


def test_learns_simple_dynamics():
    torch.manual_seed(0)
    model = LatentDynamicsEnsemble(DynamicsConfig(latent_dim=D, action_dim=A, ensemble_size=2,
                                                  hidden_dim=64, num_layers=2))
    W = torch.randn(A, D) * 0.1
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def batch():
        z, a = torch.randn(64, D), torch.randn(64, 4, A)
        target = z[:, None] + torch.cumsum(a @ W, dim=1)  # z_{t+h} = z_t + sum of W a
        return z, a, target

    z, a, target = batch()
    with torch.no_grad():
        start, _ = consistency_loss(model.rollout(z, z, a), target)
    for _ in range(300):
        z, a, target = batch()
        loss, _ = consistency_loss(model.rollout(z, z, a), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    z, a, target = batch()
    with torch.no_grad():
        end, _ = consistency_loss(model.rollout(z, z, a), target)
    assert end < 0.2 * start


def test_layernorm_is_per_member():
    from models.world_model.latent_dynamics import EnsembleLayerNorm
    model = LatentDynamicsEnsemble(DynamicsConfig(latent_dim=D, action_dim=A, ensemble_size=3, hidden_dim=16))
    norms = [m for m in model.trunk if isinstance(m, EnsembleLayerNorm)]
    assert len(norms) == model.cfg.num_layers
    assert norms[0].weight.shape == (3, 1, 16)
    # changing member 1's gain changes only member 1's prediction
    torch.nn.init.normal_(model.out.weight)  # non-zero output layer, so the trunk matters
    z, a = torch.randn(4, D), torch.randn(4, 1, A)
    before = model.rollout(z, z, a)
    with torch.no_grad():
        norms[0].weight[1] += 1.0
    after = model.rollout(z, z, a)
    assert torch.allclose(before[0], after[0]) and torch.allclose(before[2], after[2])
    assert not torch.allclose(before[1], after[1])


def test_old_shared_layernorm_checkpoint_loads(tmp_path):
    """Checkpoints with one (d,) LayerNorm gain/bias shared by all members load with it copied to each."""
    from models.world_model.latent_dynamics import load_dynamics_checkpoint
    from models.world_model.progress_head import ProgressHead
    model = LatentDynamicsEnsemble(DynamicsConfig(latent_dim=D, action_dim=A, ensemble_size=3, hidden_dim=16))
    sd = model.state_dict()
    gain = torch.rand(16)
    for i in (1, 4, 7):                       # the LayerNorms in the trunk
        sd[f"trunk.{i}.weight"], sd[f"trunk.{i}.bias"] = gain, torch.zeros(16)
    path = tmp_path / "old.pt"
    torch.save({"dynamics": sd, "dynamics_config": model.config_dict(), "head_hidden": 8,
                "progress_head": ProgressHead(D, 8).state_dict()}, path)
    loaded, _, _ = load_dynamics_checkpoint(path)
    for i in (1, 4, 7):
        assert torch.equal(loaded.trunk[i].weight[:, 0], gain.expand(3, 16))
