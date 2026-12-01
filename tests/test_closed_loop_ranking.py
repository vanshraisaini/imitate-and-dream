import numpy as np
import pytest

from scripts.world_model.closed_loop_ranking import choose, method_names


def g_from_scores(scores):
    """(K, M) per-member chunk scores -> g_imag (K, M, H + 1) whose max over steps 1..H is that score."""
    s = np.asarray(scores, dtype=float)
    g = np.zeros((*s.shape, 17))
    g[:, :, 5] = s
    return g


def test_lambda_zero_picks_highest_mean():
    g = g_from_scores([[0.2, 0.2], [0.9, 0.1], [0.4, 0.4]])  # means 0.2, 0.5, 0.4
    k, info = choose(g, lam=0.0)
    assert k == 1 and not info["fallback"]


def test_uncertainty_penalty_changes_the_pick():
    g = g_from_scores([[0.2, 0.2], [0.9, 0.1], [0.4, 0.4]])  # candidate 1 has sigma 0.4
    k, _ = choose(g, lam=1.0)
    assert k == 2


def test_fallback_returns_default_candidate():
    g = g_from_scores([[0.1, 0.1], [0.9, 0.5]])            # best is 1, sigma 0.2
    k, info = choose(g, lam=0.0, tau=0.1)
    assert k == 0 and info["fallback"] and info["best"] == 1
    k, info = choose(g, lam=0.0, tau=0.3)
    assert k == 1 and not info["fallback"]


def test_score_variants_and_current_frame_ignored():
    g = np.zeros((2, 3, 17))
    g[0, :, 0] = 1.0           # current latent: never counts
    g[1, :, -1] = 0.5          # final step
    assert choose(g, 0.0, score="max")[0] == 1
    assert choose(g, 0.0, score="final")[0] == 1
    with pytest.raises(ValueError):
        choose(g, 0.0, score="nope")


def test_method_names():
    assert method_names([0.0, 1.0, 0.5]) == ["default", "rank_l0", "rank_l1", "rank_l0.5"]


def test_method_names_with_random_control():
    assert method_names([0.0], random=True) == ["default", "rank_l0", "random"]
