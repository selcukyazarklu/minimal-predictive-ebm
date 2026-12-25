"""v2.1: EOP latent-displacement regularisers (pointwise and action-conditioned W2)."""
import torch
from pcell.ring_eval import ring_env
from pcell.ring_methods import build_method
from pcell.envs import sample_trajectories
import numpy as np


def _batch(env, n=8, T=20, seed=0):
    d = sample_trajectories(env, n, T, np.random.default_rng(seed))
    return torch.as_tensor(d["obs"], dtype=torch.float32), torch.as_tensor(d["actions"], dtype=torch.long)


def test_zero_weights_match_base_loss():
    env = ring_env()
    obs, act = _batch(env)
    torch.manual_seed(0); m0 = build_method("eop", env, d=4)
    torch.manual_seed(0); m1 = build_method("eop", env, d=4, eop_lamP=0.0, eop_lamW=0.0)
    l0, _ = m0.loss(obs, act); l1, _ = m1.loss(obs, act)
    assert torch.allclose(l0, l1)


def test_regularisers_finite_and_differentiable():
    env = ring_env()
    obs, act = _batch(env)
    for kw in (dict(eop_lamP=1.0), dict(eop_lamW=1.0), dict(eop_lamP=1.0, eop_lamW=1.0)):
        torch.manual_seed(0); m = build_method("eop", env, d=1, **kw)
        loss, info = m.loss(obs, act)
        assert torch.isfinite(loss)
        loss.backward()
        g = sum(p.grad.abs().sum() for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(g) and g > 0
        assert info["L_W"] <= info["L_P"] + 1e-6  # exact for d=1: W2^2 <= pointwise (identity coupling is feasible)
