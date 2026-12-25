import itertools

import numpy as np
import pytest

from pcell import make_env, ENV_NAMES, sample_trajectories
from pcell.oracle import BayesOracle, make_grid, kl_on_grid


@pytest.mark.parametrize("name", ENV_NAMES)
def test_belief_normalisation(name):
    env = make_env(name)
    d = sample_trajectories(env, 64, 40, np.random.default_rng(0))
    orc = BayesOracle(env)
    b, ll = orc.filter(d["obs"], d["actions"])
    assert np.allclose(b.sum(-1), 1.0)
    assert (b >= 0).all()
    assert np.all(b[..., ~env.valid] == 0)
    assert np.isfinite(ll).all()
    # true state keeps non-negligible posterior mass on average
    pt = np.take_along_axis(b, d["states"][..., None], -1)[..., 0]
    assert pt.mean() > 0.2


@pytest.mark.parametrize("name", ENV_NAMES)
def test_predictive_mixture_normalised(name):
    env = make_env(name)
    d = sample_trajectories(env, 16, 60, np.random.default_rng(1))
    orc = BayesOracle(env)
    b, _ = orc.filter(d["obs"], d["actions"])
    grid, w = make_grid(*env.obs_range, 400)
    for out in orc.predictive(b, d["obs"], d["actions"], np.arange(10, 20), kmax=30, grid=grid):
        assert np.allclose(out["b"].sum(1), 1.0)
        assert np.allclose(out["dens_grid"] @ w, 1.0, atol=1e-6)
        assert np.isfinite(out["logp_obs"]).all()


def test_filter_matches_brute_force_enumeration():
    """log p(o_{0:2} | a) from the filter equals the sum over all 24^3 state paths."""
    env = make_env("ring", sigma=0.1)
    d = sample_trajectories(env, 3, 3, np.random.default_rng(2))
    orc = BayesOracle(env)
    _, ll = orc.filter(d["obs"], d["actions"])
    P = env.P
    for i in range(3):
        o, a = d["obs"][i], d["actions"][i]
        lik = 0.0
        for path in itertools.product(range(env.S), repeat=3):
            p = env.init[path[0]]
            for t in range(1, 3):
                p *= P[a[t - 1], path[t - 1], path[t]]
            if p == 0:
                continue
            for t in range(3):
                p *= np.exp(-0.5 * ((o[t] - env.mu[path[t]]) / env.sigma) ** 2) / (env.sigma * np.sqrt(2 * np.pi))
            lik += p
        assert np.isclose(np.log(lik), ll[i].sum(), rtol=1e-9, atol=1e-9)


def test_two_step_predictive_consistency():
    """p(o_{t+2}|o_{0:t}) (k=2) == integral p(o_{t+2}|o_{0:t+1}) p(o_{t+1}|o_{0:t}) do_{t+1}."""
    env = make_env("lamp")
    d = sample_trajectories(env, 1, 12, np.random.default_rng(3))
    orc = BayesOracle(env)
    b, _ = orc.filter(d["obs"], d["actions"])
    t = 8
    a1, a2 = d["actions"][0, t], d["actions"][0, t + 1]
    o2 = d["obs"][0, t + 2]
    bt = b[0, t][None]
    pred1 = orc.push(bt, [a1])
    lp_k2 = orc.mixture_logpdf(orc.push(pred1, [a2]), [o2])[0]
    grid, w = make_grid(-0.6, 1.6, 4001)
    G = len(grid)
    post1, lp1 = orc.update(np.repeat(pred1, G, 0), grid)
    lp2 = orc.mixture_logpdf(orc.push(post1, np.full(G, a2)), np.full(G, o2))
    integral = np.sum(w * np.exp(lp1 + lp2))
    assert np.isclose(np.log(integral), lp_k2, atol=1e-6)


def test_kl_on_grid_zero_for_identical():
    grid, w = make_grid(-1, 2, 300)
    p = np.exp(-0.5 * ((grid - 0.5) / 0.1) ** 2)[None]
    logq = np.log(p / (p @ w)[:, None])
    assert abs(kl_on_grid(p, logq, w)[0]) < 1e-10
