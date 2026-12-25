import numpy as np
import pytest

from pcell import make_env, ENV_NAMES, sample_trajectories
from pcell.oracle import BayesOracle


@pytest.mark.parametrize("name", ENV_NAMES)
def test_transition_tensor_rows(name):
    env = make_env(name)
    P = env.P
    assert P.shape == (env.A, env.S, env.S)
    assert np.allclose(P.sum(-1), 1.0)
    assert (P >= 0).all()


@pytest.mark.parametrize("name", ENV_NAMES)
def test_simulator_matches_transition_tensors(name):
    """Empirical transition frequencies of env.step vs the exact P[a] (all valid s, all a)."""
    env = make_env(name)
    rng = np.random.default_rng(0)
    n = 2000
    vs = np.flatnonzero(env.valid)
    s = np.repeat(np.tile(vs, env.A), n)
    a = np.repeat(np.repeat(np.arange(env.A), len(vs)), n)
    s2 = env.step(s, a, rng)
    counts = np.zeros((env.A, env.S, env.S))
    np.add.at(counts, (a, s, s2), 1.0)
    emp = counts[:, vs] / n
    err = np.abs(emp - env.P[:, vs]).max()
    assert err < 0.025, err
    # slip mass: probability of executing the no-op successor where it differs from succ
    diff = env.succ[:, vs] != env.noop[vs][None]
    p_noop = emp[np.arange(env.A)[:, None], np.arange(len(vs))[None], env.noop[vs][None].repeat(env.A, 0)]
    assert abs(p_noop[diff].mean() - env.slip) < 0.01


@pytest.mark.parametrize("name", ENV_NAMES)
def test_emissions(name):
    env = make_env(name, sigma=0.05)
    rng = np.random.default_rng(1)
    vs = np.flatnonzero(env.valid)
    s = np.repeat(vs, 400)
    o = env.observe(s, rng).reshape(len(vs), 400)
    assert np.abs(o.mean(1) - env.mu[vs]).max() < 0.03
    assert abs(o.std(1).mean() - 0.05) < 0.005


@pytest.mark.parametrize("name", ENV_NAMES)
def test_sparse_push_equals_dense(name):
    env = make_env(name)
    orc = BayesOracle(env)
    rng = np.random.default_rng(2)
    b = rng.random((50, env.S)) * env.valid
    b /= b.sum(1, keepdims=True)
    a = rng.integers(0, env.A, 50)
    assert np.allclose(orc.push(b, a), orc.push_dense(b, a))


def test_ring_aliasing_and_goal():
    env = make_env("ring")
    assert env.S == 24 and env.A == 3
    assert np.isclose(env.mu.max(), 1.0) and np.argmax(env.mu) == 0
    xl = env.meta["x_local"]
    assert 0.55 < env.mu[xl] < 0.65 and env.mu[xl] > env.mu[xl - 1] and env.mu[xl] > env.mu[xl + 1]
    assert 8 <= xl <= 16                      # roughly opposite the global maximum
    cnt = (np.abs(env.mu[:, None] - env.mu[None, :]) < 2 * env.sigma).sum(1)
    assert (cnt >= 3).mean() > 0.75   # most intensities produced by >= 3 positions


def test_arena_geometry():
    env = make_env("arena")
    assert env.S == 196 and env.A == 3 and env.valid.sum() == 192
    assert np.isclose(env.mu[env.valid].max(), 1.0)
    assert env.goal.sum() == 4 and np.allclose(env.mu[env.goal], 1.0)
    los = env.meta["line_of_sight"]
    assert (~los[env.valid]).sum() > 0          # occluder casts a shadow
    # (2,3) heading east: the wall at x=3.5 blocks both movement and sight
    s = np.ravel_multi_index((3, 3, 0), (7, 7, 4))
    assert env.succ[0, s] == s and np.isclose(env.mu[s], env.meta["ambient"])


def test_lamp_dynamics():
    env = make_env("lamp")
    assert env.S == 256 and env.A == 4
    f = env.factors(np.arange(env.S))
    s2 = env.succ[3]
    f2 = env.factors(s2)
    at_switch = f["x"] == env.meta["switch"]
    assert (f2["lamp"][at_switch] != f["lamp"][at_switch]).all()
    assert (f2["lamp"][~at_switch] == f["lamp"][~at_switch]).all()
    for a in range(env.A):           # phase always advances by one, also on a slip
        assert (env.factors(env.succ[a])["phase"] == (f["phase"] + 1) % 8).all()
    assert (env.factors(env.noop)["phase"] == (f["phase"] + 1) % 8).all()
    d = sample_trajectories(env, 1000, 64, np.random.default_rng(3))
    lamp = env.factors(d["states"])["lamp"]
    toggled = (np.diff(lamp, axis=1) != 0).any(1).mean()
    assert toggled > 0.3
