"""Tests for the v2 ring method comparison (ring_methods, ring_eval, ring_tasks)."""
import itertools

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from pcell.envs import sample_trajectories
from pcell.planning import run_episodes, RingClimber, RandomController
from pcell.ring_methods import (build_method, param_counts, expected_param_counts, w2_sorted_1d,
                                sliced_w2, grouped_w2, METHODS)
from pcell.ring_eval import ring_env, oracle_env_for, parse_shift, effective_rank, _repeat_push
from pcell.oracle import BayesOracle
from pcell.ring_tasks import run_task, DARK_WINDOW, task_success

CONFIGS = [("eop", dict(d=2)), ("eop", dict(d=16)), ("B", dict(Dp=4)), ("C", dict(Dh=2, Dp=4)),
           ("C", dict(Dh=0, Dp=4)), ("D", dict(Dh=2, Dz=1, Dp=4)), ("E", dict(Dh=8, Dz=4, Dp=16)),
           ("F", dict(Dh=0, Dz=2, Dp=1)), ("G", dict(Dh=4, Dz=1, Dp=8))]


@pytest.fixture(scope="module")
def env():
    return ring_env()


@pytest.fixture(scope="module")
def batch(env):
    d = sample_trajectories(env, 8, 20, np.random.default_rng(0))
    return torch.as_tensor(d["obs"], dtype=torch.float32), torch.as_tensor(d["actions"])


# ------------------------------------------------------------------ optimal transport
def test_sorted_w2_equals_bruteforce_assignment():
    rng = np.random.default_rng(1)
    for n in (1, 3, 6, 40):
        x, y = rng.normal(size=n), rng.normal(2, 3, size=n) ** 3
        cost = (x[:, None] - y[None, :]) ** 2
        r, c = linear_sum_assignment(cost)
        brute = cost[r, c].mean()
        got = float(w2_sorted_1d(torch.tensor(x), torch.tensor(y)))
        assert got == pytest.approx(brute, rel=1e-10, abs=1e-12)
        if n <= 6:   # exhaustive permutations as a second reference
            best = min(np.mean((x - y[list(p)]) ** 2) for p in itertools.permutations(range(n)))
            assert got == pytest.approx(best, rel=1e-10, abs=1e-12)


def test_sliced_w2_identical_zero_and_grows_with_shift():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(500, 4, generator=g)
    assert float(sliced_w2(x, x.clone(), n_proj=64, generator=g)) < 1e-10
    prev = 0.0
    for s in (0.25, 0.5, 1.0, 2.0):
        th = torch.randn(4, 256, generator=torch.Generator().manual_seed(1))
        th = th / th.norm(dim=0, keepdim=True)
        v = float(sliced_w2(x, x + s * torch.tensor([1.0, -1.0, 0.5, 0.0]), theta=th))
        assert v > prev
        prev = v
    # Dz = 1 path is the exact sorted W2
    a, b = torch.randn(50, 1), torch.randn(50, 1) + 1
    assert float(sliced_w2(a, b)) == pytest.approx(float(w2_sorted_1d(a[:, 0], b[:, 0])))
    # scale_by_dim: shift-only W2^2 equals ||shift||^2 in expectation over directions
    shift = torch.tensor([1.0, 2.0, 0.0, -1.0])
    th = torch.randn(4, 20000, generator=torch.Generator().manual_seed(2))
    th = th / th.norm(dim=0, keepdim=True)
    assert float(sliced_w2(x, x + shift, theta=th)) == pytest.approx(float(shift.pow(2).sum()), rel=0.05)


def test_grouped_w2_is_mean_over_groups():
    x, y = torch.randn(30, 1), torch.randn(30, 1)
    g = torch.tensor([0, 1, 2] * 10)
    ref = np.mean([float(w2_sorted_1d(x[g == k, 0], y[g == k, 0])) for k in range(3)])
    assert float(grouped_w2(x, y, g)) == pytest.approx(ref)


# ------------------------------------------------------------------ parameter counts
@pytest.mark.parametrize("method,kw", CONFIGS)
def test_param_counts_match_closed_form(env, method, kw):
    m = build_method(method, env, **kw)
    assert param_counts(m) == expected_param_counts(method, **kw)


def test_known_param_counts(env):
    assert param_counts(build_method("E", env, Dh=2, Dz=1, Dp=4)) == dict(n_params=68, n_params_probe=13, n_params_total=81)
    assert param_counts(build_method("D", env, Dh=8, Dz=4, Dp=16))["n_params"] == 656
    assert param_counts(build_method("C", env, Dh=2, Dp=4))["n_params"] == 43
    assert param_counts(build_method("B", env, Dp=4))["n_params"] == 25
    assert param_counts(build_method("eop", env, d=16))["n_params"] == 1378   # pcell v1 'cell' d=16


# ------------------------------------------------------------------ interface consistency
@pytest.mark.parametrize("method,kw", CONFIGS)
def test_online_matches_filter_and_losses_finite(env, batch, method, kw):
    torch.manual_seed(0)
    m = build_method(method, env, **kw)
    o, a = batch
    loss, info = m.loss(o, a)
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        L = m.filter(o, a)[0]
        st = m.online_init(o.shape[0])
        for t in range(o.shape[1]):
            st, lat = m.online_step(st, o[:, t], None if t == 0 else a[:, t - 1])
            assert torch.allclose(lat, L[:, t], atol=1e-5), (method, t)
        assert m.rollout_mean(L[:, 5], a[:, 5:12]).shape == (o.shape[0], 7)


@pytest.mark.parametrize("method,kw", CONFIGS)
def test_missing_observation_path_equals_open_loop_rollout(env, batch, method, kw):
    """A stretch of missing readings must advance the state exactly like an open-loop rollout:
    the predicted intensity reported by rollout_mean from the last lit latent equals the
    one-step predictions made while dark."""
    torch.manual_seed(0)
    m = build_method(method, env, **kw)
    o, a = batch
    with torch.no_grad():
        st = m.online_init(o.shape[0])
        for t in range(6):
            st, lat = m.online_step(st, o[:, t], None if t == 0 else a[:, t - 1])
        lat0 = lat
        fut = a[:, 5:10]
        ref = m.rollout_mean(lat0, fut)                       # predictions of o_6..o_10
        preds = []
        for j in range(5):
            # prediction of the next reading from the current latent (one-step rollout)
            preds.append(m.rollout_mean(lat, fut[:, j:j + 1])[:, 0])
            st, lat = m.online_step(st, None, fut[:, j])
        assert torch.allclose(torch.stack(preds, 1), ref, atol=1e-5), method


def test_eop_missing_observation_skips_inference(env, batch):
    m = build_method("eop", env, d=4)
    o, a = batch
    with torch.no_grad():
        st, h = m.online_step(None, o[:, 0], None)
        st2, h2 = m.online_step(st, None, a[:, 0])
        assert torch.allclose(h2, m.trans(h, a[:, 0]))


def test_jepa_stopgrad_cuts_target_path(env, batch):
    o, a = batch
    for sg, expect_zero in ((True, True), (False, False)):
        torch.manual_seed(0)
        m = build_method("D", env, Dh=2, Dz=1, Dp=4, stopgrad=sg, lamV=0.0)
        H, Z = m.filter_hz(o, a)
        Zc = Z.detach()
        Zt = Z.detach() if sg else Z
        L = ((m.predict_dz(Zc[:, :-1], H[:, :-1].detach(), a[:, :-1]) - (Zt[:, 1:] - Zc[:, :-1])) ** 2).sum(-1).mean()
        if expect_zero:
            assert not L.requires_grad or all(
                g is None or float(g.abs().sum()) == 0
                for g in torch.autograd.grad(L, list(m.enc.parameters()), allow_unused=True))
        else:
            gs = torch.autograd.grad(L, list(m.enc.parameters()), allow_unused=True)
            assert sum(float(g.abs().sum()) for g in gs if g is not None) > 0


def test_method_letters_set_objective_weights(env):
    w = {m: (build_method(m, env).w_pair, build_method(m, env).lamW, build_method(m, env).lamV) for m in "DEFG"}
    assert w == {"D": (1, 0, 1), "E": (1, 1, 1), "F": (1, 1, 0), "G": (0, 1, 0)}


def test_multistep_training_loss_runs(env, batch):
    o, a = batch
    for meth in ("C", "E"):
        m = build_method(meth, env, Dh=2, Dz=2, Dp=4, train_H=3)
        loss, info = m.loss(o, a)
        assert torch.isfinite(loss)
        loss.backward()


# ------------------------------------------------------------------ simulator cloning
def test_cloning_reproduces_simulator(env):
    """Stepping a cloned state with the same rng stream reproduces the original transition and
    reading exactly; the cloned outcome distribution matches P[a][s]; the exact expected next
    intensity used by the counterfactual test equals P[a]^k mu."""
    rng = np.random.default_rng(3)
    d = sample_trajectories(env, 4, 10, rng)
    s_t = d["states"][:, 4]
    g1, g2 = np.random.default_rng(9), np.random.default_rng(9)
    a = np.array([0, 1, 2, 2])
    s1 = env.step(s_t, a, g1); o1 = env.observe(s1, g1)
    s2 = env.step(s_t.copy(), a, g2); o2 = env.observe(s2, g2)
    assert np.array_equal(s1, s2) and np.array_equal(o1, o2)
    n = 40000
    for act in range(3):
        s = np.full(n, 5)
        nxt = env.step(s, np.full(n, act), np.random.default_rng(act))
        freq = np.bincount(nxt, minlength=env.S) / n
        assert np.abs(freq - env.P[act][5]).max() < 0.01
    oracle = BayesOracle(env)
    one = np.zeros((1, env.S)); one[0, 5] = 1.0
    for act in range(3):
        for k in (1, 5):
            ref = one @ np.linalg.matrix_power(env.P[act], k) @ env.mu
            assert float((_repeat_push(oracle, one, np.array([act]), k) @ env.mu)[0]) == pytest.approx(float(ref[0]))


# ------------------------------------------------------------------ environments / tasks
def test_ring_variants(env):
    e = ring_env(scale=0.8)
    assert np.allclose(e.mu, 0.8 * env.mu)
    assert e.goal.argmax() == env.goal.argmax()
    assert oracle_env_for(ring_env(sigma=0.0)).sigma == pytest.approx(1e-3)
    assert oracle_env_for(env) is env
    base = dict(sigma=0.05, slip=0.05, scale=1.0)
    assert parse_shift("slip=0.15", base) == ("slip=0.15", dict(sigma=0.05, slip=0.15, scale=1.0))
    assert parse_shift("none", base)[0] == "none"


def test_effective_rank():
    rng = np.random.default_rng(0)
    assert effective_rank(rng.normal(size=(20000, 4))) == pytest.approx(4, rel=0.02)
    v = rng.normal(size=(5000, 1))
    assert effective_rank(np.c_[v, 2 * v, -v]) == pytest.approx(1, abs=1e-6)


def test_standard_task_reproduces_pcell_run_episodes(env):
    for make in (lambda: RingClimber(env.sigma), lambda: RandomController(env.A)):
        d1, s1 = run_episodes(env, make(), 30, 60, seed=4)
        d2, s2 = run_task(env, make(), "standard", 30, seed=4)
        assert np.array_equal(s1, s2) and np.array_equal(d1.success.values, d2.success.values)


def test_darkness_task_blanks_readings(env):
    class Recorder:
        name = "rec"

        def reset(self, n, rng):
            self.n, self.seen = n, []

        def act(self, o, t, states=None):
            self.seen.append(o is None)
            return np.ones(self.n, int)     # stay

    r = Recorder()
    run_task(env, r, "darkness", 5, seed=0)
    lo, hi = DARK_WINDOW
    assert r.seen == [lo <= t <= hi for t in range(40)]
    # success window: holding x=0 from step 8 on succeeds; reaching it only at step 36 does not
    st = np.full((2, 41), 3)
    st[0, 8:13] = 0
    st[1, 36:41] = 0
    succ, steps = task_success(env, st, "darkness")
    assert succ.tolist() == [True, False] and steps[0] == 12
