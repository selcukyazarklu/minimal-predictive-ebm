import numpy as np
import pytest
import torch

from pcell import make_env, build_model, count_params, ENV_NAMES, MODEL_NAMES, sample_trajectories
from pcell.models import _future_windows


def _cell(env_name="ring", **kw):
    torch.manual_seed(0)
    m = build_model("cell", make_env(env_name), **kw).double()
    with torch.no_grad():   # non-trivial head so the gradient test is meaningful
        m.head.W.mul_(8.0)
        m.head.b.normal_(0, 1.0)
    return m


def test_analytic_energy_gradient_matches_autograd():
    m = _cell()
    torch.manual_seed(1)
    h = torch.randn(64, 16, dtype=torch.float64, requires_grad=True)
    o = torch.rand(64, dtype=torch.float64) * 1.2 - 0.1
    nll = -m.head.log_prob(o, h)
    g_auto, = torch.autograd.grad(nll.sum(), h)
    g_ana = m.head.nll_grad(o, h.detach())
    assert torch.allclose(g_auto, g_ana, rtol=1e-9, atol=1e-10)
    # full free energy gradient and the inference update direction
    h0 = torch.randn(64, 16, dtype=torch.float64)
    F = m.free_energy(h, h0, o)
    gF, = torch.autograd.grad(F.sum(), h)
    with torch.no_grad():
        step = m.head.nll_grad(o, h) + m.lam * (h - h0)
    assert torch.allclose(gF, step, rtol=1e-9, atol=1e-10)


def test_inference_step_is_gradient_descent_on_F():
    m = _cell(K=1)
    torch.manual_seed(2)
    h0 = torch.randn(32, 16, dtype=torch.float64) * 0.5
    o = torch.rand(32, dtype=torch.float64)
    h1 = m.infer(h0, m.rbf.phi(o))
    hh = h0.clone().requires_grad_(True)
    gF, = torch.autograd.grad(m.free_energy(hh, h0, o).sum(), hh)
    assert torch.allclose(h1, h0 - m.eta * gF, atol=1e-10)
    # with a small step, K steps decrease F
    with torch.no_grad():
        m.eta_raw.fill_(-6.0)
        m.cfg.K = 5
        hK = m.infer(h0, m.rbf.phi(o))
        assert (m.free_energy(hK, h0, o) <= m.free_energy(h0, h0, o) + 1e-12).all()


def _fine_integral(m, h, n=20001):
    lo, hi = m.rbf.lo, m.rbf.hi
    fine = torch.linspace(lo, hi, n, dtype=torch.float64)
    dx = (hi - lo) / (n - 1)
    B = h.shape[0]
    logp = m.head.log_prob(fine[None, :].expand(B, -1), h[:, None, :].expand(B, n, h.shape[1]))
    return (torch.exp(logp).sum(1) - 0.5 * torch.exp(logp[:, 0]) - 0.5 * torch.exp(logp[:, -1])) * dx


def test_quadrature_normalisation():
    torch.manual_seed(3)
    h = torch.randn(8, 16, dtype=torch.float64)
    m0 = build_model("cell", make_env("ring")).double()        # default-scale head
    assert torch.allclose(_fine_integral(m0, h), torch.ones(8, dtype=torch.float64), atol=1e-3)
    m = _cell()                                               # very sharp head (W x 8)
    assert torch.allclose(_fine_integral(m, h), torch.ones(8, dtype=torch.float64), atol=1e-2)
    from pcell.evaluate import quadrature_error
    assert quadrature_error(m0, h.float()) < 1e-4
    assert torch.allclose(m.head.grid_probs(h).sum(-1), torch.ones(8, dtype=torch.float64))
    # grid log-density agrees with log_prob at the grid points
    lg = m.head.grid_logp(h)
    lp = m.head.log_prob(m.rbf.grid.double()[None].expand(8, -1), h[:, None].expand(8, m.rbf.G, 16))
    assert torch.allclose(lg, lp, atol=1e-6)


@pytest.mark.parametrize("env_name", ENV_NAMES)
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_param_budget_and_shapes(env_name, name):
    env = make_env(env_name)
    m = build_model(name, env)
    n = count_params(m)
    assert n < 5000, (name, n)
    d = sample_trajectories(env, 4, 12, np.random.default_rng(0))
    o = torch.as_tensor(d["obs"], dtype=torch.float32)
    a = torch.as_tensor(d["actions"])
    posts, priors = m.filter(o, a)
    assert posts.shape[:2] == (4, 12) and priors.shape == posts.shape
    if name != "persistence":
        loss, info = m.loss(o, a, H=5)
        assert torch.isfinite(loss)
        loss.backward()


def test_gru_param_count_matched():
    for env_name in ENV_NAMES:
        env = make_env(env_name)
        nc, ng = count_params(build_model("cell", env)), count_params(build_model("gru", env))
        assert abs(ng - nc) / nc < 0.15, (env_name, nc, ng)


def test_vectorised_rollout_loss_matches_loop():
    env = make_env("lamp")
    torch.manual_seed(0)
    m = build_model("cell", env).double()
    d = sample_trajectories(env, 3, 9, np.random.default_rng(1))
    o = torch.as_tensor(d["obs"])
    a = torch.as_tensor(d["actions"])
    H = 4
    loss, info = m.loss(o, a, H=H)
    posts, priors = m.filter(o, a)
    terms = []
    for b in range(3):
        for t in range(9):
            h = posts[b, t]
            for j in range(H):
                if t + j + 1 > 8:
                    break
                h = m.trans(h[None], a[b, t + j][None])[0]
                terms.append(-m.head.log_prob(o[b, t + j + 1][None], h[None])[0])
    roll = torch.stack(terms).mean()
    prior = -m.head.log_prob(o, priors).mean()
    assert torch.allclose(loss, roll + prior, atol=1e-10)
    fa, tg, mk = _future_windows(o, a, H)
    assert torch.equal(fa[1, 2], a[1, 2:6]) and torch.allclose(tg[1, 2], o[1, 3:7])


@pytest.mark.parametrize("name", ["cell", "amortised", "window", "gru", "noinfer"])
def test_online_filter_matches_batch(name):
    env = make_env("ring")
    torch.manual_seed(0)
    m = build_model(name, env).double()
    d = sample_trajectories(env, 5, 20, np.random.default_rng(2))
    o = torch.as_tensor(d["obs"])
    a = torch.as_tensor(d["actions"])
    with torch.no_grad():
        posts, _ = m.filter(o, a)
        st = m.online_init(5)
        for t in range(20):
            st, h = m.online_step(st, o[:, t], a[:, t - 1] if t > 0 else None)
            assert torch.allclose(h.double(), posts[:, t], atol=1e-5), (name, t)
