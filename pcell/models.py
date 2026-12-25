"""Energy-based predictive cell and baselines (PyTorch, CPU).

All latent models expose the same interface (used by training, evaluation and planning):

``filter(obs, actions) -> (posts, priors)``  posterior latents h_t (after o_t) and prior latents
    h0_t = T(h_{t-1}, a_{t-1}) (h0_0 = h_init), both (B, T, d).  obs float (B,T), actions long (B,T).
``trans(h, a)``                              one action-conditioned latent step.
``online_init(n)`` / ``online_step(state, o, a_prev)``  incremental filtering for control.
``rollout_mean(h, actions)``                 predicted mean observation along an open-loop plan.

``kind == 'energy'`` models (cell variants, window model) output a normalised density
p(o|h) = exp(-E(o|h)) / Z(h) on the quadrature grid of their :class:`RBFBank`.
``kind == 'gaussian'`` models (GRU, persistence) output a point prediction; their density is
N(pred, s_k^2) with per-horizon scales ``s_k`` fitted on validation data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ("cell", "amortised", "window", "gru", "noaction", "noinfer", "persistence")


def _softplus_inv(y: float) -> float:
    return math.log(math.expm1(y))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- config
@dataclass
class CellConfig:
    n_actions: int = 3
    d: int = 16
    M: int = 32                 # number of RBFs
    G: int = 200                # quadrature grid points
    obs_lo: float = -0.3
    obs_hi: float = 1.3
    rbf_width: float = 1.0      # RBF std in units of centre spacing
    K: int = 3                  # inference steps (0 = no observation correction)
    inference: str = "gradient"  # 'gradient' | 'amortised'
    action_cond: bool = True    # False = one shared transition matrix (action-ablated)
    eta_init: float = 0.5
    lam_init: float = 1.0
    w_init: float = 0.5         # std of W init is w_init / sqrt(d)
    window: int = 8             # window length m (window model only)
    window_hidden: int = 32     # hidden width of the window MLP

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- building blocks
class RBFBank(nn.Module):
    """Fixed Gaussian RBF features phi(o) (M,) and a trapezoid quadrature grid (G,)."""

    def __init__(self, lo=-0.3, hi=1.3, M=32, G=200, width=1.0):
        super().__init__()
        self.lo, self.hi, self.M, self.G = float(lo), float(hi), int(M), int(G)
        self.rbf_sigma = float(width * (hi - lo) / (M - 1))
        centers = torch.linspace(lo, hi, M, dtype=torch.float64)
        grid = torch.linspace(lo, hi, G, dtype=torch.float64)
        dg = (hi - lo) / (G - 1)
        w = torch.full((G,), dg, dtype=torch.float64)
        w[0] = w[-1] = dg / 2
        self.register_buffer("centers", centers.float())
        self.register_buffer("grid", grid.float())
        self.register_buffer("qw", w.float())
        self.register_buffer("logw", w.log().float())
        self.register_buffer("Phi_grid", self.phi(grid.float()))  # (G, M)

    def phi(self, o: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * ((o[..., None] - self.centers) / self.rbf_sigma) ** 2)


class EnergyHead(nn.Module):
    """E(o|h) = -(W h + b) . phi(o);  p(o|h) = exp(-E)/Z(h),  Z by quadrature on the grid."""

    def __init__(self, d: int, rbf: RBFBank, w_init: float = 0.5):
        super().__init__()
        self.rbf = rbf
        self.W = nn.Parameter(torch.randn(rbf.M, d) * w_init / math.sqrt(d))
        self.b = nn.Parameter(torch.zeros(rbf.M))

    def cache(self):
        """Grid-projected parameters (Phi W, Phi b + log w); reuse within one forward pass."""
        Pg = self.rbf.Phi_grid
        return Pg @ self.W, Pg @ self.b + self.rbf.logw

    def grid_logits(self, h, cache=None):
        """log[w_g exp(-E(g|h))] for all grid points g: (..., d) -> (..., G)."""
        Wg, bg = self.cache() if cache is None else cache
        return h @ Wg.T + bg

    def log_Z(self, h, cache=None):
        return torch.logsumexp(self.grid_logits(h, cache), -1)

    def energy(self, o, h, phi_o=None):
        phi_o = self.rbf.phi(o) if phi_o is None else phi_o
        return -((h @ self.W.T + self.b) * phi_o).sum(-1)

    def log_prob(self, o, h, cache=None, phi_o=None):
        """Exact (quadrature-normalised) log p(o|h)."""
        return -self.energy(o, h, phi_o) - self.log_Z(h, cache)

    def grid_probs(self, h, cache=None):
        """Quadrature probability masses w_g p(g|h) (sum to one): (..., G)."""
        return torch.softmax(self.grid_logits(h, cache), -1)

    def grid_logp(self, h, cache=None):
        """Normalised log-density log p(g|h) at the grid points: (..., G)."""
        lg = self.grid_logits(h, cache)
        return lg - self.rbf.logw - torch.logsumexp(lg, -1, keepdim=True)

    def mean_phi(self, h, cache=None):
        """E_{p(.|h)}[phi(o)]: (..., M)."""
        return self.grid_probs(h, cache) @ self.rbf.Phi_grid

    def mean_obs(self, h, cache=None):
        return self.grid_probs(h, cache) @ self.rbf.grid

    def nll_grad(self, o, h, cache=None, phi_o=None):
        """Analytic grad_h[-log p(o|h)] = -W^T (phi(o) - E_p[phi])."""
        phi_o = self.rbf.phi(o) if phi_o is None else phi_o
        return -(phi_o - self.mean_phi(h, cache)) @ self.W


class ActionTransition(nn.Module):
    """h' = tanh(A_a h + c_a): one d x d matrix per action (or one shared if not action_cond)."""

    def __init__(self, d: int, n_actions: int, action_cond: bool = True):
        super().__init__()
        self.d, self.action_cond = d, action_cond
        nA = n_actions if action_cond else 1
        A = torch.empty(nA, d, d)
        for i in range(nA):
            nn.init.orthogonal_(A[i])
        self.A = nn.Parameter(A)
        self.c = nn.Parameter(torch.zeros(nA, d))

    def forward(self, h, a):
        if not self.action_cond:
            return torch.tanh(h @ self.A[0].T + self.c[0])
        nA, d, _ = self.A.shape
        z = (h @ self.A.reshape(nA * d, d).T).reshape(*h.shape[:-1], nA, d)
        idx = a[..., None, None].expand(*a.shape, 1, d)
        z = torch.gather(z, -2, idx).squeeze(-2)
        return torch.tanh(z + self.c[a])


def _future_windows(obs, actions, H):
    """fut_a[b,t,j] = a_{t+j}, tgt[b,t,j] = o_{t+j+1}, mask = (t+j+1 <= T-1).  All (B,T,H)."""
    B, T = obs.shape
    a_pad = F.pad(actions, (0, H))
    o_pad = F.pad(obs, (0, H + 1))
    fut_a = a_pad.unfold(1, H, 1)[:, :T]
    tgt = o_pad[:, 1:].unfold(1, H, 1)[:, :T]
    t = torch.arange(T)[:, None]
    j = torch.arange(H)[None, :]
    mask = (t + j + 1 <= T - 1).to(obs.dtype).expand(B, T, H)
    return fut_a, tgt, mask


# --------------------------------------------------------------------------- energy models
class _EnergyModelBase(nn.Module):
    kind = "energy"

    def _init_common(self, cfg: CellConfig):
        self.cfg = cfg
        self.rbf = RBFBank(cfg.obs_lo, cfg.obs_hi, cfg.M, cfg.G, cfg.rbf_width)
        self.head = EnergyHead(cfg.d, self.rbf, cfg.w_init)
        self.trans = ActionTransition(cfg.d, cfg.n_actions, cfg.action_cond)
        self.h_init = nn.Parameter(torch.zeros(cfg.d))

    # ---- training objective: multi-step open-loop NLL -------------------------
    def loss(self, obs, actions, H=10, prior_weight=1.0):
        posts, priors = self.filter(obs, actions)
        B, T, d = posts.shape
        cache = self.head.cache()
        phi = self.rbf.phi(obs)
        prior_nll = -self.head.log_prob(obs, priors, cache, phi).mean()
        fut_a, tgt, mask = _future_windows(obs, actions, H)
        h = posts.reshape(B * T, d)
        fa, tg, mk = fut_a.reshape(B * T, H), tgt.reshape(B * T, H), mask.reshape(B * T, H)
        nll = []
        for j in range(H):
            h = self.trans(h, fa[:, j])
            nll.append(-self.head.log_prob(tg[:, j], h, cache))
        nll = torch.stack(nll, 1)
        per_k = (nll * mk).sum(0) / mk.sum(0)
        roll = (nll * mk).sum() / mk.sum()
        loss = roll + prior_weight * prior_nll
        return loss, dict(loss=loss.item(), prior_nll=prior_nll.item(), roll_nll=roll.item(),
                          nll_k1=per_k[0].item(), nll_kH=per_k[-1].item())

    # ---- prediction / control ----------------------------------------------------
    def rollout_mean(self, h, actions):
        """Predicted mean observation for k=1..H along open-loop actions (N,H) -> (N,H)."""
        cache = self.head.cache()
        out = []
        for j in range(actions.shape[1]):
            h = self.trans(h, actions[:, j])
            out.append(self.head.mean_obs(h, cache))
        return torch.stack(out, 1)


class PredictiveCell(_EnergyModelBase):
    """Action-conditioned energy-based predictive cell.

    prior:      h0_t = tanh(A_{a_{t-1}} h_{t-1} + c_{a_{t-1}})   (h0_0 = h_init)
    inference:  'gradient'  -- K steps  h <- h + eta [W^T(phi(o_t) - E_{p(.|h)}phi) - lam (h - h0_t)]
                               (exact gradient descent on F(h) = -log p(o_t|h) + lam/2 ||h - h0_t||^2)
                'amortised' -- h = h0 + sigmoid(V z + v) * tanh(U z + u),  z = [h0, phi(o) - E_{p(.|h0)}phi]
                K = 0 disables the observation correction (h_t = h0_t).
    """

    def __init__(self, cfg: CellConfig):
        super().__init__()
        self._init_common(cfg)
        if cfg.inference == "gradient":
            self.eta_raw = nn.Parameter(torch.tensor(_softplus_inv(cfg.eta_init)))
            self.lam_raw = nn.Parameter(torch.tensor(_softplus_inv(cfg.lam_init)))
        elif cfg.inference == "amortised":
            self.U = nn.Linear(cfg.d + cfg.M, cfg.d)
            self.V = nn.Linear(cfg.d + cfg.M, cfg.d)
            nn.init.zeros_(self.U.bias)
            nn.init.zeros_(self.V.bias)
        else:
            raise ValueError(cfg.inference)

    @property
    def eta(self):
        return F.softplus(self.eta_raw)

    @property
    def lam(self):
        return F.softplus(self.lam_raw)

    def infer(self, h0, phi_o, cache=None):
        """Observation correction of a prior latent h0 given phi(o_t)."""
        cfg = self.cfg
        if cfg.K == 0:
            return h0
        cache = self.head.cache() if cache is None else cache
        if cfg.inference == "gradient":
            eta, lam, W = self.eta, self.lam, self.head.W
            h = h0
            for _ in range(cfg.K):
                err = phi_o - self.head.mean_phi(h, cache)       # prediction error in feature space
                h = h + eta * (err @ W - lam * (h - h0))          # = h - eta * grad_h F(h)
            return h
        err = phi_o - self.head.mean_phi(h0, cache)
        z = torch.cat([h0, err], -1)
        return h0 + torch.sigmoid(self.V(z)) * torch.tanh(self.U(z))

    def free_energy(self, h, h0, o, cache=None):
        """F(h) = -log p(o|h) + lam/2 ||h - h0||^2 (for tests / diagnostics)."""
        return -self.head.log_prob(o, h, cache) + 0.5 * self.lam * ((h - h0) ** 2).sum(-1)

    def filter(self, obs, actions, memoryless=False):
        B, T = obs.shape
        cache = self.head.cache()
        phi = self.rbf.phi(obs)
        hi = self.h_init.expand(B, self.cfg.d)
        posts, priors = [], []
        h = hi
        for t in range(T):
            h0 = hi if (t == 0 or memoryless) else self.trans(h, actions[:, t - 1])
            h = self.infer(h0, phi[:, t], cache)
            priors.append(h0)
            posts.append(h)
        return torch.stack(posts, 1), torch.stack(priors, 1)

    # ---- online interface --------------------------------------------------------
    def online_init(self, n):
        return None

    def online_step(self, state, o, a_prev, memoryless=False):
        n = o.shape[0]
        if state is None or memoryless:
            h0 = self.h_init.expand(n, self.cfg.d)
        else:
            h0 = self.trans(state, a_prev)
        h = self.infer(h0, self.rbf.phi(o))
        return h, h


class WindowModel(_EnergyModelBase):
    """Finite-window baseline: an MLP over the last m observations and actions outputs h_t, then
    the same action-gated transition and energy head (no recurrent memory)."""

    def __init__(self, cfg: CellConfig):
        super().__init__()
        self._init_common(cfg)
        m, nA = cfg.window, cfg.n_actions
        self.enc = nn.Sequential(nn.Linear(2 * m + m * nA, cfg.window_hidden), nn.Tanh(),
                                 nn.Linear(cfg.window_hidden, cfg.d), nn.Tanh())

    def window_features(self, obs, actions):
        """(B,T) -> (B,T, 2m + m*nA): last m obs, their validity mask, and the m actions a_{t-m..t-1}."""
        m, nA = self.cfg.window, self.cfg.n_actions
        B, T = obs.shape
        ow = F.pad(obs, (m - 1, 0)).unfold(1, m, 1)
        vw = F.pad(torch.ones_like(obs), (m - 1, 0)).unfold(1, m, 1)
        a1 = F.one_hot(actions[:, :-1], nA).to(obs.dtype)
        a_prev = torch.cat([torch.zeros(B, 1, nA, dtype=obs.dtype), a1], 1)   # a_{t-1} at index t
        aw = F.pad(a_prev, (0, 0, m - 1, 0)).unfold(1, m, 1).reshape(B, T, nA * m)
        return torch.cat([ow, vw, aw], -1)

    def filter(self, obs, actions):
        B, T = obs.shape
        posts = self.enc(self.window_features(obs, actions))
        h0 = self.h_init.expand(B, 1, self.cfg.d)
        priors = torch.cat([h0, self.trans(posts[:, :-1], actions[:, :-1])], 1)
        return posts, priors

    def online_init(self, n):
        return dict(obs=[], act=[])

    def online_step(self, state, o, a_prev, memoryless=False):
        m = self.cfg.window
        state = dict(obs=list(state["obs"]), act=list(state["act"]))
        if a_prev is not None and len(state["obs"]) > 0:
            state["act"].append(a_prev)
        state["obs"].append(o)
        obs = torch.stack(state["obs"][-(m + 1):], 1)
        L = obs.shape[1]
        acts = state["act"][-(L - 1):] if L > 1 else []
        act = torch.stack(acts + [torch.zeros_like(o, dtype=torch.long)], 1)  # last col is a dummy
        h = self.enc(self.window_features(obs, act))[:, -1]
        return state, h


# --------------------------------------------------------------------------- gaussian models
class _GaussianBase(nn.Module):
    kind = "gaussian"

    def _init_scales(self, kmax=30):
        self.register_buffer("s_k", torch.full((kmax,), 0.1))

    def set_scales(self, s_k):
        self.s_k = torch.as_tensor(s_k, dtype=torch.float32).clone()


class GRUBaseline(_GaussianBase):
    """MSE-trained GRU encoder over [o_t, onehot(a_{t-1})], action-conditioned latent rollout
    h' = tanh(A_a h + c_a), linear point read-out.  Density N(pred, s_k^2)."""

    def __init__(self, n_actions: int, d: int):
        super().__init__()
        self.n_actions, self.d = n_actions, d
        self.gru = nn.GRU(1 + n_actions, d, batch_first=True)
        self.trans = ActionTransition(d, n_actions, True)
        self.readout = nn.Linear(d, 1)
        self.h_init = nn.Parameter(torch.zeros(d))
        self._init_scales()

    def _inputs(self, obs, actions):
        B, T = obs.shape
        a1 = F.one_hot(actions[:, :-1], self.n_actions).to(obs.dtype)
        a_prev = torch.cat([torch.zeros(B, 1, self.n_actions, dtype=obs.dtype), a1], 1)
        return torch.cat([obs[..., None], a_prev], -1)

    def filter(self, obs, actions):
        B, T = obs.shape
        h0 = self.h_init.expand(1, B, self.d).contiguous()
        posts, _ = self.gru(self._inputs(obs, actions), h0)
        priors = torch.cat([self.h_init.expand(B, 1, self.d), self.trans(posts[:, :-1], actions[:, :-1])], 1)
        return posts, priors

    def point(self, h):
        return self.readout(h).squeeze(-1)

    def loss(self, obs, actions, H=10, prior_weight=1.0):
        posts, priors = self.filter(obs, actions)
        B, T, d = posts.shape
        prior_mse = ((self.point(priors) - obs) ** 2).mean()
        fut_a, tgt, mask = _future_windows(obs, actions, H)
        h = posts.reshape(B * T, d)
        fa, tg, mk = fut_a.reshape(B * T, H), tgt.reshape(B * T, H), mask.reshape(B * T, H)
        se = []
        for j in range(H):
            h = self.trans(h, fa[:, j])
            se.append((self.point(h) - tg[:, j]) ** 2)
        se = torch.stack(se, 1)
        per_k = (se * mk).sum(0) / mk.sum(0)
        roll = (se * mk).sum() / mk.sum()
        loss = roll + prior_weight * prior_mse
        return loss, dict(loss=loss.item(), prior_mse=prior_mse.item(), roll_mse=roll.item(),
                          mse_k1=per_k[0].item(), mse_kH=per_k[-1].item())

    def rollout_points(self, h, actions):
        out = []
        for j in range(actions.shape[1]):
            h = self.trans(h, actions[:, j])
            out.append(self.point(h))
        return torch.stack(out, 1)

    rollout_mean = rollout_points

    def online_init(self, n):
        return None

    def online_step(self, state, o, a_prev, memoryless=False):
        n = o.shape[0]
        o = o.to(self.h_init.dtype)
        if state is None:
            h = self.h_init.expand(n, self.d)
            a = torch.zeros(n, self.n_actions, dtype=o.dtype)
        else:
            h = state
            a = F.one_hot(a_prev, self.n_actions).to(o.dtype)
        x = torch.cat([o[:, None], a], -1)[:, None]
        _, hn = self.gru(x, h[None].contiguous())
        return hn[0], hn[0]


class Persistence(_GaussianBase):
    """Persistence baseline: o_{t+k} ~ N(o_t, s_k^2).  The 'latent' is o_t itself (B,T,1)."""

    def __init__(self):
        super().__init__()
        self._init_scales()
        self.d = 1

    def filter(self, obs, actions):
        return obs[..., None], obs[..., None]

    def rollout_points(self, h, actions):
        return h[:, :1].expand(h.shape[0], actions.shape[1])

    def online_init(self, n):
        return None

    def online_step(self, state, o, a_prev, memoryless=False):
        return o[:, None], o[:, None]


# --------------------------------------------------------------------------- factory
def _gru_params(n_actions, d):
    return 3 * (d * (1 + n_actions) + d * d + 2 * d) + n_actions * (d * d + d) + (d + 1) + d


def build_model(name: str, env=None, n_actions: int | None = None, d: int = 16, K: int = 3,
                obs_range=None, **cfg_kw) -> nn.Module:
    """Construct a model by name: cell | amortised | window | gru | noaction | noinfer | persistence.

    ``env`` (a DiscretePOMDP) supplies n_actions and obs_range when given.  Extra keyword args go
    to :class:`CellConfig` (e.g. M, G, rbf_width, eta_init, lam_init, window).  The GRU hidden size
    is chosen so that its parameter count matches the default 'cell' with the same d.
    """
    if env is not None:
        n_actions = env.A
        obs_range = env.obs_range
    lo, hi = obs_range if obs_range is not None else (-0.3, 1.3)
    base = dict(n_actions=n_actions, d=d, K=K, obs_lo=lo, obs_hi=hi)
    base.update(cfg_kw)
    if name == "cell":
        return PredictiveCell(CellConfig(**base))
    if name == "amortised":
        return PredictiveCell(CellConfig(**{**base, "inference": "amortised"}))
    if name == "noaction":
        return PredictiveCell(CellConfig(**{**base, "action_cond": False}))
    if name == "noinfer":
        return PredictiveCell(CellConfig(**{**base, "K": 0}))
    if name == "window":
        return WindowModel(CellConfig(**base))
    if name == "gru":
        target = count_params(PredictiveCell(CellConfig(**base)))
        dg = min(range(2, 65), key=lambda x: abs(_gru_params(n_actions, x) - target))
        return GRUBaseline(n_actions, dg)
    if name == "persistence":
        return Persistence()
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
