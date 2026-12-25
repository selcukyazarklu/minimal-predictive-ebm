"""Exact Bayes-filter oracle for the discrete POMDPs (numpy, float64, vectorised over batch).

Index conventions follow :mod:`pcell.envs`: ``b_t`` is the posterior after ``o_t``;
the k-step predictive at origin t uses actions ``a_t .. a_{t+k-1}``::

    b_{t+k|t} = b_t P[a_t] ... P[a_{t+k-1}],
    p(o_{t+k} | o_{0:t}, a_{0:t+k-1}) = sum_s b_{t+k|t}(s) N(o; mu_s, sigma^2).
"""
from __future__ import annotations

import numpy as np

LOG2PI = np.log(2 * np.pi)


def make_grid(lo: float, hi: float, G: int = 200):
    """Uniform quadrature grid with trapezoid weights. Returns (grid (G,), weights (G,))."""
    grid = np.linspace(lo, hi, G)
    dg = (hi - lo) / (G - 1)
    w = np.full(G, dg)
    w[0] = w[-1] = dg / 2
    return grid, w


class BayesOracle:
    """Exact forward filter / predictive densities for a :class:`~pcell.envs.DiscretePOMDP`."""

    def __init__(self, env):
        self.env = env
        self.S, self.A = env.S, env.A
        self.mu = env.mu
        self.sigma = env.sigma
        self.slip = env.slip
        self.succ = env.succ
        self.noop = env.noop

    # ---------------------------------------------------------------- transitions
    def push(self, b: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """One exact prediction step: rows of ``b`` (N,S) times P[actions[n]]. Sparse/bincount."""
        b = np.asarray(b, np.float64)
        N, S = b.shape
        off = (np.arange(N) * S)[:, None]
        flat = b.ravel()
        out = (1.0 - self.slip) * np.bincount((self.succ[np.asarray(actions)] + off).ravel(),
                                              weights=flat, minlength=N * S)
        if self.slip > 0:
            out += self.slip * np.bincount((self.noop[None, :] + off).ravel(), weights=flat,
                                           minlength=N * S)
        return out.reshape(N, S)

    def push_dense(self, b, actions):
        """Reference implementation with the dense tensors (slow; used in tests)."""
        P = self.env.P
        return np.einsum("ns,nst->nt", b, P[np.asarray(actions)])

    # ---------------------------------------------------------------- emissions
    def obs_loglik(self, o: np.ndarray) -> np.ndarray:
        """log N(o_n; mu_s, sigma^2) for all states: (N,) -> (N,S)."""
        o = np.asarray(o, np.float64)
        z = (o[:, None] - self.mu[None, :]) / self.sigma
        return -0.5 * z ** 2 - np.log(self.sigma) - 0.5 * LOG2PI

    def mixture_logpdf(self, b: np.ndarray, o: np.ndarray) -> np.ndarray:
        """log sum_s b(s) N(o; mu_s, sigma^2) for each row: (N,S),(N,) -> (N,)."""
        ll = self.obs_loglik(o)
        with np.errstate(divide="ignore"):
            lb = np.log(b)
        x = lb + ll
        m = x.max(1, keepdims=True)
        return (m + np.log(np.exp(x - m).sum(1, keepdims=True)))[:, 0]

    def gauss_on_grid(self, grid: np.ndarray) -> np.ndarray:
        """N(g; mu_s, sigma^2) matrix (S, G)."""
        z = (grid[None, :] - self.mu[:, None]) / self.sigma
        return np.exp(-0.5 * z ** 2) / (self.sigma * np.sqrt(2 * np.pi))

    def mixture_on_grid(self, b: np.ndarray, grid: np.ndarray, Ng: np.ndarray | None = None):
        """Predictive density evaluated on a grid: (N,S) -> (N,G)."""
        Ng = self.gauss_on_grid(grid) if Ng is None else Ng
        return b @ Ng

    def mean(self, b):
        return b @ self.mu

    # ---------------------------------------------------------------- filtering
    def filter(self, obs: np.ndarray, actions: np.ndarray, init: np.ndarray | None = None):
        """Forward filtering.  obs, actions: (B,T).

        Returns ``beliefs`` (B,T,S) (posterior after o_t, rows sum to 1) and ``loglik`` (B,T) with
        ``loglik[:, t] = log p(o_t | o_{0:t-1}, a_{0:t-1})`` (exact one-step predictive).
        """
        obs = np.asarray(obs, np.float64)
        actions = np.asarray(actions)
        B, T = obs.shape
        b = np.tile(self.env.init if init is None else init, (B, 1)).astype(np.float64)
        beliefs = np.empty((B, T, self.S))
        loglik = np.empty((B, T))
        for t in range(T):
            if t > 0:
                b = self.push(b, actions[:, t - 1])
            b, loglik[:, t] = self.update(b, obs[:, t])
            beliefs[:, t] = b
        return beliefs, loglik

    def update(self, b_prior: np.ndarray, o: np.ndarray):
        """Bayes update with observation o: returns (posterior (N,S), log p(o | prior))."""
        ll = self.obs_loglik(o)
        m = ll.max(1, keepdims=True)
        w = b_prior * np.exp(ll - m)
        z = w.sum(1, keepdims=True)
        return w / z, (np.log(z) + m)[:, 0]

    def exact_nll(self, obs, actions) -> np.ndarray:
        """Exact negative log-likelihood of each sequence, -log p(o_{0:T-1} | a): (B,)."""
        return -self.filter(obs, actions)[1].sum(1)

    # ---------------------------------------------------------------- k-step prediction
    def predictive_beliefs(self, b: np.ndarray, future_actions: np.ndarray):
        """Open-loop state predictions b_{t+k|t} for k = 1..K.  (N,S),(N,K) -> (N,K,S)."""
        future_actions = np.asarray(future_actions)
        N, K = future_actions.shape
        out = np.empty((N, K, self.S))
        for k in range(K):
            b = self.push(b, future_actions[:, k])
            out[:, k] = b
        return out

    def predictive(self, beliefs, obs, actions, t_idx, kmax=30, grid=None):
        """Generator over k = 1..kmax for origins ``t_idx`` of every trajectory.

        Yields dict(k, logp_obs (N,), mean (N,), b (N,S), dens_grid (N,G) or None), N = B*len(t_idx),
        ordered trajectory-major (n = b*len(t_idx) + i).
        """
        B, T = obs.shape
        t_idx = np.asarray(t_idx)
        if t_idx.max() + kmax > T - 1:
            raise ValueError("t_idx + kmax exceeds trajectory length")
        b = beliefs[:, t_idx].reshape(-1, self.S)
        fut = actions[:, t_idx[:, None] + np.arange(kmax)[None]].reshape(-1, kmax)
        tgt = obs[:, t_idx[:, None] + np.arange(1, kmax + 1)[None]].reshape(-1, kmax)
        Ng = self.gauss_on_grid(grid) if grid is not None else None
        for k in range(1, kmax + 1):
            b = self.push(b, fut[:, k - 1])
            yield dict(k=k, b=b, logp_obs=self.mixture_logpdf(b, tgt[:, k - 1]), mean=b @ self.mu,
                       dens_grid=(b @ Ng) if Ng is not None else None)


def kl_on_grid(p: np.ndarray, logq: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Quadrature KL(p || q) per row.  ``p`` (N,G) density values (renormalised on the grid here),
    ``logq`` (N,G) normalised log-density of q on the same grid, ``w`` (G,) quadrature weights."""
    p = p / (p @ w)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(p > 0, p * (np.log(p) - logq), 0.0)
    return term @ w
