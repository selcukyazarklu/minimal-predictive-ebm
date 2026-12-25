"""Ring method comparison (pcell v2): uniform evaluations for every method in :mod:`pcell.ring_methods`.

All functions return tidy pandas DataFrames.  Test data = the fixed pcell held-out set
(512 trajectories x 100 steps, seed ``TEST_SEED``), prediction origins t in [20, 70).

* :func:`ring_env` / :func:`parse_shift` / :func:`oracle_env_for` -- ring variants (noise, slip,
  light-intensity scale) and the oracle's internal environment (sigma >= 1e-3).
* :func:`eval_prediction_v2` -- k-step observation-level prediction (MAE vs realized o_{t+k}, vs the
  true-state mean, vs the oracle predictive mean; KL(oracle || model) on a grid).
* :func:`latent_metrics` -- design note E_H (raw / variance-normalised), Var(z), effective rank,
  per-action W2 of predicted vs realized transitions, observation blindness.
* :func:`eval_probes_v2` -- pcell's belief / state probes on the full latent and (JEPA) on z alone.
* :func:`eval_counterfactual` -- simulator-state cloning test (design note eq. 32), 1 and 5 steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .envs import make_env, sample_trajectories
from .oracle import BayesOracle, kl_on_grid
from .evaluate import (TEST_SEED, VAL_SEED, model_latents, default_grid, _model_predictive,
                       eval_probes, fit_gaussian_scales)
from .ring_methods import JEPA_METHODS, sliced_w2, random_directions


def _is_jepa(model) -> bool:
    return getattr(model, "method", None) in JEPA_METHODS
from .train import set_threads

ORACLE_MIN_SIGMA = 1e-3
ACTION_NAMES = ("left", "stay", "right")
_DATA_CACHE: dict = {}


# =========================================================================== environments
def ring_env(sigma: float = 0.05, slip: float = 0.05, scale: float = 1.0):
    """Ring (E1) with observation noise ``sigma``, slip probability ``slip`` and the whole light
    profile multiplied by ``scale`` (base 0.1, global peak 1.0, local peak 0.6 all scaled)."""
    kw = {} if scale == 1.0 else dict(base=0.1 * scale, peak=1.0 * scale, local_peak=0.6 * scale)
    env = make_env("ring", sigma=sigma, slip=slip, **kw)
    env.meta["scale"] = float(scale)
    return env


def oracle_env_for(env):
    """Environment used by the exact oracle: identical, except sigma is floored at 1e-3 (sigma = 0
    has no density; the oracle then treats readings as nearly noise-free)."""
    if env.sigma >= ORACLE_MIN_SIGMA:
        return env
    oe = ring_env(ORACLE_MIN_SIGMA, env.slip, env.meta.get("scale", 1.0))
    return oe


def parse_shift(spec: str | None, base: dict) -> tuple[str, dict]:
    """'none' | 'slip=0.15' | 'scale=0.8' | 'sigma=0.1' | combinations 'slip=0.15,scale=1.2'.
    Returns (label, env kwargs) with unspecified keys taken from ``base`` (sigma, slip, scale)."""
    kw = dict(base)
    if spec is None or spec.strip() in ("", "none"):
        return "none", kw
    for part in spec.split(","):
        k, v = part.split("=")
        k = k.strip()
        if k not in ("slip", "scale", "sigma"):
            raise ValueError(f"unknown shift key {k!r}")
        kw[k] = float(v)
    label = ",".join(f"{k}={kw[k]:g}" for k in ("sigma", "slip", "scale") if kw[k] != base[k])
    return label or "none", kw


def make_data(env, oracle_env=None, split: str = "test", n: int = 512, T: int = 100, seed=None,
              with_beliefs: bool = True) -> dict:
    """Fixed held-out behaviour-policy trajectories (same seeds as pcell v1) + exact beliefs
    computed with ``oracle_env`` (default: :func:`oracle_env_for`)."""
    oracle_env = oracle_env_for(env) if oracle_env is None else oracle_env
    seed = (TEST_SEED if split == "test" else VAL_SEED) if seed is None else seed
    key = (env.sigma, env.slip, env.meta.get("scale", 1.0), oracle_env.sigma, split, n, T, seed, with_beliefs)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    d = sample_trajectories(env, n, T, np.random.default_rng(seed))
    if with_beliefs:
        d["beliefs"], d["loglik"] = BayesOracle(oracle_env).filter(d["obs"], d["actions"])
    _DATA_CACHE[key] = d
    return d


def fit_scales(model, env, kmax=30, floor=1e-3):
    """Per-horizon Gaussian scales s_k for point predictors (validation set of ``env``), floored."""
    if model.kind != "gaussian":
        return None
    val = make_data(env, split="val", with_beliefs=False)
    s = fit_gaussian_scales(model, env, kmax=kmax, data=val)
    s = np.maximum(s, floor)
    model.set_scales(s)
    return s


# =========================================================================== prediction
@torch.no_grad()
def eval_prediction_v2(model, env, data=None, oracle_env=None, t_range=(20, 70), kmax: int = 30,
                       chunk: int = 128, report_kl: bool = True, threads: int | None = 1) -> pd.DataFrame:
    """k-step observation-level prediction for origins t in [t_range) and k = 1..kmax.

    Columns: k, mae (|o_hat - o_{t+k}|), mae_true (|o_hat - mu(s_{t+k})|), mae_vs_oracle
    (|o_hat - oracle predictive mean|), mae_oracle (|oracle mean - o_{t+k}|), kl (KL(oracle||model)
    by quadrature; NaN if ``report_kl`` is False), nll, nll_oracle, nll_gap, and *_se (SE across
    trajectories).  Model density: EOP's own normalised energy density; N(o_hat, s_k^2) for point
    predictors (s_k from :func:`fit_scales`)."""
    set_threads(threads)
    model.eval()
    oracle_env = oracle_env_for(env) if oracle_env is None else oracle_env
    data = make_data(env, oracle_env, "test") if data is None else data
    obs, act, states, beliefs = data["obs"], data["actions"], data["states"], data["beliefs"]
    B, T = obs.shape
    t_idx = np.arange(*t_range)
    nt = len(t_idx)
    if model.kind == "energy":
        grid = model.rbf.grid.double().numpy()
        logw = model.rbf.logw.double().numpy()
    else:
        grid, w = default_grid(env)
        logw = np.log(w)
    w = np.exp(logw)
    oracle = BayesOracle(oracle_env)
    Ng = oracle.gauss_on_grid(grid)
    names = ("nll", "nll_oracle", "mae", "mae_oracle", "mae_true", "mae_vs_oracle", "kl")
    acc = {k: {m: np.zeros(B) for m in names} for k in range(1, kmax + 1)}
    Hl = model_latents(model, obs, act)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        nb = obs[sl].shape[0]
        h = torch.as_tensor(Hl[sl][:, t_idx].reshape(nb * nt, -1))
        fut = torch.as_tensor(act[sl][:, t_idx[:, None] + np.arange(kmax)].reshape(-1, kmax), dtype=torch.long)
        tgt_np = obs[sl][:, t_idx[:, None] + np.arange(1, kmax + 1)].reshape(-1, kmax)
        mu_true = env.mu[states[sl][:, t_idx[:, None] + np.arange(1, kmax + 1)]].reshape(-1, kmax)
        tgt = torch.as_tensor(tgt_np, dtype=torch.float32)
        mp = _model_predictive(model, h, fut, tgt, kmax, grid, logw)
        orc = oracle.predictive(beliefs[sl], obs[sl], act[sl], t_idx, kmax)
        for k in range(1, kmax + 1):
            lp, mean, lpg = next(mp)
            od = next(orc)
            # oracle predictive mean under the TEST env's emission means (oracle_env differs only in sigma)
            o_mean = od["b"] @ env.mu
            kl = kl_on_grid(od["b"] @ Ng, lpg, w) if report_kl else np.full(len(mean), np.nan)
            per = dict(nll=-lp, nll_oracle=-od["logp_obs"], mae=np.abs(mean - tgt_np[:, k - 1]),
                       mae_oracle=np.abs(o_mean - tgt_np[:, k - 1]), mae_true=np.abs(mean - mu_true[:, k - 1]),
                       mae_vs_oracle=np.abs(mean - o_mean), kl=kl)
            for m, v in per.items():
                acc[k][m][sl] = v.reshape(nb, nt).mean(1)
    rows = []
    for k in range(1, kmax + 1):
        r = dict(k=k)
        for m, v in acc[k].items():
            r[m] = float(v.mean())
            r[m + "_se"] = float(v.std(ddof=1) / np.sqrt(B))
        r["nll_gap"] = r["nll"] - r["nll_oracle"]
        if not report_kl:
            for m in ("kl", "nll", "nll_oracle", "nll_gap"):
                r[m] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# =========================================================================== latent metrics
def effective_rank(X: np.ndarray) -> float:
    """exp(entropy of the normalised covariance eigenvalues) (Roy & Vetterli 2007); X (N, D)."""
    if X.shape[1] == 0:
        return 0.0
    ev = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False).reshape(X.shape[1], X.shape[1])), 0, None)
    if ev.sum() <= 0:
        return 0.0
    p = ev / ev.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


@torch.no_grad()
def latent_rollout(model, latent, actions):
    """Open-loop latent trajectory used for E_H: JEPA -> z_hat (N,K,Dz); EOP -> h via the learned
    transition (no inference); C -> h with predicted readings fed back.  B has no latent (None)."""
    m = model.method
    if m in ("D", "E", "F", "G"):
        h, z = model.split(latent)
        return model.rollout_latent(h, z, actions)[0]
    if m == "eop":
        out, h = [], latent
        for j in range(actions.shape[1]):
            h = model.trans(h, actions[:, j])
            out.append(h)
        return torch.stack(out, 1)
    if m == "C":
        out, h = [], latent
        for j in range(actions.shape[1]):
            a = actions[:, j]
            o = model.predict_next(h, a)
            h = model.rec.step(h, o, torch.nn.functional.one_hot(a, model.n_actions).float())
            out.append(h)
        return torch.stack(out, 1)
    return None


def _latent_part(model, L):
    """The latent on which E_H / E_CF are measured: z for JEPA, the full state otherwise."""
    return L[..., model.Dh:] if _is_jepa(model) else L


@torch.no_grad()
def latent_metrics(model, env, data=None, t_range=(20, 70), Hs=(1, 5, 10, 20), t_min: int = 20,
                   n_proj_eval: int = 256, chunk: int = 128) -> pd.DataFrame:
    """Rows (latent, metric, H, action, dim, value).

    latent = 'z' (JEPA) or 'h' (EOP / C state); 'full' = probe latent ([h, z] for JEPA).
    metrics: var / std per dimension (pooled t >= t_min), effective_rank, E_H (design note eq. 38,
    mean over k <= H of ||z_hat_{t+k} - z_{t+k}||^2), E_H_norm (same with each dimension divided by
    Var(z_d), averaged over dimensions: 1 = error as large as the latent's spread), E_H_persist /
    E_H_norm_persist (no-change predictor z_hat = z_t), w2_transition per action (sliced W2^2 x Dz of
    predicted vs realized one-step dz on held-out transitions, t >= t_min) and w2_transition_norm
    (divided by the mean per-dimension Var(dz) of that action), obs_blind_r2 (R^2 between the latent
    computed from the real readings and from a constant reading with the same actions; ~1 means the
    latent ignores the observations)."""
    model.eval()
    data = make_data(env, split="test") if data is None else data
    obs, act = data["obs"], data["actions"]
    B, T = obs.shape
    Lfull = torch.as_tensor(model_latents(model, obs, act))
    rows = []

    def add(latent, metric, value, H=None, action=None, dim=None):
        rows.append(dict(latent=latent, metric=metric, H=H, action=action, dim=dim, value=float(value)))

    # spread / rank of the full probe latent
    Xf = Lfull[:, t_min:].reshape(-1, Lfull.shape[-1]).numpy().astype(np.float64)
    add("full", "effective_rank", effective_rank(Xf))
    add("full", "dim", Xf.shape[1])
    # observation blindness (full latent and z)
    oc = torch.full_like(torch.as_tensor(obs, dtype=torch.float32), float(obs.mean()))
    Lc = torch.as_tensor(model_latents(model, oc.numpy(), act))
    for name, part in (("full", lambda x: x), ("z", lambda x: _latent_part(model, x))):
        if name == "z" and not _is_jepa(model):
            continue
        a_, b_ = part(Lfull)[:, t_min:].reshape(-1, part(Lfull).shape[-1]), part(Lc)[:, t_min:].reshape(-1, part(Lc).shape[-1])
        ss = float(((a_ - a_.mean(0)) ** 2).sum())
        add(name, "obs_blind_r2", 1 - float(((a_ - b_) ** 2).sum()) / ss if ss > 0 else np.nan)
    if model.method == "B":
        return pd.DataFrame(rows)
    lname = "z" if _is_jepa(model) else "h"
    Zl = _latent_part(model, Lfull)
    Zp = Zl[:, t_min:].reshape(-1, Zl.shape[-1]).numpy().astype(np.float64)
    var = Zp.var(0)
    for j, v in enumerate(var):
        add(lname, "var", v, dim=j)
        add(lname, "std", np.sqrt(v), dim=j)
    add(lname, "var_mean", var.mean())
    add(lname, "std_mean", np.sqrt(var).mean())
    add(lname, "effective_rank", effective_rank(Zp))
    # E_H
    t_idx = np.arange(*t_range)
    Hmax = max(Hs)
    var_t = torch.as_tensor(np.maximum(var, 1e-12), dtype=torch.float32)
    err_k = torch.zeros(Hmax)
    errn_k = torch.zeros(Hmax)
    perr_k = torch.zeros(Hmax)
    perrn_k = torch.zeros(Hmax)
    n_tot = 0
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        nb = obs[sl].shape[0]
        L0 = Lfull[sl][:, t_idx].reshape(nb * len(t_idx), -1)
        fut = torch.as_tensor(act[sl][:, t_idx[:, None] + np.arange(Hmax)].reshape(-1, Hmax), dtype=torch.long)
        Zhat = latent_rollout(model, L0, fut)                                 # (N,Hmax,Dz)
        Ztrue = Zl[sl][:, t_idx[:, None] + np.arange(1, Hmax + 1)].reshape(nb * len(t_idx), Hmax, -1)
        Z0 = Zl[sl][:, t_idx].reshape(nb * len(t_idx), 1, -1)
        d = (Zhat - Ztrue) ** 2
        dp = (Z0 - Ztrue) ** 2
        err_k += d.sum(-1).sum(0)
        errn_k += (d / var_t).mean(-1).sum(0)
        perr_k += dp.sum(-1).sum(0)
        perrn_k += (dp / var_t).mean(-1).sum(0)
        n_tot += d.shape[0]
    for H in Hs:
        add(lname, "E_H", float(err_k[:H].mean() / n_tot), H=H)
        add(lname, "E_H_norm", float(errn_k[:H].mean() / n_tot), H=H)
        add(lname, "E_H_persist", float(perr_k[:H].mean() / n_tot), H=H)
        add(lname, "E_H_norm_persist", float(perrn_k[:H].mean() / n_tot), H=H)
    # per-action transition W2 (one step, held-out transitions t >= t_min)
    ts = np.arange(t_min, T - 1)
    L0 = Lfull[:, ts].reshape(-1, Lfull.shape[-1])
    a0 = torch.as_tensor(act[:, ts].reshape(-1), dtype=torch.long)
    Z1hat = latent_rollout(model, L0, a0[:, None])[:, 0]
    Z0 = Zl[:, ts].reshape(-1, Zl.shape[-1])
    Z1 = Zl[:, ts + 1].reshape(-1, Zl.shape[-1])
    dzh, dzr = Z1hat - Z0, Z1 - Z0
    gen = torch.Generator().manual_seed(0)
    theta = random_directions(Zl.shape[-1], n_proj_eval, gen) if Zl.shape[-1] > 1 else None
    vals, nvals = [], []
    for ai, an in enumerate(ACTION_NAMES):
        m = a0 == ai
        w2 = float(sliced_w2(dzh[m], dzr[m], theta))
        nv = float(dzr[m].var(0).mean())
        add(lname, "w2_transition", w2, action=an)
        add(lname, "w2_transition_norm", w2 / max(nv, 1e-12), action=an)
        add(lname, "dz_var_mean", nv, action=an)
        add(lname, "pair_err_1step", float(((dzh[m] - dzr[m]) ** 2).sum(-1).mean()), action=an)
        vals.append(w2), nvals.append(w2 / max(nv, 1e-12))
    add(lname, "w2_transition", np.mean(vals), action="mean")
    add(lname, "w2_transition_norm", np.mean(nvals), action="mean")
    return pd.DataFrame(rows)


# =========================================================================== probes
class _PartAdapter:
    """Expose only one part of a method's latent (e.g. z of a JEPA) to pcell's probe code."""

    def __init__(self, model, part="z"):
        self.model, self.part = model, part

    def eval(self):
        self.model.eval()
        return self

    def filter(self, obs, actions):
        L = self.model.filter(obs, actions)[0]
        return (L[..., self.model.Dh:] if self.part == "z" else L[..., :self.model.Dh]), None


def eval_probes_v2(model, env, data=None, seed: int = 0, parts=None, threads: int | None = 1):
    """pcell :func:`~pcell.evaluate.eval_probes` on the full latent and, for JEPA methods, on z alone
    (and h alone if Dh > 0).  Returns (pooled, by_time) with a 'latent' column."""
    data = make_data(env, split="test") if data is None else data
    if parts is None:
        parts = ["full"] + (["z"] + (["h"] if model.Dh > 0 else []) if _is_jepa(model) else [])
    P, Bt = [], []
    for part in parts:
        mdl = model if part == "full" else _PartAdapter(model, part)
        pooled, by_t = eval_probes(mdl, env, data, seed=seed, threads=threads)
        pooled.insert(0, "latent", part)
        by_t.insert(0, "latent", part)
        P.append(pooled), Bt.append(by_t)
    return pd.concat(P, ignore_index=True), pd.concat(Bt, ignore_index=True)


# =========================================================================== counterfactual
def _repeat_push(oracle, b, a, k):
    for _ in range(k):
        b = oracle.push(b, a)
    return b


@torch.no_grad()
def eval_counterfactual(model, env, data=None, oracle_env=None, origins=tuple(range(20, 70, 5)),
                        n_rep: int = 8, horizons=(1, 5), seed: int = 0, report_kl: bool = True) -> pd.DataFrame:
    """Counterfactual test by simulator-state cloning (design note eq. 32).

    At each held-out origin (trajectory n, time t) the model's filtered latent L_t is fixed and every
    action a is applied k times (k in ``horizons``) from the SAME true state s_t, ``n_rep`` times
    with fresh slip / observation noise.  Rows (horizon, action, metric, value):

    * E_CF (latent; z for JEPA, h for EOP / C): ||x_hat^(a)_{t+k} - x^(a)_{t+k}||^2, where x^(a) is the
      latent obtained by filtering the realized cloned readings (``online_step``), and E_CF_norm
      (per-dimension division by the held-out latent variance, averaged over dimensions);
    * obs-level: mae_vs_true (|o_hat^(a) - E[mu(s_{t+k}) | s_t, a^k]|), mae_vs_oracle
      (|o_hat^(a) - b_t P_a^k mu|), mae_vs_realized (|o_hat^(a) - o^(a)_{t+k}|), oracle_mae_vs_true
      (reference: the exact belief's own error), kl (KL(oracle_a || model_a) on a grid);
    * distinctness (action='all'): spread_model / spread_true / spread_oracle = std over the three
      actions (mean over origins), spread_ratio = spread_model / spread_true, corr_centered
      (correlation of action-centred model vs true predictions), best_action_agree (argmax agreement
      where spread_true > 0.02), and latent_spread_pred / latent_spread_real (JEPA / state methods).
    E_CF and spreads are averaged over the ``n_rep`` clones and the three actions (eq. 32)."""
    model.eval()
    oracle_env = oracle_env_for(env) if oracle_env is None else oracle_env
    data = make_data(env, oracle_env, "test") if data is None else data
    obs, act, states, beliefs = data["obs"], data["actions"], data["states"], data["beliefs"]
    B = obs.shape[0]
    rng = np.random.default_rng(10_000 + seed)
    Lfull = torch.as_tensor(model_latents(model, obs, act))
    has_latent = model.method != "B"
    ti = np.asarray(origins)
    n_idx = np.repeat(np.arange(B), len(ti))
    t_idx = np.tile(ti, B)
    N = len(n_idx)
    L0 = Lfull[n_idx, t_idx]                                     # (N, d)
    s0 = states[n_idx, t_idx]
    b0 = beliefs[n_idx, t_idx]
    oracle = BayesOracle(oracle_env)
    if model.kind == "energy":
        grid = model.rbf.grid.double().numpy()
        w = model.rbf.qw.double().numpy()
    else:
        grid, w = default_grid(env)
    Ng = oracle.gauss_on_grid(grid)
    var_lat = None
    if has_latent:
        Zl = _latent_part(model, Lfull)
        var_lat = torch.as_tensor(np.maximum(Zl[:, 20:].reshape(-1, Zl.shape[-1]).numpy().var(0), 1e-12))
    rows = []

    def add(k, action, metric, value):
        rows.append(dict(horizon=k, action=action, metric=metric, value=float(value)))

    nA = env.A
    for k in horizons:
        o_hat = np.zeros((nA, N))
        true_m = np.zeros((nA, N))
        orac_m = np.zeros((nA, N))
        lat_pred, lat_real_mean = [], []
        for a in range(nA):
            aa = torch.full((N, k), a, dtype=torch.long)
            o_hat[a] = model.rollout_mean(L0, aa)[:, -1].double().numpy()
            onehot = np.zeros((N, env.S))
            onehot[np.arange(N), s0] = 1.0
            true_m[a] = _repeat_push(oracle, onehot, np.full(N, a), k) @ env.mu
            bk = _repeat_push(oracle, b0, np.full(N, a), k)
            orac_m[a] = bk @ env.mu
            # clones: simulate k steps from s0 with action a (n_rep times)
            ecf, ecfn, mae_real, xr_sum = [], [], [], 0.0
            xhat = latent_rollout(model, L0, aa)[:, -1] if has_latent else None
            for r in range(n_rep):
                s = s0.copy()
                st = L0.clone()
                for j in range(k):
                    s = env.step(s, np.full(N, a), rng)
                    o_c = env.observe(s, rng)
                    if has_latent:
                        st, _ = model.online_step(st, torch.as_tensor(o_c, dtype=torch.float32),
                                                  torch.full((N,), a, dtype=torch.long))
                mae_real.append(np.abs(o_hat[a] - o_c))
                if has_latent:
                    xr = _latent_part(model, st)
                    d = (xhat - xr) ** 2
                    ecf.append(d.sum(-1).numpy())
                    ecfn.append((d / var_lat).mean(-1).numpy())
                    xr_sum = xr_sum + xr
            an = ACTION_NAMES[a]
            add(k, an, "mae_vs_true", np.abs(o_hat[a] - true_m[a]).mean())
            add(k, an, "mae_vs_oracle", np.abs(o_hat[a] - orac_m[a]).mean())
            add(k, an, "mae_vs_realized", np.mean(mae_real))
            add(k, an, "oracle_mae_vs_true", np.abs(orac_m[a] - true_m[a]).mean())
            if report_kl:
                if model.kind == "energy":
                    h = L0
                    for j in range(k):
                        h = model.trans(h, torch.full((N,), a, dtype=torch.long))
                    lg = model.head.grid_logits(h)
                    logq = (lg - model.rbf.logw - torch.logsumexp(lg, -1, keepdim=True)).double().numpy()
                else:
                    sk = float(model.s_k[k - 1])
                    lg = -0.5 * ((grid[None, :] - o_hat[a][:, None]) / sk) ** 2
                    logq = lg - np.log(np.exp(lg) @ w)[:, None]
                add(k, an, "kl", kl_on_grid(bk @ Ng, logq, w).mean())
            if has_latent:
                add(k, an, "E_CF", np.mean(ecf))
                add(k, an, "E_CF_norm", np.mean(ecfn))
                lat_pred.append(xhat)
                lat_real_mean.append(xr_sum / n_rep)
        # aggregate over actions (eq. 32 averages over actions)
        df = pd.DataFrame(rows)
        cur = df[(df.horizon == k) & (df.action.isin(ACTION_NAMES))]
        for metric in cur.metric.unique():
            add(k, "all", metric, cur[cur.metric == metric].value.mean())
        sm, stt, so = o_hat.std(0), true_m.std(0), orac_m.std(0)
        add(k, "all", "spread_model", sm.mean())
        add(k, "all", "spread_true", stt.mean())
        add(k, "all", "spread_oracle", so.mean())
        add(k, "all", "spread_ratio", sm.mean() / max(stt.mean(), 1e-12))
        cm, ct = (o_hat - o_hat.mean(0)).ravel(), (true_m - true_m.mean(0)).ravel()
        add(k, "all", "corr_centered", np.corrcoef(cm, ct)[0, 1] if cm.std() > 0 else np.nan)
        co = (orac_m - orac_m.mean(0)).ravel()
        add(k, "all", "oracle_corr_centered", np.corrcoef(co, ct)[0, 1] if co.std() > 0 else np.nan)
        sel = stt > 0.02
        add(k, "all", "best_action_agree", (o_hat.argmax(0) == true_m.argmax(0))[sel].mean() if sel.any() else np.nan)
        add(k, "all", "oracle_best_action_agree", (orac_m.argmax(0) == true_m.argmax(0))[sel].mean() if sel.any() else np.nan)
        if has_latent:
            P = torch.stack(lat_pred, 0)        # (A,N,dz)
            R = torch.stack(lat_real_mean, 0)
            add(k, "all", "latent_spread_pred", float(P.std(0, unbiased=False).pow(2).sum(-1).sqrt().mean()))
            add(k, "all", "latent_spread_real", float(R.std(0, unbiased=False).pow(2).sum(-1).sqrt().mean()))
    return pd.DataFrame(rows)
