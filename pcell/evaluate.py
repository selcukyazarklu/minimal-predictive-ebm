"""Evaluation harness: k-step prediction metrics vs the exact oracle, and latent probes.

All functions return tidy pandas DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .envs import sample_trajectories
from .oracle import BayesOracle, make_grid, kl_on_grid
from .train import set_threads

TEST_SEED = 10_000      # held-out prediction/probe set (identical for every model and track)
VAL_SEED = 20_000       # validation set for fitting Gaussian scales s_k
LOG2PI = float(np.log(2 * np.pi))

_DATA_CACHE: dict = {}


# --------------------------------------------------------------------------- data
def make_eval_data(env, split: str = "test", n: int = 512, T: int = 100, seed: int | None = None,
                   with_beliefs: bool = True) -> dict:
    """Fixed held-out trajectories from the behaviour policy (+ exact oracle beliefs).

    Returns dict(states, obs, actions (n,T), beliefs (n,T,S), loglik (n,T)).  Cached per process.
    """
    seed = (TEST_SEED if split == "test" else VAL_SEED) if seed is None else seed
    key = (env.name, env.sigma, env.slip, split, n, T, seed, with_beliefs, id(env))
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    d = sample_trajectories(env, n, T, np.random.default_rng(seed))
    if with_beliefs:
        d["beliefs"], d["loglik"] = BayesOracle(env).filter(d["obs"], d["actions"])
    _DATA_CACHE[key] = d
    return d


@torch.no_grad()
def model_latents(model, obs, actions, chunk: int = 512) -> np.ndarray:
    """Posterior latents h_t for every t: (B,T) -> (B,T,d) numpy float32."""
    model.eval()
    out = []
    for i in range(0, obs.shape[0], chunk):
        o = torch.as_tensor(obs[i:i + chunk], dtype=torch.float32)
        a = torch.as_tensor(actions[i:i + chunk], dtype=torch.long)
        out.append(model.filter(o, a)[0].numpy())
    return np.concatenate(out, 0)


def default_grid(env, G: int = 200):
    return make_grid(env.obs_range[0], env.obs_range[1], G)


def fit_gaussian_scales(model, env, kmax: int = 30, t_range=(20, 70), data=None):
    """Fit per-horizon predictive std s_k (RMS residual) of a 'gaussian' model on validation data."""
    data = make_eval_data(env, "val", with_beliefs=False) if data is None else data
    obs, act = data["obs"], data["actions"]
    H = torch.as_tensor(model_latents(model, obs, act))
    t_idx = np.arange(*t_range)
    B = obs.shape[0]
    h = H[:, t_idx].reshape(B * len(t_idx), -1)
    fut = torch.as_tensor(act[:, t_idx[:, None] + np.arange(kmax)].reshape(-1, kmax), dtype=torch.long)
    tgt = obs[:, t_idx[:, None] + np.arange(1, kmax + 1)].reshape(-1, kmax)
    with torch.no_grad():
        pred = model.rollout_points(h, fut).numpy()
    s_k = np.sqrt(np.mean((tgt - pred) ** 2, 0))
    model.set_scales(s_k)
    return s_k


@torch.no_grad()
def quadrature_error(model, h, refine: int = 10) -> float:
    """Max |integral of p(o|h) on a refine-x finer trapezoid grid - 1| over latents h (N,d).

    p(o|h) is normalised on the model's G-point grid; this measures how accurate that is
    (large values mean the energy has sub-grid structure)."""
    rbf = model.rbf
    n = (rbf.G - 1) * refine + 1
    fine = torch.linspace(rbf.lo, rbf.hi, n, dtype=torch.float64)
    dx = (rbf.hi - rbf.lo) / (n - 1)
    w = torch.full((n,), dx, dtype=torch.float64)
    w[0] = w[-1] = dx / 2
    h = h.double()
    W, b = model.head.W.double(), model.head.b.double()
    phi_f = torch.exp(-0.5 * ((fine[:, None] - rbf.centers.double()) / rbf.rbf_sigma) ** 2)  # (n,M)
    Wg, bg = rbf.Phi_grid.double() @ W, rbf.Phi_grid.double() @ b + rbf.logw.double()
    errs = []
    for i in range(0, h.shape[0], 256):
        hh = h[i:i + 256]
        logZ = torch.logsumexp(hh @ Wg.T + bg, -1, keepdim=True)
        lp = hh @ (phi_f @ W).T + phi_f @ b - logZ
        errs.append((torch.exp(lp) @ w - 1).abs())
    return float(torch.cat(errs).max())


# --------------------------------------------------------------------------- prediction
def _model_predictive(model, h, fut, tgt, kmax, grid, logw):
    """Yields (logp_obs, mean, logp_grid) for k=1..kmax, numpy float64."""
    if model.kind == "energy":
        cache = model.head.cache()
        x = h
        for k in range(kmax):
            x = model.trans(x, fut[:, k])
            lg = model.head.grid_logits(x, cache)
            lz = torch.logsumexp(lg, -1)
            logp_obs = (-model.head.energy(tgt[:, k], x) - lz).double().numpy()
            probs = torch.softmax(lg, -1)
            mean = (probs @ model.rbf.grid).double().numpy()
            logp_grid = (lg - model.rbf.logw - lz[:, None]).double().numpy()
            yield logp_obs, mean, logp_grid
    else:
        pts = model.rollout_points(h, fut).double().numpy()
        s = model.s_k.double().numpy()
        w = np.exp(logw)
        for k in range(kmax):
            m, sk = pts[:, k], s[k]
            o = tgt[:, k].double().numpy()
            logp_obs = -0.5 * ((o - m) / sk) ** 2 - np.log(sk) - 0.5 * LOG2PI
            lg = -0.5 * ((grid[None, :] - m[:, None]) / sk) ** 2
            lg = lg - np.log(np.exp(lg) @ w)[:, None]          # normalise on the grid
            yield logp_obs, m, lg


@torch.no_grad()
def eval_prediction(model, env, data=None, t_range=(20, 70), kmax: int = 30, chunk: int = 128,
                    threads: int | None = 1) -> pd.DataFrame:
    """k-step prediction metrics for origins t in [t_range[0], t_range[1]) and k = 1..kmax.

    Columns: k, nll, nll_oracle, nll_gap, mae, mae_oracle, mae_true, kl (KL(p_oracle||p_model) by
    quadrature), plus *_se standard errors across trajectories.  NLL in nats per observation.
    The model's predictive density is the quadrature-normalised energy density for energy models,
    N(pred, s_k^2) for gaussian models.  ``data`` defaults to the fixed test set (512 x 100).
    """
    set_threads(threads)
    model.eval()
    data = make_eval_data(env, "test") if data is None else data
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
    oracle = BayesOracle(env)
    Ng = oracle.gauss_on_grid(grid)
    acc = {k: {m: np.zeros(B) for m in ("nll", "nll_oracle", "mae", "mae_oracle", "mae_true", "kl")}
           for k in range(1, kmax + 1)}
    H = model_latents(model, obs, act)
    for i in range(0, B, chunk):
        sl = slice(i, i + chunk)
        nb = obs[sl].shape[0]
        h = torch.as_tensor(H[sl][:, t_idx].reshape(nb * nt, -1))
        fut = torch.as_tensor(act[sl][:, t_idx[:, None] + np.arange(kmax)].reshape(-1, kmax), dtype=torch.long)
        tgt_np = obs[sl][:, t_idx[:, None] + np.arange(1, kmax + 1)].reshape(-1, kmax)
        mu_true = env.mu[states[sl][:, t_idx[:, None] + np.arange(1, kmax + 1)]].reshape(-1, kmax)
        tgt = torch.as_tensor(tgt_np, dtype=torch.float32)
        mp = _model_predictive(model, h, fut, tgt, kmax, grid, logw)
        orc = oracle.predictive(beliefs[sl], obs[sl], act[sl], t_idx, kmax)
        for k in range(1, kmax + 1):
            lp, mean, lpg = next(mp)
            od = next(orc)
            p_o = od["b"] @ Ng
            kl = kl_on_grid(p_o, lpg, w)
            per = dict(nll=-lp, nll_oracle=-od["logp_obs"], mae=np.abs(mean - tgt_np[:, k - 1]),
                       mae_oracle=np.abs(od["mean"] - tgt_np[:, k - 1]),
                       mae_true=np.abs(mean - mu_true[:, k - 1]), kl=kl)
            for m, v in per.items():
                acc[k][m][sl] = v.reshape(nb, nt).mean(1)
    rows = []
    for k in range(1, kmax + 1):
        r = dict(k=k)
        for m, v in acc[k].items():
            r[m] = float(v.mean())
            r[m + "_se"] = float(v.std(ddof=1) / np.sqrt(B))
        r["nll_gap"] = r["nll"] - r["nll_oracle"]
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- probes
def _standardise(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - m) / s, (Xte - m) / s


def _fit_probe(Xtr, Ytr, n_out, hidden=0, soft=False, epochs=60, lr=1e-2, wd=1e-4, batch=1024, seed=0):
    """Softmax probe (linear if hidden == 0, else 1-hidden-layer MLP). Hard labels or soft targets."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = torch.nn.Linear(d, n_out) if hidden == 0 else torch.nn.Sequential(
        torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, n_out))
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    Y = torch.as_tensor(Ytr, dtype=torch.float32 if soft else torch.long)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    n = X.shape[0]
    steps_per_epoch = max(1, n // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for j in range(steps_per_epoch):
            idx = perm[j * batch:(j + 1) * batch]
            out = net(X[idx])
            if soft:
                loss = -(Y[idx] * F.log_softmax(out, -1)).sum(-1).mean()
            else:
                loss = F.cross_entropy(out, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


@torch.no_grad()
def _predict_logp(net, X):
    return F.log_softmax(net(torch.as_tensor(X, dtype=torch.float32)), -1).numpy()


def _r2(Y, P):
    """Variance-weighted R^2 over all output dimensions."""
    ss_res = ((Y - P) ** 2).sum()
    ss_tot = ((Y - Y.mean(0)) ** 2).sum()
    return float(1 - ss_res / ss_tot)


def eval_probes(model, env, data=None, t_min: int = 20, t_time=(1, 60), train_frac: float = 0.7,
                seed: int = 0, mlp_hidden: int = 64, epochs: int = 40, threads: int | None = 1):
    """Latent-sufficiency probes on posterior latents h_t (split by trajectory).

    Returns (pooled, by_time) DataFrames.
    pooled  rows: (probe, target, metric, value) for t >= t_min --
        state / factor classification accuracy (linear softmax & MLP), with chance (majority)
        and oracle-MAP references; belief regression: ridge R^2 (linear), softmax-probe KL(b||q)
        and R^2 (linear & MLP), and reference KL(b || mean training belief).
    by_time rows: (probe, t, accuracy) for t in t_time (probes trained on pooled t in t_time),
        including the oracle MAP accuracy per t.
    """
    from sklearn.linear_model import Ridge

    set_threads(threads)
    data = make_eval_data(env, "test") if data is None else data
    obs, act, states, beliefs = data["obs"], data["actions"], data["states"], data["beliefs"]
    B, T = obs.shape
    Hs = model_latents(model, obs, act).astype(np.float64)
    perm = np.random.default_rng(seed + 123).permutation(B)
    ntr = int(round(train_frac * B))
    tr, te = perm[:ntr], perm[ntr:]
    rows = []

    def flat(x, idx, ts):
        return x[idx][:, ts].reshape(len(idx) * len(ts), *x.shape[2:])

    ts = np.arange(t_min, T)
    Xtr, Xte = _standardise(flat(Hs, tr, ts), flat(Hs, te, ts))
    Str, Ste = flat(states, tr, ts), flat(states, te, ts)
    Btr, Bte = flat(beliefs, tr, ts), flat(beliefs, te, ts)

    targets = {"state": (Str, Ste, env.S)}
    if len(env.factor_names) > 1:
        ftr, fte = env.factors(Str), env.factors(Ste)
        for i, name in enumerate(env.factor_names):
            targets[name] = (ftr[name], fte[name], env.factor_shape[i])
    map_te = Bte.argmax(1)
    map_f = env.factors(map_te) if len(env.factor_names) > 1 else None
    for tname, (ytr, yte, n_out) in targets.items():
        for pname, hid in (("linear", 0), ("mlp", mlp_hidden)):
            net = _fit_probe(Xtr, ytr, n_out, hidden=hid, epochs=epochs, lr=1e-2 if hid == 0 else 3e-3, seed=seed)
            accv = float((_predict_logp(net, Xte).argmax(1) == yte).mean())
            rows.append(dict(probe=pname, target=tname, metric="accuracy", value=accv))
        rows.append(dict(probe="chance", target=tname, metric="accuracy",
                         value=float((yte == np.bincount(ytr, minlength=n_out).argmax()).mean())))
        mp = map_te if tname == "state" else map_f[tname]
        rows.append(dict(probe="oracle_map", target=tname, metric="accuracy", value=float((mp == yte).mean())))

    # belief probes
    valid = env.valid
    rid = Ridge(alpha=1.0).fit(Xtr, Btr[:, valid])
    rows.append(dict(probe="ridge", target="belief", metric="r2", value=_r2(Bte[:, valid], rid.predict(Xte))))
    eps = 1e-12
    for pname, hid in (("linear", 0), ("mlp", mlp_hidden)):
        net = _fit_probe(Xtr, Btr, env.S, hidden=hid, soft=True, epochs=epochs,
                         lr=1e-2 if hid == 0 else 3e-3, seed=seed)
        lq = _predict_logp(net, Xte)
        kl = float(np.mean((Bte * (np.log(Bte + eps) - lq)).sum(1)))
        rows.append(dict(probe=pname, target="belief", metric="kl", value=kl))
        rows.append(dict(probe=pname, target="belief", metric="r2", value=_r2(Bte[:, valid], np.exp(lq)[:, valid])))
    mb = Btr.mean(0)
    rows.append(dict(probe="mean_belief", target="belief", metric="kl",
                     value=float(np.mean((Bte * (np.log(Bte + eps) - np.log(mb + eps))).sum(1)))))
    rows.append(dict(probe="oracle", target="belief", metric="entropy",
                     value=float(np.mean(-(Bte * np.log(Bte + eps)).sum(1)))))
    pooled = pd.DataFrame(rows)

    # accuracy vs time since reset
    tt = np.arange(t_time[0], t_time[1] + 1)
    Xtr2, Xte2 = _standardise(flat(Hs, tr, tt), flat(Hs, te, tt))
    ytr2 = flat(states, tr, tt)
    yte2 = states[te][:, tt]
    trows = []
    for pname, hid in (("linear", 0), ("mlp", mlp_hidden)):
        net = _fit_probe(Xtr2, ytr2, env.S, hidden=hid, epochs=epochs, lr=1e-2 if hid == 0 else 3e-3, seed=seed)
        pred = _predict_logp(net, Xte2).argmax(1).reshape(len(te), len(tt))
        for j, t in enumerate(tt):
            trows.append(dict(probe=pname, t=int(t), accuracy=float((pred[:, j] == yte2[:, j]).mean())))
    omap = beliefs[te][:, tt].argmax(-1)
    for j, t in enumerate(tt):
        trows.append(dict(probe="oracle_map", t=int(t), accuracy=float((omap[:, j] == yte2[:, j]).mean())))
    return pooled, pd.DataFrame(trows)
