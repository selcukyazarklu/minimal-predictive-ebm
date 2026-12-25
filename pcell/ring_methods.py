"""Ring method comparison (pcell v2): action-conditioned predictive-state learning methods.

Every method receives only the scalar photoreceptor reading o_t and the discrete action a_t and is
trained on the same exploratory sequences (see :func:`pcell.train.train_model`).

=====  ==========================================================================================
name   method
=====  ==========================================================================================
eop    energy-based observation prediction (EOP) with prediction-error state inference: the
       pcell v1 ``PredictiveCell`` ('gradient' inference, action-gated transition, quadrature-
       normalised RBF energy over the next reading, K inference steps, multi-step NLL).
B      memoryless forward predictor:  o_hat_{t+1} = MLP_Dp(o_t, onehot a_t), MSE.
C      tiny recurrent observation predictor: h_t = tanh(W_h h_{t-1} + W_o o_t + W_a a_{t-1} + b)
       (design note eq. 11), o_hat_{t+1} = MLP_Dp(h_t, onehot a_t), MSE.
D      minimal JEPA: same recurrence, z_t = f(o_t, h_t), dz_hat_t = g(z_t, h_t, a_t),
       z_hat_{t+1} = z_t + dz_hat_t;  L = L_pair + lamV L_var.
E      OT-JEPA: L = L_pair + lamW L_OT + lamV L_var  (action-conditioned W2 transition matching).
F      L = L_pair + lamW L_OT              (no variance floor).
G      L = L_OT                            (no pointwise term, no variance floor).
=====  ==========================================================================================

Common interface (all methods)::

    loss(obs, actions, H=None, prior_weight=1.0) -> (loss, info dict)      # training objective
    filter(obs, actions) -> (latents (B,T,d), aux)    # filtered latent after o_t (for probes)
                                                      #   JEPA: [h_t, z_t]; C: h_t; B: o_t; eop: h_t
    rollout_mean(latent, actions (N,K)) -> (N,K)      # open-loop predicted intensity o_hat_{t+k}
    rollout_points = rollout_mean                     # (point predictors; used by the evaluator)
    online_init(n) / online_step(state, o_or_None, a_prev) -> (state, latent)
                                                      # o = None means a missing observation
    kind: 'energy' (eop: own normalised density) | 'gaussian' (point prediction, N(o_hat, s_k^2))

Design choices left open by the controls design note (fixed here, see docs/REFERENCE.md):
 (i)   stop-gradient on the target z_{t+1} (``stopgrad=True``);
 (ii)  open-loop latent rollout advances the recurrence with the probe's decoded observation
       h_hat_{t+1} = tanh(W_h h_hat_t + W_o q(z_hat_{t+1}) + W_a a_t + b);
 (iii) the light probe q(z) is fitted AFTER JEPA training on frozen latents (``probe_mode='post'``);
 (iv)  one-step transitions by default; ``train_H > 1`` adds k-step latent rollout terms.
 (v)   for Dz > 1 L_OT is the sliced W2^2 (``n_proj`` random unit directions per batch) times Dz.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import PredictiveCell, CellConfig, _GaussianBase, _future_windows
from .envs import sample_trajectories

METHODS = ("eop", "B", "C", "D", "E", "F", "G")
JEPA_METHODS = ("D", "E", "F", "G")
# objective weights implied by the method letter (design note Table 1); lamW/lamV can be overridden
JEPA_DEFAULTS = {
    "D": dict(w_pair=1.0, lamW=0.0, lamV=1.0),
    "E": dict(w_pair=1.0, lamW=1.0, lamV=1.0),
    "F": dict(w_pair=1.0, lamW=1.0, lamV=0.0),
    "G": dict(w_pair=0.0, lamW=1.0, lamV=0.0),
}
METHOD_LABELS = {
    "eop": "energy-based observation prediction (EOP)",
    "B": "memoryless forward predictor",
    "C": "tiny recurrent observation predictor",
    "D": "minimal JEPA (L_pair + L_var)",
    "E": "OT-JEPA (L_pair + L_OT + L_var)",
    "F": "L_pair + L_OT (no variance term)",
    "G": "L_OT only",
}
PROBE_SEED_OFFSET = 555_000
VAR_EPS = 1e-4


# =========================================================================== optimal transport
def w2_sorted_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Empirical squared 2-Wasserstein distance between two equal-size 1-D samples (design note
    eqs. 22-24): sort both and average the squared differences of order statistics."""
    if x.shape[0] != y.shape[0]:
        raise ValueError("equal sample sizes required")
    return ((torch.sort(x)[0] - torch.sort(y)[0]) ** 2).mean()


def random_directions(D: int, n_proj: int, generator=None) -> torch.Tensor:
    """(D, n_proj) random unit vectors (uniform on the sphere)."""
    th = torch.randn(D, n_proj, generator=generator)
    return th / th.norm(dim=0, keepdim=True)


def sliced_w2(x: torch.Tensor, y: torch.Tensor, theta: torch.Tensor | None = None, n_proj: int = 32,
              generator=None, scale_by_dim: bool = True) -> torch.Tensor:
    """Squared (sliced) 2-Wasserstein distance between equal-size samples x, y (N, D).

    D == 1: exact sorted W2^2.  D > 1: mean over random unit projections of the sorted 1-D W2^2,
    multiplied by D if ``scale_by_dim`` (E_theta[(theta.x)^2] * D = ||x||^2, so the scale matches
    the summed squared norm used by L_pair)."""
    if x.dim() == 1:
        x, y = x[:, None], y[:, None]
    D = x.shape[1]
    if D == 1:
        return w2_sorted_1d(x[:, 0], y[:, 0])
    theta = random_directions(D, n_proj, generator) if theta is None else theta
    px, py = x @ theta, y @ theta
    w = ((torch.sort(px, 0)[0] - torch.sort(py, 0)[0]) ** 2).mean()
    return w * D if scale_by_dim else w


def grouped_w2(pred: torch.Tensor, real: torch.Tensor, groups: torch.Tensor, theta=None,
               min_group: int = 1, return_parts: bool = False):
    """Mean over groups (e.g. actions) of the (sliced) W2^2 between the predicted and realized
    transitions of that group (design note eq. 25).  Groups with < ``min_group`` samples skipped."""
    vals, keys = [], []
    for g in torch.unique(groups):
        m = groups == g
        if int(m.sum()) < max(1, min_group):
            continue
        vals.append(sliced_w2(pred[m], real[m], theta))
        keys.append(int(g))
    if not vals:
        out = pred.sum() * 0.0
        return (out, {}) if return_parts else out
    out = torch.stack(vals).mean()
    return (out, dict(zip(keys, [float(v) for v in vals]))) if return_parts else out


# =========================================================================== building blocks
class TinyMLP(nn.Module):
    """x -> W2 tanh(W1 x + b1) + b2 with hidden width ``hidden``; ``hidden == 0`` -> linear map.
    ``forward(x, detach=True)`` uses detached weights (gradient flows to x only)."""

    def __init__(self, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.n_in, self.hidden, self.n_out = n_in, hidden, n_out
        if hidden > 0:
            self.l1 = nn.Linear(n_in, hidden)
            self.l2 = nn.Linear(hidden, n_out)
        else:
            self.l1 = None
            self.l2 = nn.Linear(n_in, n_out)

    @staticmethod
    def _lin(layer, x, detach):
        w, b = (layer.weight.detach(), layer.bias.detach()) if detach else (layer.weight, layer.bias)
        return F.linear(x, w, b)

    def forward(self, x, detach: bool = False):
        if self.l1 is not None:
            x = torch.tanh(self._lin(self.l1, x, detach))
        return self._lin(self.l2, x, detach)


class TinyRecurrence(nn.Module):
    """h_t = tanh(W_h h_{t-1} + W_o o_t + W_a onehot(a_{t-1}) + b)   (design note eq. 11).

    h_{-1} = 0 and a_{-1} = 0 (no action before the first reading), so h_0 = tanh(W_o o_0 + b).
    Dh = 0 is allowed (no memory; h is an empty (N, 0) tensor).  Init: W_h orthogonal, W_o and
    W_a uniform(-1, 1), b = 0."""

    def __init__(self, Dh: int, n_actions: int):
        super().__init__()
        self.Dh, self.n_actions = int(Dh), int(n_actions)
        if self.Dh > 0:
            W = torch.empty(self.Dh, self.Dh)
            nn.init.orthogonal_(W)
            self.W_h = nn.Parameter(W)
            self.W_o = nn.Parameter(torch.empty(self.Dh).uniform_(-1, 1))
            self.W_a = nn.Parameter(torch.empty(self.Dh, self.n_actions).uniform_(-1, 1))
            self.b = nn.Parameter(torch.zeros(self.Dh))

    def init_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.Dh)

    def step(self, h, o, a_oh):
        """h (N,Dh), o (N,), a_oh (N,A) one-hot of the action that led to o (zeros at t=0)."""
        if self.Dh == 0:
            return h
        return torch.tanh(h @ self.W_h.T + o[..., None] * self.W_o + a_oh @ self.W_a.T + self.b)

    def run(self, obs, actions):
        """Filter a batch of sequences: obs (B,T), actions (B,T) -> H (B,T,Dh)."""
        B, T = obs.shape
        if self.Dh == 0:
            return obs.new_zeros(B, T, 0)
        a_oh = F.one_hot(actions[:, :-1], self.n_actions).to(obs.dtype)
        a_prev = torch.cat([obs.new_zeros(B, 1, self.n_actions), a_oh], 1)
        u = obs[..., None] * self.W_o + a_prev @ self.W_a.T + self.b      # (B,T,Dh)
        h = obs.new_zeros(B, self.Dh)
        out = []
        for t in range(T):
            h = torch.tanh(h @ self.W_h.T + u[:, t])
            out.append(h)
        return torch.stack(out, 1)


def _onehot(a, n_actions, dtype=torch.float32):
    return F.one_hot(a, n_actions).to(dtype)


class _PointMethodBase(_GaussianBase):
    """Shared code for point predictors (B, C, D-G): predictive density N(o_hat, s_k^2), s_k fitted
    on validation data by :func:`pcell.evaluate.fit_gaussian_scales`."""
    kind = "gaussian"
    method = "?"

    def online_init(self, n):
        self._online_n = int(n)
        return None

    def rollout_points(self, latent, actions):
        return self.rollout_mean(latent, actions)

    def _obs_rollout_loss(self, obs, actions):
        """Masked mean over origins t and k = 1..train_H of (o_hat_{t+k|t} - o_{t+k})^2 (open loop
        from the filtered latent at t).  train_H = 1 is the ordinary one-step teacher-forced MSE."""
        Hn = self.train_H
        lat = self.filter(obs, actions)[0]
        B, T, d = lat.shape
        fut_a, tgt, mask = _future_windows(obs, actions, Hn)
        pred = self.rollout_mean(lat.reshape(B * T, d), fut_a.reshape(B * T, Hn)).reshape(B, T, Hn)
        se = (pred - tgt) ** 2 * mask
        per_k = se.sum((0, 1)) / mask.sum((0, 1))
        loss = se.sum() / mask.sum()
        return loss, dict(loss=loss.item(), mse_k1=per_k[0].item(), mse_kH=per_k[-1].item())


# =========================================================================== B: memoryless
class MemorylessForward(_PointMethodBase):
    """B: o_hat_{t+1} = MLP_Dp(o_t, onehot a_t); multi-step by feeding back its own prediction."""
    method = "B"

    def __init__(self, n_actions=3, Dp=16, train_H=1):
        super().__init__()
        self.n_actions, self.Dp, self.train_H = n_actions, Dp, int(train_H)
        self.pred = TinyMLP(1 + n_actions, Dp, 1)
        self._init_scales()
        self.d = 1

    def predict_next(self, o, a):
        return self.pred(torch.cat([o[..., None], _onehot(a, self.n_actions, o.dtype)], -1)).squeeze(-1)

    def filter(self, obs, actions):
        return obs[..., None], None

    def rollout_mean(self, latent, actions):
        o = latent[:, 0]
        out = []
        for j in range(actions.shape[1]):
            o = self.predict_next(o, actions[:, j])
            out.append(o)
        return torch.stack(out, 1)

    def loss(self, obs, actions, H=None, prior_weight=None):
        return self._obs_rollout_loss(obs, actions)

    def online_step(self, state, o, a_prev, memoryless=False):
        if o is None:
            if state is None:
                o = torch.zeros(self._online_n)
            else:
                o = self.predict_next(state, a_prev)
        o = o.to(torch.float32)
        return o, o[:, None]


# =========================================================================== C: recurrent obs
class RecurrentObsPredictor(_PointMethodBase):
    """C: tiny recurrence (eq. 11) + o_hat_{t+1} = MLP_Dp(h_t, onehot a_t).  Open-loop rollouts
    feed the predicted observation back into the recurrence."""
    method = "C"

    def __init__(self, n_actions=3, Dh=2, Dp=4, train_H=1):
        super().__init__()
        self.n_actions, self.Dh, self.Dp, self.train_H = n_actions, Dh, Dp, int(train_H)
        self.rec = TinyRecurrence(Dh, n_actions)
        self.pred = TinyMLP(Dh + n_actions, Dp, 1)
        self._init_scales()
        self.d = Dh

    def predict_next(self, h, a):
        return self.pred(torch.cat([h, _onehot(a, self.n_actions, h.dtype)], -1)).squeeze(-1)

    def filter(self, obs, actions):
        return self.rec.run(obs, actions), None

    def rollout_mean(self, latent, actions):
        h = latent
        out = []
        for j in range(actions.shape[1]):
            a = actions[:, j]
            o = self.predict_next(h, a)
            h = self.rec.step(h, o, _onehot(a, self.n_actions, h.dtype))
            out.append(o)
        return torch.stack(out, 1)

    def loss(self, obs, actions, H=None, prior_weight=None):
        return self._obs_rollout_loss(obs, actions)

    def online_step(self, state, o, a_prev, memoryless=False):
        if state is None:
            n = self._online_n if o is None else o.shape[0]
            h_prev = self.rec.init_state(n)
            a_oh = torch.zeros(n, self.n_actions)
            if o is None:
                o = torch.zeros(n)
        else:
            h_prev = state
            a_oh = _onehot(a_prev, self.n_actions)
            if o is None:                       # missing reading: use the model's own prediction
                o = self.predict_next(h_prev, a_prev)
        h = self.rec.step(h_prev, o.to(torch.float32), a_oh)
        return h, h


# =========================================================================== D-G: JEPA family
class JEPAMethod(_PointMethodBase):
    """Minimal action-conditioned JEPA family (design note sections 7-8), methods D, E, F, G.

    recurrence  h_t = tanh(W_h h_{t-1} + W_o o_t + W_a a_{t-1} + b)                      (eq. 11)
    encoder     z_t = f_theta(o_t, h_t) in R^Dz        (MLP width Dp)                     (eq. 12)
    predictor   dz_hat_t = g_phi(z_t, h_t, a_t),  z_hat_{t+1} = z_t + dz_hat_t (MLP Dp)   (eqs. 14-15)
    realized    dz_t = sg(z_{t+1}) - z_t                                                  (eq. 16)
    L_pair = mean ||dz_hat - dz||^2;  L_var = mean_d [max(0, gamma - Std(z_d))]^2;
    L_OT   = mean_a W2^2({dz_hat_i}, {dz_i} : a_i = a)                                    (eqs. 17-25)
    L = w_pair L_pair + lamW L_OT + lamV L_var                                            (eq. 26)
    probe       o_hat = q(z)  (MLP width Dp, linear if Dp < 2), fitted after training (default).
    latent for probes / planning: [h_t, z_t]  (Dh + Dz dims).
    """

    def __init__(self, method="E", n_actions=3, Dh=2, Dz=1, Dp=4, lamW=None, lamV=None, gamma=1.0,
                 w_pair=None, stopgrad=True, train_H=1, n_proj=32, probe_mode="post", ot_min_group=8,
                 lamQ=1.0):
        super().__init__()
        if method not in JEPA_DEFAULTS:
            raise ValueError(method)
        dflt = JEPA_DEFAULTS[method]
        self.method = method
        self.n_actions, self.Dh, self.Dz, self.Dp = n_actions, int(Dh), int(Dz), int(Dp)
        self.w_pair = float(dflt["w_pair"] if w_pair is None else w_pair)
        self.lamW = float(dflt["lamW"] if lamW is None else lamW)
        self.lamV = float(dflt["lamV"] if lamV is None else lamV)
        self.gamma, self.stopgrad, self.train_H = float(gamma), bool(stopgrad), int(train_H)
        self.n_proj, self.ot_min_group, self.lamQ = int(n_proj), int(ot_min_group), float(lamQ)
        if probe_mode not in ("post", "joint_detached", "joint"):
            raise ValueError(probe_mode)
        # multi-step rollouts during training need the probe (choice ii) -> train it alongside on
        # detached latents (no effect on the JEPA parameters); it is re-fitted post hoc anyway.
        if self.train_H > 1 and probe_mode == "post":
            probe_mode = "joint_detached"
        self.probe_mode = probe_mode
        self.rec = TinyRecurrence(Dh, n_actions)
        self.enc = TinyMLP(1 + Dh, Dp, Dz)
        self.pred = TinyMLP(Dz + Dh + n_actions, Dp, Dz)
        self.probe = TinyMLP(Dz, Dp if Dp >= 2 else 0, 1)
        self._init_scales()
        self.d = Dh + Dz

    # ---- pieces --------------------------------------------------------------------
    def encode(self, o, h):
        return self.enc(torch.cat([o[..., None], h], -1))

    def predict_dz(self, z, h, a):
        return self.pred(torch.cat([z, h, _onehot(a, self.n_actions, z.dtype)], -1))

    def decode(self, z, detach=False):
        return self.probe(z, detach=detach).squeeze(-1)

    def split(self, latent):
        return latent[..., :self.Dh], latent[..., self.Dh:]

    def filter_hz(self, obs, actions):
        H = self.rec.run(obs, actions)
        return H, self.encode(obs, H)

    def filter(self, obs, actions):
        H, Z = self.filter_hz(obs, actions)
        return torch.cat([H, Z], -1), None

    def rollout_latent(self, h, z, actions, detach_probe=False):
        """Open-loop latent rollout (choice ii).  Returns z_hat (N,K,Dz), o_hat (N,K), h_hat (N,K,Dh)."""
        zs, os_, hs = [], [], []
        for j in range(actions.shape[1]):
            a = actions[:, j]
            z = z + self.predict_dz(z, h, a)
            o = self.decode(z, detach=detach_probe)
            h = self.rec.step(h, o, _onehot(a, self.n_actions, z.dtype))
            zs.append(z), os_.append(o), hs.append(h)
        return torch.stack(zs, 1), torch.stack(os_, 1), torch.stack(hs, 1)

    def rollout_mean(self, latent, actions):
        h, z = self.split(latent)
        return self.rollout_latent(h, z, actions)[1]

    # ---- objective -----------------------------------------------------------------
    def _variance_term(self, Z):
        Zf = Z.reshape(-1, self.Dz)
        std = torch.sqrt(Zf.var(0) + VAR_EPS)
        return F.relu(self.gamma - std).pow(2).mean(), std

    def loss(self, obs, actions, H=None, prior_weight=None):
        Hs, Z = self.filter_hz(obs, actions)
        Zt = Z.detach() if self.stopgrad else Z
        B, T, Dz = Z.shape
        L_var, std = self._variance_term(Z)
        theta = random_directions(Dz, self.n_proj) if Dz > 1 else None
        need_ot = self.lamW > 0
        info = {}
        if self.train_H == 1:
            dz_hat = self.predict_dz(Z[:, :-1], Hs[:, :-1], actions[:, :-1]).reshape(-1, Dz)
            dz = (Zt[:, 1:] - Z[:, :-1]).reshape(-1, Dz)
            L_pair = ((dz_hat - dz) ** 2).sum(-1).mean()
            grp = actions[:, :-1].reshape(-1)
            with torch.set_grad_enabled(need_ot and torch.is_grad_enabled()):
                L_ot = grouped_w2(dz_hat, dz, grp, theta)
            L_q = obs.new_zeros(())
        else:
            Hn = self.train_H
            fut_a, _, mask = _future_windows(obs, actions, Hn)
            tk = (torch.arange(T)[:, None] + torch.arange(1, Hn + 1)[None]).clamp(max=T - 1)
            Ztgt = Zt[:, tk]                                               # (B,T,Hn,Dz)
            Zhat = self.rollout_latent(Hs.reshape(B * T, -1), Z.reshape(B * T, Dz),
                                       fut_a.reshape(B * T, Hn), detach_probe=True)[0].reshape(B, T, Hn, Dz)
            err = ((Zhat - Ztgt) ** 2).sum(-1)
            per_k = (err * mask).sum((0, 1)) / mask.sum((0, 1))
            L_pair = per_k.mean()
            info.update(L_pair_k1=per_k[0].item(), L_pair_kH=per_k[-1].item())
            ots = []
            with torch.set_grad_enabled(need_ot and torch.is_grad_enabled()):
                code = torch.zeros(B, T, dtype=torch.long)
                for k in range(1, Hn + 1):
                    code = code * self.n_actions + fut_a[:, :, k - 1]
                    valid = mask[:, :, k - 1].reshape(-1) > 0
                    dzh = (Zhat[:, :, k - 1] - Z).reshape(-1, Dz)[valid]
                    dzr = (Ztgt[:, :, k - 1] - Z).reshape(-1, Dz)[valid]
                    g = code.reshape(-1)[valid]
                    ots.append(grouped_w2(dzh, dzr, g, theta, min_group=1 if k == 1 else self.ot_min_group))
                L_ot = torch.stack(ots).mean()
            L_q = obs.new_zeros(())
        if self.probe_mode == "joint_detached":
            L_q = ((self.decode(Z.detach()) - obs) ** 2).mean()
        elif self.probe_mode == "joint":
            L_q = ((self.decode(Z) - obs) ** 2).mean()
        loss = self.w_pair * L_pair + self.lamV * L_var + L_q * (self.lamQ if self.probe_mode != "post" else 0.0)
        if need_ot:
            loss = loss + self.lamW * L_ot
        info.update(loss=loss.item(), L_pair=L_pair.item(), L_ot=float(L_ot.detach()), L_var=L_var.item(),
                    std_z_mean=float(std.detach().mean()), std_z_min=float(std.detach().min()),
                    L_q=float(L_q.detach()))
        return loss, info

    # ---- online interface ------------------------------------------------------------
    def online_step(self, state, o, a_prev, memoryless=False):
        """state = latent [h, z] of the previous step.  Missing reading (o None): predict
        z_hat = z + g(z, h, a_prev), o_hat = q(z_hat), advance h with o_hat (same as a rollout step)."""
        if state is None:
            n = self._online_n if o is None else o.shape[0]
            h = self.rec.init_state(n)
            if o is None:
                o = torch.zeros(n)
            h = self.rec.step(h, o.to(torch.float32), torch.zeros(n, self.n_actions))
            lat = torch.cat([h, self.encode(o.to(torch.float32), h)], -1)
            return lat, lat
        h_prev, z_prev = self.split(state)
        a_oh = _onehot(a_prev, self.n_actions)
        if o is None:
            z = z_prev + self.predict_dz(z_prev, h_prev, a_prev)
            h = self.rec.step(h_prev, self.decode(z), a_oh)
        else:
            h = self.rec.step(h_prev, o.to(torch.float32), a_oh)
            z = self.encode(o.to(torch.float32), h)
        lat = torch.cat([h, z], -1)
        return lat, lat


def fit_probe(model: JEPAMethod, env, seed: int = 0, n_traj: int = 256, T: int = 64, steps: int = 800,
              lr: float = 1e-2, reinit: bool | None = None) -> dict:
    """Fit the light probe q(z) -> o_t on frozen latents of fresh behaviour-policy sequences
    (design choice iii).  Full-batch Adam with cosine decay.  Returns train/held-out MSE and R^2."""
    gen = np.random.default_rng(PROBE_SEED_OFFSET + seed)
    d = sample_trajectories(env, n_traj, T, gen)
    o = torch.as_tensor(d["obs"], dtype=torch.float32)
    a = torch.as_tensor(d["actions"], dtype=torch.long)
    with torch.no_grad():
        Z = model.filter_hz(o, a)[1]
    ntr = int(0.8 * n_traj)
    Ztr, otr = Z[:ntr].reshape(-1, model.Dz), o[:ntr].reshape(-1)
    Zte, ote = Z[ntr:].reshape(-1, model.Dz), o[ntr:].reshape(-1)
    if reinit if reinit is not None else model.probe_mode == "post":
        torch.manual_seed(PROBE_SEED_OFFSET + seed)
        model.probe = TinyMLP(model.Dz, model.Dp if model.Dp >= 2 else 0, 1)
    # standardise the input inside the first layer is not possible without extra params; instead
    # fit on raw z (the probe is part of the evaluated model and counted in n_params_probe)
    opt = torch.optim.Adam(model.probe.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    with torch.enable_grad():
        for _ in range(steps):
            l = ((model.decode(Ztr) - otr) ** 2).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        mtr = float(((model.decode(Ztr) - otr) ** 2).mean())
        mte = float(((model.decode(Zte) - ote) ** 2).mean())
        r2 = 1 - mte / float(ote.var())
    return dict(probe_mse_train=mtr, probe_mse_heldout=mte, probe_r2_heldout=r2)


# =========================================================================== EOP
class EOP(PredictiveCell):
    """Energy-based observation prediction with prediction-error state inference (the pcell v1
    PredictiveCell with 'gradient' inference), exposed through the common method interface.

    Missing reading (o None): the inference step is skipped, h_t = T(h_{t-1}, a_{t-1})."""
    method = "eop"

    def __init__(self, cfg: CellConfig, train_H: int = 10, lamP: float = 0.0, lamW: float = 0.0, n_proj: int = 32):
        super().__init__(cfg)
        self.train_H = int(train_H)
        self.d = cfg.d
        # v2.1: optional latent-transition regularisers (design note ideas applied to EOP's own latent).
        # prior displacement  dh_hat_t = T(h_{t-1}, a_{t-1}) - h_{t-1}
        # realised displacement dh_t = sg(h_t) - h_{t-1}   (h_t = observation-corrected posterior)
        # lamP: pointwise   mean ||dh_hat_t - dh_t||^2 = mean ||h0_t - sg(h_t)||^2
        # lamW: action-conditioned (sliced, x d) W2^2 between {dh_hat_t} and {dh_t} per action a_{t-1}
        self.lamP, self.lamW, self.n_proj = float(lamP), float(lamW), int(n_proj)

    def loss(self, obs, actions, H=None, prior_weight=1.0):
        H = self.train_H if H is None else H
        if self.lamP == 0.0 and self.lamW == 0.0:
            return super().loss(obs, actions, H=H, prior_weight=prior_weight)
        from .models import _future_windows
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
        prev = posts[:, :-1].reshape(-1, d)
        dh_hat = priors[:, 1:].reshape(-1, d) - prev
        dh_real = posts[:, 1:].detach().reshape(-1, d) - prev
        acts = actions[:, :-1].reshape(-1)
        L_P = ((dh_hat - dh_real) ** 2).sum(-1).mean()
        L_W = grouped_w2(dh_hat, dh_real, acts) if self.lamW > 0 else L_P.new_zeros(())
        loss = loss + self.lamP * L_P + self.lamW * L_W
        return loss, dict(loss=loss.item(), prior_nll=prior_nll.item(), roll_nll=roll.item(),
                          nll_k1=per_k[0].item(), nll_kH=per_k[-1].item(), L_P=L_P.item(), L_W=float(L_W.detach()))

    def online_init(self, n):
        self._online_n = int(n)
        return None

    def online_step(self, state, o, a_prev, memoryless=False):
        if o is None:
            if state is None or memoryless:
                h = self.h_init.expand(self._online_n, self.cfg.d)
            else:
                h = self.trans(state, a_prev)
            return h, h
        return super().online_step(state, o.to(torch.float32), a_prev, memoryless=memoryless)


# =========================================================================== factory / counts
def param_counts(model: nn.Module) -> dict:
    """Exact learnable parameter counts: core model, light probe (JEPA only) and total."""
    core = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("probe."))
    probe = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("probe."))
    return dict(n_params=int(core), n_params_probe=int(probe), n_params_total=int(core + probe))


def expected_param_counts(method: str, n_actions=3, d=16, M=32, Dh=2, Dz=1, Dp=4) -> dict:
    """Closed-form parameter counts (used by the unit tests and the README table)."""
    A = n_actions

    def mlp(i, h, o):
        return (i * h + h + h * o + o) if h > 0 else (i * o + o)

    rec = Dh * Dh + Dh + Dh * A + Dh if Dh > 0 else 0
    if method == "eop":
        core = A * (d * d + d) + (M * d + M) + d + 2       # transitions, energy head, h_init, eta, lam
        return dict(n_params=core, n_params_probe=0, n_params_total=core)
    if method == "B":
        c = mlp(1 + A, Dp, 1)
        return dict(n_params=c, n_params_probe=0, n_params_total=c)
    if method == "C":
        c = rec + mlp(Dh + A, Dp, 1)
        return dict(n_params=c, n_params_probe=0, n_params_total=c)
    core = rec + mlp(1 + Dh, Dp, Dz) + mlp(Dz + Dh + A, Dp, Dz)
    probe = mlp(Dz, Dp if Dp >= 2 else 0, 1)
    return dict(n_params=core, n_params_probe=probe, n_params_total=core + probe)


def build_method(method: str, env=None, n_actions: int | None = None, d: int = 16, K: int = 3,
                 Dh: int = 2, Dz: int = 1, Dp: int = 4, lamW=None, lamV=None, gamma: float = 1.0,
                 stopgrad: bool = True, train_H: int | None = None, n_proj: int = 32,
                 probe_mode: str = "post", obs_range=None, **eop_kw) -> nn.Module:
    """Construct a ring method by name (see :data:`METHODS`).

    eop: capacity knob ``d`` (latent dim), ``K`` inference steps, training horizon ``train_H``
    (default 10, the v1 setting); extra keyword args go to :class:`~pcell.models.CellConfig`.
    B: ``Dp``.  C: ``Dh, Dp``.  D-G: ``Dh, Dz, Dp, lamW, lamV, gamma, stopgrad, train_H, n_proj,
    probe_mode``.  B-G default to one-step training (``train_H = 1``)."""
    if env is not None:
        n_actions = env.A
        obs_range = env.obs_range
    n_actions = 3 if n_actions is None else n_actions
    if method == "eop":
        lo, hi = obs_range if obs_range is not None else (-0.3, 1.3)
        eop_lamP = float(eop_kw.pop("eop_lamP", 0.0) or 0.0)
        eop_lamW = float(eop_kw.pop("eop_lamW", 0.0) or 0.0)
        cfg = CellConfig(n_actions=n_actions, d=d, K=K, obs_lo=lo, obs_hi=hi, inference="gradient", **eop_kw)
        return EOP(cfg, train_H=10 if train_H is None else train_H, lamP=eop_lamP, lamW=eop_lamW, n_proj=n_proj)
    th = 1 if train_H is None else train_H
    if method == "B":
        return MemorylessForward(n_actions, Dp, th)
    if method == "C":
        return RecurrentObsPredictor(n_actions, Dh, Dp, th)
    if method in JEPA_METHODS:
        return JEPAMethod(method, n_actions, Dh, Dz, Dp, lamW=lamW, lamV=lamV, gamma=gamma,
                          stopgrad=stopgrad, train_H=th, n_proj=n_proj, probe_mode=probe_mode)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def method_config(model) -> dict:
    """Flat dict of the effective configuration (for run_info.csv)."""
    m = model.method
    out = dict(method=m, method_label=METHOD_LABELS[m], kind=model.kind, train_H=getattr(model, "train_H", None))
    if m == "eop":
        c = model.cfg
        out.update(d=c.d, K=c.K, M=c.M, G=c.G, rbf_width=c.rbf_width, eop_lamP=model.lamP, eop_lamW=model.lamW)
    elif m == "B":
        out.update(Dp=model.Dp)
    elif m == "C":
        out.update(Dh=model.Dh, Dp=model.Dp)
    else:
        out.update(Dh=model.Dh, Dz=model.Dz, Dp=model.Dp, w_pair=model.w_pair, lamW=model.lamW,
                   lamV=model.lamV, gamma=model.gamma, stopgrad=model.stopgrad, n_proj=model.n_proj,
                   probe_mode=model.probe_mode, ot_min_group=model.ot_min_group)
    out.update(param_counts(model))
    return out
