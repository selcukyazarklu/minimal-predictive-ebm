"""Planning: discrete CEM model-predictive control and comparison controllers.

Controller interface::

    ctrl.reset(n, rng)              # n parallel episodes, rng = controller's own numpy Generator
    a = ctrl.act(o, t, states)      # o: (n,) current observations o_t, states: (n,) true s_t
                                    # (only the true-state planner may look at `states`)

Every CEM planner maximises the sum of predicted mean intensities over the horizon and re-plans
every step (receding horizon); the first action of the best sequence found is executed.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .oracle import BayesOracle
from .train import set_threads

CONTROLLERS = ("model", "memoryless", "random", "reactive", "oracle", "oracle_ps", "truestate")


# --------------------------------------------------------------------------- CEM
def _sample_sequences(probs, pop, stick, gen):
    """Sample (n,pop,H) action sequences from per-step categoricals ``probs`` (n,H,A); with
    probability ``stick`` each step copies the previous action (temporally correlated proposals)."""
    n, H, A = probs.shape
    base = torch.multinomial(probs.reshape(n * H, A), pop, replacement=True, generator=gen)
    base = base.reshape(n, H, pop).permute(0, 2, 1).contiguous()
    if stick <= 0:
        return base
    copy = torch.rand(n, pop, H, generator=gen) < stick
    seqs = base.clone()
    for j in range(1, H):
        seqs[:, :, j] = torch.where(copy[:, :, j], seqs[:, :, j - 1], base[:, :, j])
    return seqs


@torch.no_grad()
def cem_plan(score_fn, n, A, horizon=15, pop=128, n_elite=16, iters=4, gen=None,
             init_probs=None, alpha=0.8, eps=0.01, stick=0.5, carry=None, keep_elites=True):
    """Cross-entropy method over categorical action sequences, batched over n episodes.

    score_fn(seqs (n,pop,horizon) long) -> scores (n,pop).
    ``stick``: temporal correlation of proposals (0 = i.i.d. per step).  ``carry`` (n,m,horizon):
    sequences injected into the first population (e.g. last step's shifted elites);
    ``keep_elites``: the elites of each iteration are re-evaluated in the next (iCEM-style).
    Returns (first action of the best sequence (n,), probs (n,horizon,A), elites (n,n_elite,horizon)).
    """
    probs = torch.full((n, horizon, A), 1.0 / A) if init_probs is None else init_probs.clone()
    best = torch.full((n,), -float("inf"))
    best_first = torch.zeros(n, dtype=torch.long)
    elites = None
    for _ in range(iters):
        seqs = _sample_sequences(probs, pop, stick, gen)
        if carry is not None:
            m = min(carry.shape[1], pop)
            seqs[:, :m] = carry[:, :m]
        scores = score_fn(seqs)
        top_s, top_i = scores.topk(n_elite, 1)
        elites = torch.gather(seqs, 1, top_i[..., None].expand(n, n_elite, horizon))
        freq = F.one_hot(elites, A).float().mean(1)
        probs = alpha * freq + (1 - alpha) * probs
        probs = (1 - eps) * probs + eps / A
        better = top_s[:, 0] > best
        best = torch.where(better, top_s[:, 0], best)
        best_first = torch.where(better, elites[:, 0, 0], best_first)
        carry = elites if keep_elites else None
    return best_first, probs, elites


def _warm(probs, A, keep=0.7):
    if probs is None:
        return None
    new = torch.empty_like(probs)
    new[:, :-1] = probs[:, 1:]
    new[:, -1] = 1.0 / A
    return keep * new + (1 - keep) / A


class _CEMBase:
    """Receding-horizon CEM.  Warm start: the per-step marginals and the elites of the previous
    control step are shifted by one step (last action repeated) and reused."""

    def __init__(self, A, horizon=15, pop=128, n_elite=16, iters=4, seed=0, warm_start=True,
                 stick=0.5, keep_elites=True):
        self.A, self.horizon, self.pop, self.n_elite, self.iters = A, horizon, pop, n_elite, iters
        self.seed, self.warm_start, self.stick, self.keep_elites = seed, warm_start, stick, keep_elites

    def _reset_cem(self):
        self.gen = torch.Generator().manual_seed(self.seed)
        self.probs = None
        self.elites = None

    def _plan(self, score_fn, n):
        init, carry = None, None
        if self.warm_start and self.probs is not None:
            init = _warm(self.probs, self.A)
            carry = torch.cat([self.elites[:, :, 1:], self.elites[:, :, -1:]], 2)
        a, self.probs, self.elites = cem_plan(
            score_fn, n, self.A, self.horizon, self.pop, self.n_elite, self.iters, self.gen, init,
            stick=self.stick, carry=carry, keep_elites=self.keep_elites)
        return a


# --------------------------------------------------------------------------- controllers
class LatentCEMController(_CEMBase):
    """CEM in the learned latent, using the model's online filtered latent (or, if
    ``memoryless``, a latent re-initialised to h_init every step and corrected only by o_t)."""

    def __init__(self, model, A, memoryless=False, **kw):
        super().__init__(A, **kw)
        self.model, self.memoryless = model, memoryless
        self.name = "memoryless" if memoryless else "model"

    def reset(self, n, rng):
        self.n = n
        self.state = self.model.online_init(n)
        self.a_prev = None
        self._reset_cem()

    @torch.no_grad()
    def act(self, o, t, states=None):
        o_t = torch.as_tensor(o, dtype=torch.float32)
        a_prev = None if self.a_prev is None else torch.as_tensor(self.a_prev, dtype=torch.long)
        self.state, h = self.model.online_step(self.state, o_t, a_prev, memoryless=self.memoryless)
        n, d, pop, H = self.n, h.shape[-1], self.pop, self.horizon

        def score(seqs):
            hh = h[:, None, :].expand(n, pop, d).reshape(n * pop, d)
            return self.model.rollout_mean(hh, seqs.reshape(n * pop, H)).sum(1).reshape(n, pop)

        a = self._plan(score, n).numpy()
        self.a_prev = a
        return a


class BeliefCEMController(_CEMBase):
    """CEM on exact belief predictions (oracle belief planner); with ``true_state=True`` the belief
    is the one-hot true state at every step (true-state planner); with ``posterior_sample=True`` the
    exact belief is maintained and, at every step, one state is drawn from it and the planner
    plans as if that state were true (posterior-sampling / Thompson MPC, 'oracle_ps').  Unlike the
    open-loop expected-intensity planner, posterior sampling commits to a hypothesis and therefore
    moves (and gathers information) in mirror-symmetric situations."""

    def __init__(self, env, true_state=False, posterior_sample=False, **kw):
        super().__init__(env.A, **kw)
        assert not (true_state and posterior_sample)
        self.env, self.true_state, self.posterior_sample = env, true_state, posterior_sample
        self.oracle = BayesOracle(env)
        self.name = "truestate" if true_state else ("oracle_ps" if posterior_sample else "oracle")
        self.succ_t = torch.as_tensor(env.succ, dtype=torch.long)
        self.noop_t = torch.as_tensor(env.noop, dtype=torch.long)
        self.mu_t = torch.as_tensor(env.mu, dtype=torch.float32)

    def reset(self, n, rng):
        self.n = n
        self.rng = rng
        self.b = np.tile(self.env.init, (n, 1))
        self.a_prev = None
        self._reset_cem()

    def push_t(self, b, a):
        """Exact belief prediction in torch (index_add per action)."""
        out = torch.zeros_like(b)
        slip = self.env.slip
        for act in range(self.A):
            idx = (a == act).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            sub = b.index_select(0, idx)
            res = torch.zeros_like(sub).index_add_(1, self.succ_t[act], sub * (1 - slip))
            if slip > 0:
                res.index_add_(1, self.noop_t, sub * slip)
            out.index_copy_(0, idx, res)
        return out

    @torch.no_grad()
    def act(self, o, t, states=None):
        if self.true_state:
            b = np.zeros((self.n, self.env.S))
            b[np.arange(self.n), states] = 1.0
        else:
            if self.a_prev is not None:
                self.b = self.oracle.push(self.b, self.a_prev)
            self.b, _ = self.oracle.update(self.b, np.asarray(o))
            b = self.b
            if self.posterior_sample:
                pb = np.clip(b, 0, None); pb = pb / pb.sum(1, keepdims=True)
                cdf = np.cumsum(pb, 1)
                u = self.rng.random((self.n, 1))
                s_hat = np.minimum((cdf < u).sum(1), self.env.S - 1)
                b = np.zeros((self.n, self.env.S)); b[np.arange(self.n), s_hat] = 1.0
        bt = torch.as_tensor(b, dtype=torch.float32)
        n, S, pop, H = self.n, self.env.S, self.pop, self.horizon

        def score(seqs):
            bb = bt[:, None, :].expand(n, pop, S).reshape(n * pop, S)
            a = seqs.reshape(n * pop, H)
            tot = torch.zeros(n * pop)
            for j in range(H):
                bb = self.push_t(bb, a[:, j])
                tot += bb @ self.mu_t
            return tot.reshape(n, pop)

        a = self._plan(score, n).numpy()
        self.a_prev = a
        return a


class RandomController:
    name = "random"

    def __init__(self, A):
        self.A = A

    def reset(self, n, rng):
        self.n, self.rng = n, rng

    def act(self, o, t, states=None):
        return self.rng.integers(0, self.A, self.n)


class RingClimber:
    """Braitenberg-style 1-D climber (ring, lamp): keep moving while intensity does not drop by
    more than ``eps``, reverse when it drops; if intensity rises right after a reversal (back on the
    peak) hold position ('stay') for the rest of the episode.  Optional random 'press'."""
    name = "reactive"

    def __init__(self, sigma, left=0, stay=1, right=2, press=None, press_prob=0.0):
        self.eps, self.left, self.stay, self.right = sigma, left, stay, right
        self.press, self.press_prob = press, press_prob

    def reset(self, n, rng):
        self.n, self.rng = n, rng
        self.dir = rng.choice([-1, 1], n)
        self.hold = np.zeros(n, bool)
        self.last_rev = np.zeros(n, bool)
        self.prev_o = None

    def act(self, o, t, states=None):
        o = np.asarray(o)
        if self.prev_o is not None:
            dec = o < self.prev_o - self.eps
            inc = o > self.prev_o + self.eps
            newly = ~self.hold & self.last_rev & inc
            rev = ~self.hold & ~newly & dec
            self.dir = np.where(rev, -self.dir, self.dir)
            self.last_rev = rev
            self.hold |= newly
        a = np.where(self.hold, self.stay, np.where(self.dir > 0, self.right, self.left))
        if self.press is not None and self.press_prob > 0:
            a = np.where(~self.hold & (self.rng.random(self.n) < self.press_prob), self.press, a)
        self.prev_o = o
        return a


class ArenaClimber:
    """Braitenberg-style climber for the arena.  Lit (o > ambient + 2 sigma): keep going forward
    unless intensity dropped (then turn); after a turn go forward if intensity rose, else keep
    turning the same way.  Dark: wander (forward w.p. 0.8, else random turn).  10% random turns."""
    name = "reactive"

    def __init__(self, sigma, ambient, fwd=0, tl=1, tr=2, explore=0.1):
        self.eps, self.amb = sigma, ambient
        self.fwd, self.tl, self.tr, self.explore = fwd, tl, tr, explore

    def reset(self, n, rng):
        self.n, self.rng = n, rng
        self.prev_o = None
        self.prev_a = np.full(n, self.fwd)
        self.turn = rng.choice([self.tl, self.tr], n)

    def act(self, o, t, states=None):
        o = np.asarray(o)
        n, rng = self.n, self.rng
        rand_turn = rng.choice([self.tl, self.tr], n)
        if self.prev_o is None:
            a = np.full(n, self.fwd)
        else:
            inc = o > self.prev_o + self.eps
            dec = o < self.prev_o - self.eps
            lit = o > self.amb + 2 * self.eps
            was_fwd = self.prev_a == self.fwd
            new_turn = rand_turn
            a_lit = np.where(was_fwd, np.where(dec, new_turn, self.fwd),
                             np.where(inc, self.fwd, np.where(was_fwd, new_turn, self.prev_a)))
            a_dark = np.where(rng.random(n) < 0.8, self.fwd, rand_turn)
            a = np.where(lit, a_lit, a_dark)
            a = np.where(rng.random(n) < self.explore, rand_turn, a)
        self.prev_o, self.prev_a = o, a
        return a


def make_reactive(env):
    if env.name == "ring":
        return RingClimber(env.sigma)
    if env.name == "lamp":
        return RingClimber(env.sigma, press=3, press_prob=0.1)
    if env.name == "arena":
        return ArenaClimber(env.sigma, env.meta["ambient"])
    raise ValueError(env.name)


# --------------------------------------------------------------------------- episodes
def success_from_states(env, states):
    """states (n, T+1) with states[:,0] = start.  Success = goal held for env.goal_hold consecutive
    steps within steps 1..T.  Returns (success bool (n,), steps_to_success float (n,), NaN if none)."""
    goal = env.goal[states[:, 1:]]
    n, T = goal.shape
    run = np.zeros(n, int)
    steps = np.full(n, np.nan)
    for t in range(T):
        run = (run + 1) * goal[:, t]
        hit = (run >= env.goal_hold) & np.isnan(steps)
        steps[hit] = t + 1
    return ~np.isnan(steps), steps


def run_episodes(env, controller, n_episodes=200, T=60, seed=0):
    """Run ``n_episodes`` in parallel.  The environment rng is seeded identically for every
    controller (common random numbers: same starts, slips and observation noise)."""
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(seed + 1)
    s = env.reset(n_episodes, rng)
    o = env.observe(s, rng)
    controller.reset(n_episodes, crng)
    hist = [s]
    ret = np.zeros(n_episodes)
    for t in range(T):
        a = controller.act(o, t, s)
        s = env.step(s, a, rng)
        o = env.observe(s, rng)
        hist.append(s)
        ret += env.mu[s]
    states = np.stack(hist, 1)
    succ, steps = success_from_states(env, states)
    return pd.DataFrame(dict(episode=np.arange(n_episodes), success=succ, steps=steps, ret=ret)), states


def make_controllers(env, model=None, names=CONTROLLERS, horizon=15, pop=128, n_elite=16, iters=4, seed=0,
                     stick=0.5, keep_elites=True):
    kw = dict(horizon=horizon, pop=pop, n_elite=n_elite, iters=iters, seed=seed, stick=stick,
              keep_elites=keep_elites)
    out = {}
    for name in names:
        if name == "model":
            # persistence has no action model -> no latent planner
            if model is not None and type(model).__name__ != "Persistence":
                out[name] = LatentCEMController(model, env.A, **kw)
        elif name == "memoryless":
            if model is not None and type(model).__name__ == "PredictiveCell":
                out[name] = LatentCEMController(model, env.A, memoryless=True, **kw)
        elif name == "random":
            out[name] = RandomController(env.A)
        elif name == "reactive":
            out[name] = make_reactive(env)
        elif name == "oracle":
            out[name] = BeliefCEMController(env, **kw)
        elif name == "oracle_ps":
            out[name] = BeliefCEMController(env, posterior_sample=True, **kw)
        elif name == "truestate":
            out[name] = BeliefCEMController(env, true_state=True, **kw)
        else:
            raise ValueError(name)
    return out


def eval_planning(env, model=None, controllers=CONTROLLERS, n_episodes=200, T=60, seed=0,
                  horizon=15, pop=128, n_elite=16, iters=4, threads: int | None = 1, verbose=False,
                  stick=0.5, keep_elites=True):
    """Evaluate controllers on the env's task.  Returns (summary, episodes) DataFrames.

    summary columns: controller, success_rate, success_se, steps_mean (successful episodes),
    steps_median, return_mean, return_se, n_episodes, wall_s.
    """
    set_threads(threads)
    if model is not None:
        model.eval()
    ctrls = make_controllers(env, model, controllers, horizon, pop, n_elite, iters, seed, stick, keep_elites)
    rows, eps = [], []
    for name, c in ctrls.items():
        t0 = time.time()
        df, _ = run_episodes(env, c, n_episodes, T, seed)
        wall = time.time() - t0
        df.insert(0, "controller", name)
        eps.append(df)
        p = df.success.mean()
        rows.append(dict(controller=name, success_rate=p, success_se=np.sqrt(p * (1 - p) / n_episodes),
                         steps_mean=df.steps.mean(), steps_median=df.steps.median(),
                         return_mean=df.ret.mean(), return_se=df.ret.std(ddof=1) / np.sqrt(n_episodes),
                         n_episodes=n_episodes, wall_s=wall))
        if verbose:
            print(f"  plan {name:11s} success {p:.3f}  return {df.ret.mean():.2f}  ({wall:.1f}s)", flush=True)
    return pd.DataFrame(rows), pd.concat(eps, ignore_index=True)
