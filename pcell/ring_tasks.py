"""Ring planning tasks for the method comparison (pcell v2).

Tasks
-----
standard   pcell's ring task: be at the global maximum (x = 0) for >= 5 consecutive steps within
           60 steps.  The local maximum (0.6 at x = 10) is a trap for greedy climbing; escaping it
           requires temporarily decreasing light (the controls design note's 'locally decreasing light' task).
darkness   temporary darkness: the reading is missing (``o = None``) at steps 8..39; success =
           at x = 0 for >= 5 consecutive steps within steps 8..39 (the agent has 8 lit steps to
           localise, then must navigate / hold by its action model).  Episodes run 40 steps.

Controllers (all receive ``o = None`` while dark):
  model      receding-horizon CEM in the method's latent (``MethodCEMController``), maximising the
             (beta-discounted) sum of predicted intensities, J = sum_k beta^(k-1) o_hat_{t+k}
             (design note eq. 30); while dark the latent is advanced by ``online_step(state, None, a)``.
  random     uniform random actions.
  reactive   pcell RingClimber; while dark it gets no signal and keeps its current mode (hold or
             current direction) without updating.
  oracle     exact-belief CEM; while dark it only propagates the belief (no Bayes update).
  oracle_ps  posterior-sampling exact-belief CEM; same darkness rule.
  truestate  CEM on the true state (unaffected by darkness).
Common random numbers: env rng = default_rng(seed), controller rng = default_rng(seed + 1), and the
observation noise is drawn every step even while dark, so all controllers see the same world.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .planning import (_CEMBase, BeliefCEMController, RingClimber, RandomController,
                       success_from_states)
from .train import set_threads

TASKS = ("standard", "darkness")
DARK_WINDOW = (8, 39)          # inclusive step indices with a missing reading
TASK_T = {"standard": 60, "darkness": 40}
REF_CONTROLLERS = ("random", "reactive", "oracle", "oracle_ps", "truestate")
ALL_CONTROLLERS = ("model",) + REF_CONTROLLERS


class MethodCEMController(_CEMBase):
    """CEM planning in a ring method's latent: online filtering with ``online_step`` (missing
    readings allowed) and open-loop scoring with ``rollout_mean`` (iCEM-style pcell CEM)."""
    name = "model"

    def __init__(self, model, A, beta: float = 1.0, **kw):
        super().__init__(A, **kw)
        self.model, self.beta = model, float(beta)
        self.disc = torch.tensor([self.beta ** j for j in range(self.horizon)], dtype=torch.float32)

    def reset(self, n, rng):
        self.n = n
        self.state = self.model.online_init(n)
        self.a_prev = None
        self._reset_cem()

    @torch.no_grad()
    def act(self, o, t, states=None):
        o_t = None if o is None else torch.as_tensor(o, dtype=torch.float32)
        a_prev = None if self.a_prev is None else torch.as_tensor(self.a_prev, dtype=torch.long)
        self.state, lat = self.model.online_step(self.state, o_t, a_prev)
        n, d, pop, H = self.n, lat.shape[-1], self.pop, self.horizon

        def score(seqs):
            ll = lat[:, None, :].expand(n, pop, d).reshape(n * pop, d)
            pred = self.model.rollout_mean(ll, seqs.reshape(n * pop, H))
            return (pred * self.disc).sum(1).reshape(n, pop)

        a = self._plan(score, n).numpy()
        self.a_prev = a
        return a


class DarkBeliefCEMController(BeliefCEMController):
    """Exact-belief CEM (oracle / oracle_ps / truestate) that skips the Bayes update when o is None."""

    @torch.no_grad()
    def act(self, o, t, states=None):
        if o is not None or self.true_state:
            return super().act(o, t, states)
        # missing reading: propagate the belief only, then plan exactly as the parent does
        if self.a_prev is not None:
            self.b = self.oracle.push(self.b, self.a_prev)
        b = self.b
        if self.posterior_sample:
            pb = np.clip(b, 0, None)
            pb = pb / pb.sum(1, keepdims=True)
            cdf = np.cumsum(pb, 1)
            u = self.rng.random((self.n, 1))
            s_hat = np.minimum((cdf < u).sum(1), self.env.S - 1)
            b = np.zeros((self.n, self.env.S))
            b[np.arange(self.n), s_hat] = 1.0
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


class DarkRingClimber(RingClimber):
    """pcell RingClimber; with no reading (o None) it keeps its current mode without updating."""

    def act(self, o, t, states=None):
        if o is None:
            return np.where(self.hold, self.stay, np.where(self.dir > 0, self.right, self.left))
        return super().act(o, t, states)


def make_task_controllers(env, model=None, names=ALL_CONTROLLERS, oracle_env=None, beta=1.0, horizon=15,
                          pop=128, n_elite=16, iters=4, seed=0, stick=0.5, keep_elites=True):
    """Controllers by name; ``oracle_env`` (sigma >= 1e-3) is used by the belief planners."""
    oracle_env = env if oracle_env is None else oracle_env
    kw = dict(horizon=horizon, pop=pop, n_elite=n_elite, iters=iters, seed=seed, stick=stick,
              keep_elites=keep_elites)
    out = {}
    for name in names:
        if name == "model":
            if model is not None:
                out[name] = MethodCEMController(model, env.A, beta=beta, **kw)
        elif name == "random":
            out[name] = RandomController(env.A)
        elif name == "reactive":
            out[name] = DarkRingClimber(env.sigma)
        elif name == "oracle":
            out[name] = DarkBeliefCEMController(oracle_env, **kw)
        elif name == "oracle_ps":
            out[name] = DarkBeliefCEMController(oracle_env, posterior_sample=True, **kw)
        elif name == "truestate":
            out[name] = DarkBeliefCEMController(oracle_env, true_state=True, **kw)
        else:
            raise ValueError(name)
    return out


def task_success(env, states, task):
    """states (n, T+1), states[:, 0] = start.  Returns (success (n,), steps_to_success (n,))."""
    if task == "standard":
        return success_from_states(env, states)
    lo, hi = DARK_WINDOW
    goal = env.goal[states[:, lo:hi + 1]]
    n, L = goal.shape
    run = np.zeros(n, int)
    steps = np.full(n, np.nan)
    for j in range(L):
        run = (run + 1) * goal[:, j]
        hit = (run >= env.goal_hold) & np.isnan(steps)
        steps[hit] = lo + j
    return ~np.isnan(steps), steps


def run_task(env, controller, task="standard", n_episodes=200, seed=0, T=None):
    """Run ``n_episodes`` in parallel on ``task``.  For task='standard' this reproduces
    :func:`pcell.planning.run_episodes` exactly (same rng call order)."""
    if task not in TASKS:
        raise ValueError(task)
    T = TASK_T[task] if T is None else T
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(seed + 1)
    s = env.reset(n_episodes, rng)
    o = env.observe(s, rng)
    controller.reset(n_episodes, crng)
    hist = [s]
    ret = np.zeros(n_episodes)
    for t in range(T):
        dark = task == "darkness" and DARK_WINDOW[0] <= t <= DARK_WINDOW[1]
        a = controller.act(None if dark else o, t, s)
        s = env.step(s, a, rng)
        o = env.observe(s, rng)
        hist.append(s)
        ret += env.mu[s]
    states = np.stack(hist, 1)
    succ, steps = task_success(env, states, task)
    df = pd.DataFrame(dict(episode=np.arange(n_episodes), success=succ, steps_to_success=steps, ret=ret,
                           start=states[:, 0]))
    if task == "darkness":
        lo = DARK_WINDOW[0]
        df["at_goal_dark_onset"] = env.goal[states[:, lo]]
    return df, states


def eval_tasks(env, model=None, tasks=TASKS, controllers=ALL_CONTROLLERS, n_episodes=200, seed=0,
               oracle_env=None, beta=1.0, horizon=15, pop=128, n_elite=16, iters=4, threads=1,
               verbose=False):
    """Evaluate controllers on the ring tasks.  Returns (summary, episodes) DataFrames.

    summary: task, controller, success_rate, success_se, steps_mean, return_mean, return_se,
    n_episodes, wall_s (+ for darkness: frac_at_goal_dark_onset, success_not_at_goal = success rate
    among episodes that were NOT already at the goal when darkness began, and n_not_at_goal = the
    number of such episodes).
    episodes: task, controller, episode, success, steps_to_success, ret, start
    (+ at_goal_dark_onset for darkness)."""
    set_threads(threads)
    if model is not None:
        model.eval()
    rows, eps = [], []
    for task in tasks:
        ctrls = make_task_controllers(env, model, controllers, oracle_env, beta, horizon, pop, n_elite,
                                      iters, seed)
        for name, c in ctrls.items():
            t0 = time.time()
            df, _ = run_task(env, c, task, n_episodes, seed)
            wall = time.time() - t0
            df.insert(0, "controller", name)
            df.insert(0, "task", task)
            eps.append(df)
            p = df.success.mean()
            r = dict(task=task, controller=name, success_rate=p, success_se=np.sqrt(p * (1 - p) / n_episodes),
                     steps_mean=df.steps_to_success.mean(), return_mean=df.ret.mean(),
                     return_se=df.ret.std(ddof=1) / np.sqrt(n_episodes), n_episodes=n_episodes, wall_s=wall)
            if task == "darkness":
                ng = ~df.at_goal_dark_onset
                r.update(frac_at_goal_dark_onset=float(df.at_goal_dark_onset.mean()),
                         success_not_at_goal=float(df.success[ng].mean()) if ng.any() else np.nan,
                         n_not_at_goal=int(ng.sum()))
            rows.append(r)
            if verbose:
                print(f"  {task:9s} {name:10s} success {p:.3f}  ({wall:.1f}s)", flush=True)
    return pd.DataFrame(rows), pd.concat(eps, ignore_index=True)
