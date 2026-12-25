"""Batched discrete POMDPs with a single scalar photoreceptor observation.

Every environment is a :class:`DiscretePOMDP` defined by

* ``succ``  (A, S) int   -- successor state when action ``a`` succeeds,
* ``noop``  (S,)   int   -- successor when the action slips (fails),
* ``slip``  float        -- slip probability,

so that the exact transition tensor is ``P[a] = (1-slip) * D[succ[a]] + slip * D[noop]``
(``P[a][s, s']`` = probability of ``s -> s'``).  Observations are
``o = mu[s] + N(0, sigma^2)``.

Conventions for trajectories (used everywhere in the package)::

    s_0 ~ init,  o_0 = obs(s_0)
    a_t is chosen after seeing o_t;  s_{t+1} ~ P[a_t](s_t, .);  o_{t+1} = obs(s_{t+1})
    arrays: states[:, t] = s_t, obs[:, t] = o_t, actions[:, t] = a_t   (shape (B, T));
    the last action actions[:, T-1] is sampled but never executed.
"""
from __future__ import annotations

import numpy as np

ENV_NAMES = ("ring", "arena", "lamp")


# --------------------------------------------------------------------------- core class
class DiscretePOMDP:
    """Discrete-state POMDP with scalar Gaussian observation, batched numpy simulator."""

    def __init__(self, name, succ, noop, mu, sigma=0.05, slip=0.05, init=None, valid=None,
                 action_names=None, factor_shape=None, factor_names=None,
                 obs_range=(-0.3, 1.3), goal=None, goal_hold=1, policy_kwargs=None, meta=None):
        self.name = name
        self.succ = np.asarray(succ, dtype=np.int64)
        self.A, self.S = self.succ.shape
        self.noop = np.asarray(noop, dtype=np.int64)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sigma = float(sigma)
        self.slip = float(slip)
        self.valid = np.ones(self.S, bool) if valid is None else np.asarray(valid, bool)
        if init is None:
            init = self.valid / self.valid.sum()
        self.init = np.asarray(init, dtype=np.float64)
        self.action_names = list(action_names) if action_names else [f"a{i}" for i in range(self.A)]
        self.factor_shape = tuple(factor_shape) if factor_shape else (self.S,)
        self.factor_names = list(factor_names) if factor_names else ["state"]
        lo, hi = obs_range
        # make sure the quadrature range covers +-6 sigma around all emission means
        lo = min(lo, float(self.mu[self.valid].min()) - 6 * self.sigma)
        hi = max(hi, float(self.mu[self.valid].max()) + 6 * self.sigma)
        self.obs_range = (float(lo), float(hi))
        self.goal = np.zeros(self.S, bool) if goal is None else np.asarray(goal, bool)
        self.goal_hold = int(goal_hold)
        self.policy_kwargs = dict(policy_kwargs or {})
        self.meta = dict(meta or {})
        self._P = None
        self._cum = None

    # ---- exact model ------------------------------------------------------------
    @property
    def P(self) -> np.ndarray:
        """Dense transition tensor (A, S, S), rows sum to one."""
        if self._P is None:
            P = np.zeros((self.A, self.S, self.S))
            idx = np.arange(self.S)
            for a in range(self.A):
                np.add.at(P[a], (idx, self.succ[a]), 1.0 - self.slip)
                np.add.at(P[a], (idx, self.noop), self.slip)
            self._P = P
        return self._P

    @property
    def n_actions(self) -> int:
        return self.A

    def factors(self, states) -> dict:
        """Decode state indices into named factors (e.g. x, y, heading)."""
        parts = np.unravel_index(np.asarray(states), self.factor_shape)
        return {n: p for n, p in zip(self.factor_names, parts)}

    # ---- batched simulator --------------------------------------------------------
    def reset(self, B, rng) -> np.ndarray:
        return rng.choice(self.S, size=B, p=self.init)

    def step(self, states, actions, rng) -> np.ndarray:
        states = np.asarray(states)
        actions = np.asarray(actions)
        slipped = rng.random(states.shape[0]) < self.slip
        return np.where(slipped, self.noop[states], self.succ[actions, states])

    def observe(self, states, rng) -> np.ndarray:
        states = np.asarray(states)
        return self.mu[states] + self.sigma * rng.standard_normal(states.shape[0])

    def behaviour_policy(self) -> "StickyRandomPolicy":
        """Default exploratory behaviour policy for this environment."""
        return StickyRandomPolicy(self.A, **self.policy_kwargs)

    def __repr__(self):
        return (f"DiscretePOMDP({self.name!r}, S={self.S}, A={self.A}, sigma={self.sigma}, "
                f"slip={self.slip}, obs_range={self.obs_range})")


# --------------------------------------------------------------------------- behaviour policy
class StickyRandomPolicy:
    """Sticky random actions: repeat the previous (base) action with prob ``p_repeat``,
    otherwise draw a new one from ``probs``.

    ``interrupt=(action, q)``: at every step, independently with prob ``q``, the executed action
    is replaced by ``action`` (e.g. a one-shot 'press') without changing the sticky base action.
    """

    def __init__(self, n_actions, p_repeat=0.8, probs=None, interrupt=None):
        self.n_actions = int(n_actions)
        self.p_repeat = float(p_repeat)
        p = np.full(self.n_actions, 1.0 / self.n_actions) if probs is None else np.asarray(probs, float)
        self.probs = p / p.sum()
        self.interrupt = interrupt
        self.base = None

    def reset(self, B, rng):
        self.base = rng.choice(self.n_actions, size=B, p=self.probs)
        return self

    def __call__(self, rng) -> np.ndarray:
        B = self.base.shape[0]
        new = rng.choice(self.n_actions, size=B, p=self.probs)
        keep = rng.random(B) < self.p_repeat
        self.base = np.where(keep, self.base, new)
        a = self.base
        if self.interrupt is not None:
            act, q = self.interrupt
            a = np.where(rng.random(B) < q, act, a)
        return a


def sample_trajectories(env: DiscretePOMDP, B: int, T: int, rng, policy=None) -> dict:
    """Roll out the (default) behaviour policy.  Returns dict(states, obs, actions), each (B, T)."""
    policy = policy if policy is not None else env.behaviour_policy()
    states = np.empty((B, T), np.int64)
    obs = np.empty((B, T), np.float64)
    actions = np.empty((B, T), np.int64)
    s = env.reset(B, rng)
    policy.reset(B, rng)
    for t in range(T):
        states[:, t] = s
        obs[:, t] = env.observe(s, rng)
        a = policy(rng)
        actions[:, t] = a
        if t < T - 1:
            s = env.step(s, a, rng)
    return dict(states=states, obs=obs, actions=actions)


# --------------------------------------------------------------------------- E1 ring
def ring_light(N=24, base=0.1, x_local=10, w_global=3.5, w_local=1.5, peak=1.0, local_peak=0.6):
    """Aliased 1-D light profile: global max ``peak`` at x=0, local max ``local_peak`` at
    ``x_local`` (roughly opposite), Gaussian flanks on ring distance.

    Defaults (x_local=10, w_global=3.5, w_local=1.5) were chosen so that a true-state CEM planner
    with horizon 15 can escape the local maximum.  With the first-draft layout (x_local=11,
    w_global=2.5, w_local=2.0) the best 15-step plan from the local max gains little summed
    intensity over staying.  Exact finite-horizon DP (true state, slip 0.05, horizon 15; margin =
    optimal expected 15-step summed intensity from the local max minus that of staying), recomputed
    in v1.1.1: x_local=11 -> 0.086, x_local=12 -> 0.000 (both w_global=2.5, w_local=2.0); default
    layout -> 1.812.  An i.i.d.-sampling true-state CEM planner succeeded in 0.60 of episodes on the
    first-draft layout (measured for x_local=11 only).
    """
    x = np.arange(N)

    def d(c):
        dd = np.abs(x - c)
        return np.minimum(dd, N - dd)

    g0 = np.exp(-d(0) ** 2 / (2 * w_global ** 2))
    g1 = np.exp(-d(x_local) ** 2 / (2 * w_local ** 2))
    # solve base + a0*g0 + a1*g1 = targets at x=0 and x=x_local
    M = np.array([[g0[0], g1[0]], [g0[x_local], g1[x_local]]])
    a0, a1 = np.linalg.solve(M, np.array([peak - base, local_peak - base]))
    return base + a0 * g0 + a1 * g1


def make_ring(N=24, sigma=0.05, slip=0.05, obs_range=(-0.3, 1.3), **light_kw) -> DiscretePOMDP:
    """E1: N positions on a ring, actions {left, stay, right}, aliased light profile."""
    x = np.arange(N)
    succ = np.stack([(x - 1) % N, x, (x + 1) % N])
    mu = ring_light(N, **light_kw)
    goal = np.zeros(N, bool)
    goal[int(np.argmax(mu))] = True
    return DiscretePOMDP(
        "ring", succ, x.copy(), mu, sigma=sigma, slip=slip,
        action_names=["left", "stay", "right"], factor_shape=(N,), factor_names=["x"],
        obs_range=obs_range, goal=goal, goal_hold=5,
        policy_kwargs=dict(p_repeat=0.8),
        meta=dict(N=N, light_kw=dict(light_kw),
                  x_local=int(light_kw.get("x_local", 10)),
                  task="be at the global-maximum position for >=5 consecutive steps"))


# --------------------------------------------------------------------------- E2 arena
_HEADINGS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])  # E, N, W, S  (turn-left = +1)


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_seg(a, b, c, eps):
    return (min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps)


def segments_intersect(p1, p2, q1, q2, eps=1e-9) -> bool:
    """Closed-segment intersection test (touching counts as intersecting)."""
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
       ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    if abs(d1) <= eps and _on_seg(q1, q2, p1, eps):
        return True
    if abs(d2) <= eps and _on_seg(q1, q2, p2, eps):
        return True
    if abs(d3) <= eps and _on_seg(p1, p2, q1, eps):
        return True
    if abs(d4) <= eps and _on_seg(p1, p2, q2, eps):
        return True
    return False


def make_arena(size=7, light=(5, 3), walls=(((3.5, 2.5), (3.5, 4.5)),), ambient=0.05,
               c=4.0, peak=1.0, sigma=0.05, slip=0.05, obs_range=(-0.3, 1.3)) -> DiscretePOMDP:
    """E2: size x size grid x 4 headings; actions {forward, turn-left, turn-right}.

    The light occupies one (impassable) cell; its 4 heading-states are invalid (zero initial
    probability, unreachable).  Thin interior wall segments block movement and line of sight.
    Reading = ambient + I0*max(0, cos(heading, dir-to-light)) / (1 + dist^2/c) if line of sight
    is clear, else ambient;  I0 is scaled so that the reading is ``peak`` when the agent is
    4-adjacent to the light and facing it.
    """
    nH = 4
    S = size * size * nH
    shape = (size, size, nH)
    xs, ys, hs = np.unravel_index(np.arange(S), shape)
    light = np.asarray(light, float)
    I0 = (peak - ambient) * (1.0 + 1.0 / c)
    succ = np.zeros((3, S), np.int64)
    mu = np.full(S, ambient)
    valid = np.ones(S, bool)
    goal = np.zeros(S, bool)
    los = np.zeros(S, bool)
    for s in range(S):
        x, y, h = int(xs[s]), int(ys[s]), int(hs[s])
        if x == light[0] and y == light[1]:
            valid[s] = False
            succ[:, s] = s
            continue
        dx, dy = _HEADINGS[h]
        nx, ny = x + dx, y + dy
        ok = (0 <= nx < size and 0 <= ny < size and not (nx == light[0] and ny == light[1])
              and not any(segments_intersect((x, y), (nx, ny), w0, w1) for (w0, w1) in walls))
        succ[0, s] = np.ravel_multi_index((nx, ny, h), shape) if ok else s
        succ[1, s] = np.ravel_multi_index((x, y, (h + 1) % nH), shape)
        succ[2, s] = np.ravel_multi_index((x, y, (h - 1) % nH), shape)
        v = light - np.array([x, y], float)
        dist = float(np.hypot(*v))
        cos = float(_HEADINGS[h] @ v) / dist
        clear = not any(segments_intersect((x, y), tuple(light), w0, w1) for (w0, w1) in walls)
        los[s] = clear
        if clear:
            mu[s] = ambient + I0 * max(0.0, cos) / (1.0 + dist ** 2 / c)
        goal[s] = clear and abs(dist - 1.0) < 1e-9 and cos > 1 - 1e-9
    return DiscretePOMDP(
        "arena", succ, np.arange(S), mu, sigma=sigma, slip=slip, valid=valid,
        action_names=["forward", "turn_left", "turn_right"], factor_shape=shape,
        factor_names=["x", "y", "heading"], obs_range=obs_range, goal=goal, goal_hold=1,
        policy_kwargs=dict(p_repeat=0.8),
        meta=dict(size=size, light=tuple(light), walls=walls, ambient=ambient, c=c, I0=I0,
                  line_of_sight=los, task="be 4-adjacent to and facing the light"))


# --------------------------------------------------------------------------- E3 lamp
def make_lamp(N=16, switch=0, lamp_pos=8, n_phase=8, lamp_peak=0.9, lamp_width=1.5,
              amb_mean=0.1, amb_amp=0.1, sigma=0.05, slip=0.05, obs_range=(-0.3, 1.3),
              press_prob=0.25) -> DiscretePOMDP:
    """E3: ring of N positions x lamp {off,on} x ambient phase {0..n_phase-1}.

    Actions {left, stay, right, press}; 'press' toggles the lamp only at ``switch``.  The ambient
    phase advances by one every step regardless of the action (also on a slip).
    o = amb_mean + amb_amp*sin(2 pi phase / n_phase) + lamp_on * lamp_peak * exp(-d(x,lamp)^2/(2 w^2)).
    """
    shape = (N, 2, n_phase)
    S = N * 2 * n_phase
    x, lamp, ph = np.unravel_index(np.arange(S), shape)
    nph = (ph + 1) % n_phase
    rav = lambda a, b, c: np.ravel_multi_index((a, b, c), shape)  # noqa: E731
    toggled = np.where(x == switch, 1 - lamp, lamp)
    succ = np.stack([rav((x - 1) % N, lamp, nph), rav(x, lamp, nph),
                     rav((x + 1) % N, lamp, nph), rav(x, toggled, nph)])
    noop = rav(x, lamp, nph)
    dd = np.abs(x - lamp_pos)
    dd = np.minimum(dd, N - dd)
    profile = lamp_peak * np.exp(-dd ** 2 / (2 * lamp_width ** 2))
    ambient = amb_mean + amb_amp * np.sin(2 * np.pi * ph / n_phase)
    mu = ambient + lamp * profile
    goal = (lamp == 1) & (x == lamp_pos)
    return DiscretePOMDP(
        "lamp", succ, noop, mu, sigma=sigma, slip=slip,
        action_names=["left", "stay", "right", "press"], factor_shape=shape,
        factor_names=["x", "lamp", "phase"], obs_range=obs_range, goal=goal, goal_hold=1,
        # sticky random walk over {left, stay, right}; 'press' interrupts with prob press_prob/step
        policy_kwargs=dict(p_repeat=0.8, probs=[1, 1, 1, 0], interrupt=(3, press_prob)),
        meta=dict(N=N, switch=switch, lamp_pos=lamp_pos, n_phase=n_phase,
                  task="lamp on and agent at the lamp position"))


# --------------------------------------------------------------------------- registry
def make_env(name: str, sigma: float = 0.05, slip: float = 0.05, **kw) -> DiscretePOMDP:
    """Create an environment by name ('ring' | 'arena' | 'lamp')."""
    makers = dict(ring=make_ring, arena=make_arena, lamp=make_lamp)
    if name not in makers:
        raise ValueError(f"unknown env {name!r}; choose from {ENV_NAMES}")
    return makers[name](sigma=sigma, slip=slip, **kw)
