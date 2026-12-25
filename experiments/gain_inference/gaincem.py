"""Training-free test-time gain correction for a trained pcell EOP model (no weight changes).
Sections 4.7 and 5.7 of arXiv:2612.30235 (pcell 2.1; sigma = 0.05 models).

variant 'none'   : the original controller (MethodCEMController).
variant 'known'  : the reading is divided by the true gain g before inference (upper bound).
variant 'online' : gamma = log g is a slow latent, updated once per step by a clipped gradient step on the
                   one-step predictive log-density of the reading under the PRIOR latent,
                   log p(o_t | h0_t, gamma) = log p_model(o_t e^-gamma | h0_t) - gamma,
                   gamma <- clip(gamma + lr * (clip(d/dgamma, +-gclip) - kappa * gamma), log 0.5, log 2);
                   the latent is then inferred from o_t e^-gamma exactly as in the trained model.
                   Article runs: lr = 0.005, gclip = 5, kappa = 0.
variant 'bank'   : G parallel filters with fixed gains on a log grid; cumulative one-step predictive
                   log-likelihood (forgetting rho) selects the filter whose latent is used for planning.
                   Article runs: 21-point grid exp(linspace(log 0.6, log 1.6, 21)), rho = 1;
                   post hoc: 41-point grid exp(linspace(log 0.6, log(1/0.6), 41)).
The planner (iCEM, horizon 15, pop 128, 16 elites, 4 iters, sum of predicted intensities) is unchanged.
Evaluation: pcell.ring_tasks.run_task(env, GainCEM(model, env.A, variant=..., g_true=g, beta=1.0, horizon=15,
pop=128, n_elite=16, iters=4, seed=seed, stick=0.5, keep_elites=True), task="standard", n_episodes=200, seed=seed),
with env = pcell.ring_eval.ring_env(sigma=0.05, slip=0.05, scale=g) and seed = the model's training seed.
"""
import math, numpy as np, torch
from pcell.ring_tasks import MethodCEMController

class GainCEM(MethodCEMController):
    def __init__(self, model, A, variant="none", g_true=1.0, lr=0.02, kappa=0.0, gclip=5.0,
                 grid=None, rho=1.0, **kw):
        super().__init__(model, A, **kw)
        self.variant, self.g_true = variant, float(g_true)
        self.lr, self.kappa, self.gclip = float(lr), float(kappa), float(gclip)
        self.grid = torch.tensor(grid if grid is not None else np.exp(np.linspace(np.log(0.6), np.log(1.6), 21)), dtype=torch.float32)
        self.rho = float(rho)
        self.lo, self.hi = math.log(0.5), math.log(2.0)

    def reset(self, n, rng):
        super().reset(n, rng)
        self.gamma = torch.zeros(n)
        self.hist = []
        if self.variant == "bank":
            self.G = len(self.grid)
            self.L = torch.zeros(n, self.G)
            self.bstate = None

    @torch.no_grad()
    def act(self, o, t, states=None):
        m, n = self.model, self.n
        o_t = torch.as_tensor(o, dtype=torch.float32)
        a_prev = None if self.a_prev is None else torch.as_tensor(self.a_prev, dtype=torch.long)
        if self.variant == "bank":
            G = self.G
            if self.bstate is None:
                h0 = m.h_init.expand(n * G, m.cfg.d)
            else:
                h0 = m.trans(self.bstate, a_prev.repeat_interleave(G))
            og = (o_t[:, None] / self.grid[None, :]).reshape(-1)
            lp = (m.head.log_prob(og, h0) - torch.log(self.grid).repeat(n)).reshape(n, G)
            self.L = self.rho * self.L + lp
            hb = m.infer(h0, m.rbf.phi(og))
            self.bstate = hb
            j = self.L.argmax(1)
            h = hb.reshape(n, G, -1)[torch.arange(n), j]
            self.gamma = torch.log(self.grid[j])
        else:
            h0 = m.h_init.expand(n, m.cfg.d) if self.state is None else m.trans(self.state, a_prev)
            if self.variant == "known":
                ot = o_t / self.g_true
                self.gamma = torch.full((n,), math.log(self.g_true))
            elif self.variant == "online":
                with torch.enable_grad():
                    g = self.gamma.clone().requires_grad_(True)
                    lp = m.head.log_prob(o_t * torch.exp(-g), h0) - g
                    grad, = torch.autograd.grad(lp.sum(), g)
                step = torch.clamp(grad, -self.gclip, self.gclip) - self.kappa * self.gamma
                self.gamma = torch.clamp(self.gamma + self.lr * step, self.lo, self.hi)
                ot = o_t * torch.exp(-self.gamma)
            else:
                ot = o_t
            h = m.infer(h0, m.rbf.phi(ot))
        self.state = h
        self.hist.append(self.gamma.clone())
        d, pop, H = h.shape[-1], self.pop, self.horizon

        def score(seqs):
            ll = h[:, None, :].expand(n, pop, d).reshape(n * pop, d)
            pred = m.rollout_mean(ll, seqs.reshape(n * pop, H))
            return (pred * self.disc).sum(1).reshape(n, pop)

        a = self._plan(score, n).numpy()
        self.a_prev = a
        return a
