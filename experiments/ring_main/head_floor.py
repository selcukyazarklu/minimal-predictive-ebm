"""Representational floor of the cell's energy head: for oracle predictive densities p (test set,
origins t=20..69 step 7, k in {1,10,30}), fit unconstrained head logits w in R^M (+ no latent
constraint) by convex max-likelihood (min KL(p||q_w)) and report the minimal achievable KL.
Also reports the floor when w is restricted to the 16-dim affine family of a trained cell is NOT
computed here (unconstrained floor = lower bound for any d)."""
import numpy as np, torch, pandas as pd, sys
from pcell.envs import make_env
from pcell.models import build_model
from pcell.oracle import BayesOracle, kl_on_grid
from pcell.evaluate import make_eval_data
torch.set_num_threads(1)
rows = []
for name in ["ring", "arena", "lamp"]:
    env = make_env(name)
    model = build_model("cell", env=env)
    rb = model.head.rbf if hasattr(model, "head") and hasattr(model.head, "rbf") else model.rbf
    grid = rb.grid.numpy().astype(np.float64); Phi = rb.Phi_grid.numpy().astype(np.float64)  # (G,), (G,M)
    G = len(grid); dg = grid[1]-grid[0]; wq = np.full(G, dg); wq[0] = wq[-1] = dg/2
    data = make_eval_data(env, n=96)
    orc = BayesOracle(env)
    t_idx = np.arange(20, 70, 7)
    for out in orc.predictive(data["beliefs"], data["obs"], data["actions"], t_idx, kmax=30, grid=grid):
        k = out["k"]
        if k not in (1, 10, 30): continue
        P = out["dens_grid"]; P = P / (P @ wq)[:, None]            # (N,G)
        Pt = torch.tensor(P); Wq = torch.tensor(wq); Ph = torch.tensor(Phi)
        logw = torch.zeros(P.shape[0], Phi.shape[1], dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(P.shape[0], 1, dtype=torch.float64)
        opt = torch.optim.LBFGS([logw], lr=1, max_iter=500, history_size=50, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)
        def ce():
            logits = logw @ Ph.T                                   # (N,G)
            logq = logits - torch.logsumexp(logits + torch.log(Wq), 1, keepdim=True)
            return -( (Pt * Wq) * logq ).sum(1)                    # cross-entropy per row
        def closure():
            opt.zero_grad(); l = ce().sum(); l.backward(); return l
        for _ in range(4): opt.step(closure)
        with torch.no_grad():
            logits = logw @ Ph.T
            logq = (logits - torch.logsumexp(logits + torch.log(Wq), 1, keepdim=True)).numpy()
        kl = kl_on_grid(P, logq, wq)
        rows.append(dict(env=name, k=k, n=len(kl), kl_floor_mean=kl.mean(), kl_floor_median=np.median(kl), kl_floor_p90=np.quantile(kl, 0.9)))
        print(name, k, len(kl), round(kl.mean(), 4), round(np.median(kl), 4), round(np.quantile(kl, .9), 4), flush=True)
pd.DataFrame(rows).to_csv("head_kl_floor.csv", index=False)
