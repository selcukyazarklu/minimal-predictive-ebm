"""Training loop: fresh behaviour-policy sequences every step, multi-step open-loop objective."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

from .envs import sample_trajectories

# recommended default number of Adam steps per environment (<= ~3 min on one CPU thread for the
# default 'cell'; see smoke_test_report.md for the measured wall times)
DEFAULT_STEPS = {"ring": 1500, "arena": 1500, "lamp": 1500}

VAL_SEED_OFFSET = 777_000


def set_threads(n: int | None = 1):
    if n is not None:
        torch.set_num_threads(int(n))


def to_torch(batch: dict):
    return (torch.as_tensor(batch["obs"], dtype=torch.float32),
            torch.as_tensor(batch["actions"], dtype=torch.long))


def train_model(model, env, steps: int, batch: int = 64, tseq: int = 64, H: int = 10,
                lr: float = 3e-3, clip: float = 1.0, seed: int = 0, log_every: int = 50,
                val_batch: int = 256, cosine: bool = True, prior_weight: float = 1.0,
                threads: int | None = 1, verbose: bool = False, time_limit: float | None = None):
    """Train ``model`` in place.  Returns a tidy DataFrame log (one row per logged step).

    Each step draws ``batch`` fresh sequences of length ``tseq`` from ``env.behaviour_policy()``.
    The loss is ``mean_{t,k<=H} -log p(o_{t+k}|h_{t+k}) + prior_weight * mean_t -log p(o_t|h0_t)``
    for energy models (MSE analogue for the GRU).  Adam + grad-norm clipping; optional cosine
    learning-rate decay to 10% of ``lr``.  A fixed validation batch is scored every ``log_every``.
    """
    set_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if not any(p.requires_grad for p in model.parameters()) or steps <= 0:
        return pd.DataFrame(columns=["step", "time_s", "split", "loss"])
    vo, va = to_torch(sample_trajectories(env, val_batch, tseq, np.random.default_rng(VAL_SEED_OFFSET + seed)))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = None
    if cosine:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rows = []
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        o, a = to_torch(sample_trajectories(env, batch, tseq, rng))
        loss, info = model.loss(o, a, H=H, prior_weight=prior_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if sched is not None:
            sched.step()
        stop = time_limit is not None and (time.time() - t0) > time_limit
        if step % log_every == 0 or step == 1 or step == steps or stop:
            row = dict(step=step, time_s=time.time() - t0, split="train", grad_norm=float(gn),
                       lr=opt.param_groups[0]["lr"], **info)
            if hasattr(model, "eta_raw"):
                row.update(eta=float(model.eta.detach()), lam=float(model.lam.detach()))
            rows.append(row)
            with torch.no_grad():
                model.eval()
                _, vinfo = model.loss(vo, va, H=H, prior_weight=prior_weight)
                model.train()
            rows.append(dict(step=step, time_s=time.time() - t0, split="val", **vinfo))
            if verbose:
                print(f"step {step:5d}  t={time.time() - t0:6.1f}s  train {info['loss']:.4f}  "
                      f"val {vinfo['loss']:.4f}", flush=True)
            if not math.isfinite(info["loss"]):
                raise FloatingPointError(f"non-finite loss at step {step}")
        if stop:
            break
    model.eval()
    return pd.DataFrame(rows)
