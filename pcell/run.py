"""Command-line entry point.

    python -m pcell.run --env ring|arena|lamp \
        --model cell|amortised|window|gru|noaction|noinfer|persistence \
        --seed S --d 16 --H 10 --K 3 --sigma 0.05 --steps N --out DIR [--plan]

Writes into DIR: train_log.csv, pred.csv, probes.csv, probes_time.csv, [plan.csv,
plan_episodes.csv], run_info.csv and model.pt.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from .envs import make_env, ENV_NAMES
from .models import build_model, count_params, MODEL_NAMES
from .train import train_model, set_threads, DEFAULT_STEPS
from .evaluate import eval_prediction, eval_probes, fit_gaussian_scales, make_eval_data
from .planning import eval_planning, CONTROLLERS


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m pcell.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, choices=ENV_NAMES)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--H", type=int, default=10, help="training rollout horizon")
    p.add_argument("--K", type=int, default=3, help="inference steps (cell variants)")
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--slip", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=None, help="Adam steps (default: per-env DEFAULT_STEPS)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tseq", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--no-cosine", action="store_true", help="constant learning rate")
    p.add_argument("--eta-init", type=float, default=0.5)
    p.add_argument("--lam-init", type=float, default=1.0)
    p.add_argument("--rbf-width", type=float, default=1.0)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--G", type=int, default=200)
    p.add_argument("--kmax", type=int, default=30)
    p.add_argument("--plan", action="store_true", help="also run the planning evaluation")
    p.add_argument("--controllers", default=",".join(CONTROLLERS),
                   help="comma list from " + ",".join(CONTROLLERS))
    p.add_argument("--plan-episodes", type=int, default=200)
    p.add_argument("--plan-T", type=int, default=60)
    p.add_argument("--plan-horizon", type=int, default=15)
    p.add_argument("--plan-pop", type=int, default=128)
    p.add_argument("--plan-elites", type=int, default=16)
    p.add_argument("--plan-iters", type=int, default=4)
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--load", default=None, help="load model.pt instead of training")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    verbose = not args.quiet
    env = make_env(args.env, sigma=args.sigma, slip=args.slip)
    model = build_model(args.model, env, d=args.d, K=args.K, M=args.M, G=args.G,
                        rbf_width=args.rbf_width, eta_init=args.eta_init, lam_init=args.lam_init)
    n_params = count_params(model)
    steps = args.steps if args.steps is not None else DEFAULT_STEPS[args.env]
    tags = dict(env=args.env, model=args.model, seed=args.seed, d=args.d, H=args.H, K=args.K,
                sigma=args.sigma)
    info = dict(**tags, slip=args.slip, steps=steps, batch=args.batch, tseq=args.tseq, lr=args.lr,
                n_params=n_params, torch_threads=torch.get_num_threads(),
                d_effective=getattr(model, "d", getattr(getattr(model, "cfg", None), "d", None)))
    if verbose:
        print(f"[pcell] env={args.env} model={args.model} seed={args.seed} params={n_params} steps={steps}",
              flush=True)

    t0 = time.time()
    if args.load:
        ck = torch.load(args.load, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log = pd.DataFrame()
    else:
        log = train_model(model, env, steps=steps, batch=args.batch, tseq=args.tseq, H=args.H,
                          lr=args.lr, clip=args.clip, seed=args.seed, cosine=not args.no_cosine,
                          threads=args.threads, verbose=verbose)
    info["train_wall_s"] = time.time() - t0
    if model.kind == "gaussian":
        s_k = fit_gaussian_scales(model, env, kmax=args.kmax)
        info["s_k1"], info["s_k10"] = float(s_k[0]), float(s_k[min(9, len(s_k) - 1)])
    for k, v in tags.items():
        log[k] = v
    log.to_csv(os.path.join(args.out, "train_log.csv"), index=False)
    torch.save(dict(state_dict=model.state_dict(), args=vars(args), info=info,
                    cfg=getattr(model, "cfg", None).to_dict() if hasattr(model, "cfg") else None),
               os.path.join(args.out, "model.pt"))

    t1 = time.time()
    data = make_eval_data(env, "test")
    pred = eval_prediction(model, env, data, kmax=args.kmax, threads=args.threads)
    for k, v in reversed(list(tags.items())):
        pred.insert(0, k, v)
    pred.to_csv(os.path.join(args.out, "pred.csv"), index=False)
    info["pred_wall_s"] = time.time() - t1
    if verbose:
        sel = pred[pred.k.isin([1, 5, 10, 30])][["k", "nll", "nll_oracle", "kl", "mae"]]
        print(sel.to_string(index=False), flush=True)

    if not args.no_probes:
        t2 = time.time()
        pooled, by_t = eval_probes(model, env, data, seed=args.seed, threads=args.threads)
        for df in (pooled, by_t):
            for k, v in reversed(list(tags.items())):
                df.insert(0, k, v)
        pooled.to_csv(os.path.join(args.out, "probes.csv"), index=False)
        by_t.to_csv(os.path.join(args.out, "probes_time.csv"), index=False)
        info["probe_wall_s"] = time.time() - t2
        if verbose:
            print(pooled[["probe", "target", "metric", "value"]].to_string(index=False), flush=True)

    if args.plan:
        t3 = time.time()
        names = [c.strip() for c in args.controllers.split(",") if c.strip()]
        summ, eps = eval_planning(env, model, names, n_episodes=args.plan_episodes, T=args.plan_T,
                                  seed=args.seed, horizon=args.plan_horizon, pop=args.plan_pop,
                                  n_elite=args.plan_elites, iters=args.plan_iters,
                                  threads=args.threads, verbose=verbose)
        for df in (summ, eps):
            for k, v in reversed(list(tags.items())):
                df.insert(0, k, v)
        summ.to_csv(os.path.join(args.out, "plan.csv"), index=False)
        eps.to_csv(os.path.join(args.out, "plan_episodes.csv"), index=False)
        info["plan_wall_s"] = time.time() - t3

    info["total_wall_s"] = time.time() - t0
    pd.DataFrame(sorted(info.items()), columns=["key", "value"]).to_csv(
        os.path.join(args.out, "run_info.csv"), index=False)
    if verbose:
        print(f"[pcell] done in {info['total_wall_s']:.1f}s -> {args.out}", flush=True)
    return info


if __name__ == "__main__":
    main()
