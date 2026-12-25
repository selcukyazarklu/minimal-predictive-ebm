"""Darkness-duration sweep for the robustness track (pcell v2.1, ring).

Dark windows start at step START (default 8) and last L steps (L in --lengths); the episode length is
window end + 1 and the success window is the dark window (x = 0 for >= goal_hold consecutive steps
inside it).  pcell.ring_tasks reads the module constants DARK_WINDOW and TASK_T at call time, so this
driver sets them before each call to eval_tasks (the package source is not edited).

Model mode : --model-dir DIR   (DIR/model.pt written by `python -m pcell.ring_run`; the saved state
             is loaded exactly -- no probe re-fit -- so L = 32 reproduces the run's own darkness task)
Ref mode   : --refs --seed S --sigma SIG  (random, reactive, oracle, oracle_ps, truestate)
Writes plan.csv, plan_episodes.csv, run_info.csv into --out.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import pcell
import pcell.ring_tasks as rt
from pcell.ring_eval import ring_env, oracle_env_for
from pcell.ring_methods import build_method, method_config, param_counts
from pcell.ring_run import config_label
from pcell.train import set_threads


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=None)
    p.add_argument("--refs", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--slip", type=float, default=0.05)
    p.add_argument("--lengths", default="8,16,32")
    p.add_argument("--start", type=int, default=8)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    set_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    plan_kw = dict(beta=1.0, horizon=15, pop=128, n_elite=16, iters=4)

    if args.model_dir:
        ck = torch.load(os.path.join(args.model_dir, "model.pt"), map_location="cpu", weights_only=False)
        a = ck["args"]
        env = ring_env(sigma=a["sigma"], slip=a["slip"], scale=1.0)
        torch.manual_seed(a["seed"])
        model = build_method(a["method"], env, d=a["d"], K=a["K"], M=a["M"], Dh=a["Dh"], Dz=a["Dz"],
                             Dp=a["Dp"], lamW=a["lamW"], lamV=a["lamV"], gamma=a["gamma"],
                             stopgrad=bool(a["stopgrad"]), train_H=a["train_H"], n_proj=a["n_proj"],
                             probe_mode=a["probe_mode"], eop_lamP=a.get("eop_lamP", 0.0),
                             eop_lamW=a.get("eop_lamW", 0.0))
        model.load_state_dict(ck["state_dict"])
        model.eval()
        cfg = method_config(model)
        pc = param_counts(model)
        label = config_label(model)
        seed = a["seed"]
        tags = dict(method=a["method"], config=label, seed=seed, sigma=a["sigma"],
                    d=cfg.get("d"), Dh=cfg.get("Dh"), Dz=cfg.get("Dz"), Dp=cfg.get("Dp"),
                    lamW=cfg.get("lamW"), lamV=cfg.get("lamV"), stopgrad=cfg.get("stopgrad"),
                    train_H=cfg.get("train_H"), beta=a["beta"], train_steps=a["steps"],
                    n_params=pc["n_params"], n_params_total=pc["n_params_total"])
        plan_kw = dict(beta=a["beta"], horizon=a["plan_horizon"], pop=a["plan_pop"],
                       n_elite=a["plan_elites"], iters=a["plan_iters"])
        controllers = ["model"]
    elif args.refs:
        env = ring_env(sigma=args.sigma, slip=args.slip, scale=1.0)
        model = None
        seed = args.seed
        label = "reference"
        tags = dict(method="ref", config=label, seed=seed, sigma=args.sigma)
        controllers = list(rt.REF_CONTROLLERS)
    else:
        raise SystemExit("need --model-dir or --refs")
    oenv = oracle_env_for(env)

    default_window, default_T = rt.DARK_WINDOW, dict(rt.TASK_T)
    summ_all, eps_all, info = [], [], dict(tags, pcell_version=pcell.__version__)
    for L in [int(x) for x in args.lengths.split(",")]:
        lo, hi = args.start, args.start + L - 1
        rt.DARK_WINDOW = (lo, hi)
        rt.TASK_T = dict(default_T, darkness=hi + 1)
        t0 = time.time()
        summ, eps = rt.eval_tasks(env, model, ["darkness"], controllers, n_episodes=args.episodes, seed=seed,
                                  oracle_env=oenv, threads=args.threads, **plan_kw)
        wall = time.time() - t0
        for df in (summ, eps):
            df.insert(0, "task_T", hi + 1)
            df.insert(0, "dark_end", hi)
            df.insert(0, "dark_start", lo)
            df.insert(0, "dark_len", L)
            for k, v in reversed(list(dict(tags, test_env="none").items())):
                df.insert(0, k, v)
        summ_all.append(summ)
        eps_all.append(eps)
        info[f"plan_wall_s[L={L}]"] = wall
        print(f"[dark_sweep] {label} seed={seed} L={L} window=({lo},{hi}) T={hi + 1} "
              + " ".join(f"{c}={s:.3f}" for c, s in zip(summ.controller, summ.success_rate)), flush=True)
    rt.DARK_WINDOW, rt.TASK_T = default_window, default_T
    pd.concat(summ_all, ignore_index=True).to_csv(os.path.join(args.out, "plan.csv"), index=False)
    pd.concat(eps_all, ignore_index=True).to_csv(os.path.join(args.out, "plan_episodes.csv"), index=False)
    info["total_wall_s"] = time.time() - t_start
    pd.DataFrame([info]).to_csv(os.path.join(args.out, "run_info.csv"), index=False)


if __name__ == "__main__":
    main()
