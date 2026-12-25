"""Command-line entry point for the ring method comparison (pcell v2).

    python -m pcell.ring_run --method eop|B|C|D|E|F|G --seed S \
        [--d 16 --K 3] [--Dh 2 --Dz 1 --Dp 4] [--sigma 0.05 --steps 1500] \
        [--lamW --lamV --gamma 1 --stopgrad 1 --train_H 1 --beta 1.0] \
        [--plan --tasks standard,darkness --plan-episodes 200 --controllers model,random,...] \
        [--shift slip=0.15 --shift scale=0.8 ...] [--counterfactual] [--load DIR/model.pt] --out DIR

Trains on the default ring (slip 0.05, light scale 1, noise --sigma) and evaluates on the training
environment ('none') and on every --shift environment (test-time shift of the same trained model;
use --no-default-eval to skip 'none').  Writes into DIR: train_log.csv, pred.csv,
latent_metrics.csv, probes.csv, probes_time.csv, counterfactual.csv, plan.csv, plan_episodes.csv,
run_info.csv (one row: configuration, exact parameter counts, wall times) and model.pt.
Every CSV row carries the tags method, config, seed, sigma, test_env and the capacity knobs.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from .train import train_model, set_threads
from .ring_methods import (METHODS, JEPA_METHODS, build_method, fit_probe, method_config, param_counts)
from .ring_eval import (ring_env, oracle_env_for, parse_shift, make_data, fit_scales, eval_prediction_v2,
                        latent_metrics, eval_probes_v2, eval_counterfactual, ORACLE_MIN_SIGMA)
from .ring_tasks import TASKS, ALL_CONTROLLERS, eval_tasks


def config_label(model) -> str:
    m = model.method
    if m == "eop":
        lab = f"eop_d{model.cfg.d}"
        if model.cfg.K != 3:
            lab += f"_K{model.cfg.K}"
        if model.train_H != 10:
            lab += f"_H{model.train_H}"
        if model.lamP:
            lab += f"_P{model.lamP:g}"
        if model.lamW:
            lab += f"_W{model.lamW:g}"
        return lab
    if m == "B":
        lab = f"B_Dp{model.Dp}"
    elif m == "C":
        lab = f"C_Dh{model.Dh}_Dp{model.Dp}"
    else:
        lab = f"{m}_Dh{model.Dh}_Dz{model.Dz}_Dp{model.Dp}"
        from .ring_methods import JEPA_DEFAULTS
        dflt = JEPA_DEFAULTS[m]
        if model.lamW != dflt["lamW"]:
            lab += f"_lamW{model.lamW:g}"
        if model.lamV != dflt["lamV"]:
            lab += f"_lamV{model.lamV:g}"
        if model.gamma != 1.0:
            lab += f"_gamma{model.gamma:g}"
        if not model.stopgrad:
            lab += "_nosg"
        if model.probe_mode != "post" and not (model.train_H > 1 and model.probe_mode == "joint_detached"):
            lab += f"_probe-{model.probe_mode}"
    if model.train_H != 1:
        lab += f"_tH{model.train_H}"
    return lab


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m pcell.ring_run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d", type=int, default=16, help="EOP latent dimension")
    p.add_argument("--K", type=int, default=3, help="EOP inference steps")
    p.add_argument("--M", type=int, default=32, help="EOP number of RBFs")
    p.add_argument("--Dh", type=int, default=2, help="recurrent state size (C, D-G)")
    p.add_argument("--Dz", type=int, default=1, help="JEPA latent size")
    p.add_argument("--Dp", type=int, default=4, help="MLP hidden width (B-G; probe q for D-G)")
    p.add_argument("--sigma", type=float, default=0.05, help="observation noise of the training env")
    p.add_argument("--slip", type=float, default=0.05, help="slip of the training env")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tseq", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--lamW", type=float, default=None, help="OT weight (default from the method letter)")
    p.add_argument("--lamV", type=float, default=None, help="variance weight (default from the method letter)")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--eop-lamP", dest="eop_lamP", type=float, default=0.0,
                   help="EOP only: pointwise prior/posterior latent-displacement loss weight (v2.1)")
    p.add_argument("--eop-lamW", dest="eop_lamW", type=float, default=0.0,
                   help="EOP only: action-conditioned W2 prior/posterior latent-displacement loss weight (v2.1)")
    p.add_argument("--stopgrad", type=int, default=1, help="stop-gradient on the JEPA target z_{t+1}")
    p.add_argument("--train_H", "--train-H", dest="train_H", type=int, default=None,
                   help="training rollout horizon (default: eop 10, B-G 1)")
    p.add_argument("--n-proj", type=int, default=32, help="sliced-W2 projections per batch (Dz > 1)")
    p.add_argument("--probe-mode", default="post", choices=["post", "joint_detached", "joint"])
    p.add_argument("--beta", type=float, default=1.0, help="planning discount")
    p.add_argument("--kmax", type=int, default=30)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--controllers", default=",".join(ALL_CONTROLLERS))
    p.add_argument("--plan-episodes", type=int, default=200)
    p.add_argument("--plan-horizon", type=int, default=15)
    p.add_argument("--plan-pop", type=int, default=128)
    p.add_argument("--plan-elites", type=int, default=16)
    p.add_argument("--plan-iters", type=int, default=4)
    p.add_argument("--shift", action="append", default=[],
                   help="test-time shift, e.g. slip=0.15 | scale=0.8 | scale=1.2 (repeatable)")
    p.add_argument("--no-default-eval", action="store_true", help="skip evaluation on the training env")
    p.add_argument("--counterfactual", action="store_true")
    p.add_argument("--cf-reps", type=int, default=8)
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--load", default=None, help="load model.pt instead of training")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def _tag(df, tags):
    for k, v in reversed(list(tags.items())):
        df.insert(0, k, v)
    return df


def main(argv=None):
    args = parse_args(argv)
    set_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    verbose = not args.quiet
    t_start = time.time()
    base = dict(sigma=args.sigma, slip=args.slip, scale=1.0)
    train_env = ring_env(**base)
    torch.manual_seed(args.seed)
    model = build_method(args.method, train_env, d=args.d, K=args.K, M=args.M, Dh=args.Dh, Dz=args.Dz,
                         Dp=args.Dp, lamW=args.lamW, lamV=args.lamV, gamma=args.gamma,
                         stopgrad=bool(args.stopgrad), train_H=args.train_H, n_proj=args.n_proj,
                         probe_mode=args.probe_mode, eop_lamP=args.eop_lamP, eop_lamW=args.eop_lamW)
    cfg = method_config(model)
    label = config_label(model)
    pc = param_counts(model)
    tags = dict(method=args.method, config=label, seed=args.seed, sigma=args.sigma,
                d=cfg.get("d"), Dh=cfg.get("Dh"), Dz=cfg.get("Dz"), Dp=cfg.get("Dp"),
                lamW=cfg.get("lamW"), lamV=cfg.get("lamV"), stopgrad=cfg.get("stopgrad"),
                train_H=cfg.get("train_H"), beta=args.beta, train_steps=args.steps,
                n_params=pc["n_params"], n_params_total=pc["n_params_total"])
    info = dict(**cfg, config=label, seed=args.seed, sigma=args.sigma, slip=args.slip,
                train_steps=args.steps, batch=args.batch, tseq=args.tseq, lr=args.lr, clip=args.clip,
                beta=args.beta, torch_threads=torch.get_num_threads(), diverged=0)
    if verbose:
        print(f"[ring_run] {label} seed={args.seed} params={pc} steps={args.steps}", flush=True)

    # ---------------------------------------------------------------- training
    t0 = time.time()
    if args.load:
        ck = torch.load(args.load, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log = pd.DataFrame()
    else:
        try:
            log = train_model(model, train_env, steps=args.steps, batch=args.batch, tseq=args.tseq,
                              H=getattr(model, "train_H", 10), lr=args.lr, clip=args.clip, seed=args.seed,
                              threads=args.threads, verbose=verbose)
        except FloatingPointError as e:          # record divergence instead of crashing silently
            info.update(diverged=1, diverge_msg=str(e), train_wall_s=time.time() - t0,
                        total_wall_s=time.time() - t_start)
            pd.DataFrame([info]).to_csv(os.path.join(args.out, "run_info.csv"), index=False)
            print(f"[ring_run] DIVERGED: {e}", flush=True)
            return info
    info["train_wall_s"] = time.time() - t0
    if args.method in JEPA_METHODS:
        t1 = time.time()
        info.update(fit_probe(model, train_env, seed=args.seed))
        info["probe_fit_wall_s"] = time.time() - t1
    s_k = fit_scales(model, train_env, kmax=args.kmax)
    if s_k is not None:
        info.update(s_k1=float(s_k[0]), s_k10=float(s_k[9]), s_k30=float(s_k[-1]))
    if len(log):
        _tag(log, tags).to_csv(os.path.join(args.out, "train_log.csv"), index=False)
    torch.save(dict(state_dict=model.state_dict(), args=vars(args), info=info, config=cfg),
               os.path.join(args.out, "model.pt"))

    # ---------------------------------------------------------------- evaluations
    specs = ([] if args.no_default_eval else ["none"]) + list(args.shift)
    out = {k: [] for k in ("pred", "latent", "probes", "probes_time", "cf", "plan", "plan_eps")}
    for spec in specs:
        tlabel, kw = parse_shift(spec, base)
        tenv = ring_env(**kw)
        oenv = oracle_env_for(tenv)
        report_kl = tenv.sigma >= ORACLE_MIN_SIGMA
        tt = dict(tags, test_env=tlabel)
        data = make_data(tenv, oenv, "test")
        t1 = time.time()
        pred = eval_prediction_v2(model, tenv, data, oenv, kmax=args.kmax, report_kl=report_kl, threads=args.threads)
        out["pred"].append(_tag(pred, tt))
        lm = latent_metrics(model, tenv, data)
        out["latent"].append(_tag(lm, tt))
        info[f"pred_wall_s[{tlabel}]"] = time.time() - t1
        if verbose:
            sel = pred[pred.k.isin([1, 10, 30])][["k", "mae", "mae_true", "mae_vs_oracle", "kl"]]
            print(f"-- test_env={tlabel}\n" + sel.to_string(index=False), flush=True)
        if not args.no_probes:
            t2 = time.time()
            pooled, by_t = eval_probes_v2(model, tenv, data, seed=args.seed, threads=args.threads)
            out["probes"].append(_tag(pooled, tt))
            out["probes_time"].append(_tag(by_t, tt))
            info[f"probe_wall_s[{tlabel}]"] = time.time() - t2
        if args.counterfactual:
            t3 = time.time()
            cf = eval_counterfactual(model, tenv, data, oenv, n_rep=args.cf_reps, seed=args.seed,
                                     report_kl=report_kl)
            out["cf"].append(_tag(cf, tt))
            info[f"cf_wall_s[{tlabel}]"] = time.time() - t3
        if args.plan:
            t4 = time.time()
            tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
            ctrls = [c.strip() for c in args.controllers.split(",") if c.strip()]
            summ, eps = eval_tasks(tenv, model, tasks, ctrls, n_episodes=args.plan_episodes, seed=args.seed,
                                   oracle_env=oenv, beta=args.beta, horizon=args.plan_horizon,
                                   pop=args.plan_pop, n_elite=args.plan_elites, iters=args.plan_iters,
                                   threads=args.threads, verbose=verbose)
            out["plan"].append(_tag(summ, tt))
            out["plan_eps"].append(_tag(eps, tt))
            info[f"plan_wall_s[{tlabel}]"] = time.time() - t4
    files = dict(pred="pred.csv", latent="latent_metrics.csv", probes="probes.csv", probes_time="probes_time.csv",
                 cf="counterfactual.csv", plan="plan.csv", plan_eps="plan_episodes.csv")
    for k, fn in files.items():
        if out[k]:
            pd.concat(out[k], ignore_index=True).to_csv(os.path.join(args.out, fn), index=False)
    info["total_wall_s"] = time.time() - t_start
    pd.DataFrame([info]).to_csv(os.path.join(args.out, "run_info.csv"), index=False)
    if verbose:
        print(f"[ring_run] done in {info['total_wall_s']:.1f}s -> {args.out}", flush=True)
    return info


if __name__ == "__main__":
    main()
