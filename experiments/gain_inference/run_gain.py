"""Test-time gain-inference runs (standard task, frozen weights).

Every run loads a trained checkpoint, scales the light profile by `gain`, wraps the unchanged planner in
`GainCEM` and plays 200 episodes with the environment and planner seeds of the original evaluation, so all
variants of one checkpoint face the same starts, slips and noise.

    python run_gain.py --list                      # print the 72 runs
    python run_gain.py --workers 2                 # run all of them (resumable: finished runs are skipped)
    python run_gain.py --only d16_bank_g0.8_s0     # run one

Writes one CSV per run to runs/ (one row per episode) and, when all are done, their concatenation to episodes.csv.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODELS = os.path.join(HERE, "..", "..", "models")
CKPT = {"d16": os.path.join(MODELS, "robustness", "noise", "eop_d16_sig0.05_s{s}", "model.pt"),
        "d8": os.path.join(MODELS, "capacity", "eop_d8_s{s}", "model.pt")}
GRID41 = np.exp(np.linspace(np.log(0.6), np.log(1 / 0.6), 41))        # post hoc grid; contains g = 1


def jobs():
    plan = [("d16", "none", (0.7, 0.9, 1.1, 1.3), {}),                 # 0.8, 1.0, 1.2: robustness runs
            ("d16", "bank", (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3), dict(rho=1.0)),
            ("d16", "known", (0.8, 1.2), {}),
            ("d16", "online", (0.8, 1.0, 1.2), dict(lr=0.005)),
            ("d16", "bank41", (0.8, 1.0, 1.2), dict(rho=1.0, grid=GRID41)),
            ("d8", "none", (0.8, 1.2), {}),                            # 1.0: capacity runs
            ("d8", "bank", (0.8, 1.0, 1.2), dict(rho=1.0))]
    return [dict(name=f"{m}_{v}_g{g}_s{s}", model=m, variant=v, gain=g, seed=s, params=p)
            for m, v, gains, p in plan for g in gains for s in (0, 1, 2)]


def run_job(job, outdir, episodes=200):
    import torch
    from pcell import ring_tasks
    from pcell.ring_eval import ring_env
    from pcell.ring_methods import build_method
    from gaincem import GainCEM
    torch.set_num_threads(1)
    out = os.path.join(outdir, job["name"] + ".csv")
    if os.path.exists(out):
        return
    ck = torch.load(CKPT[job["model"]].format(s=job["seed"]), map_location="cpu", weights_only=False)
    a = ck["args"]
    assert int(a["seed"]) == job["seed"]
    model = build_method("eop", ring_env(sigma=a["sigma"], slip=a["slip"], scale=1.0), d=a["d"], K=a["K"], M=a["M"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    env = ring_env(sigma=a["sigma"], slip=a["slip"], scale=job["gain"])
    ctl = GainCEM(model, env.A, variant=job["variant"].replace("41", ""), g_true=job["gain"], beta=1.0, horizon=15,
                  pop=128, n_elite=16, iters=4, seed=job["seed"], stick=0.5, keep_elites=True, **job["params"])
    t0 = time.time()
    df, _ = ring_tasks.run_task(env, ctl, task="standard", n_episodes=episodes, seed=job["seed"])
    ghat = np.exp(torch.stack(ctl.hist).numpy())                       # (step, episode) gain estimate
    for t in (5, 10, 20, 40, 60):
        df[f"ghat_t{t}"] = ghat[t - 1]
    for i, k in enumerate(("model", "variant", "gain", "seed")):
        df.insert(i, k, job[k]) if k not in df else df.__setitem__(k, job[k])
    df.to_csv(out, index=False)
    print(f"{job['name']}: success {df.success.mean():.3f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--only", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = p.parse_args()
    J = jobs()
    if args.list:
        print("\n".join(j["name"] for j in J))
        sys.exit()
    os.makedirs(args.out, exist_ok=True)
    if args.only:
        run_job(next(j for j in J if j["name"] == args.only), args.out)
    elif args.workers > 1 and args.part is None:
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--workers", str(args.workers),
                                "--part", str(i), "--out", args.out]) for i in range(args.workers)]
        code = max(q.wait() for q in ps)
        files = [os.path.join(args.out, j["name"] + ".csv") for j in J]
        if code == 0 and all(map(os.path.exists, files)):              # the table behind results/gain_inference
            import pandas as pd
            pd.concat(map(pd.read_csv, files)).to_csv(os.path.join(HERE, "episodes.csv"), index=False)
        sys.exit(code)
    else:
        for i, j in enumerate(J):
            if args.part is None or i % args.workers == args.part:
                run_job(j, args.out)
