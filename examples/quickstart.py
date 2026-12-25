"""Load the 514-parameter model from the paper, follow it for a few steps, and let it plan.

    python examples/quickstart.py            # about 20 s on one CPU core
"""
import os

import numpy as np
import torch

from pcell.oracle import BayesOracle
from pcell.envs import sample_trajectories
from pcell.ring_eval import ring_env
from pcell.ring_methods import build_method, param_counts
from pcell.ring_tasks import eval_tasks

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
torch.set_num_threads(1)

# 1. the world: 24 positions, one noisy light reading per step
env = ring_env(sigma=0.05, slip=0.05)

# 2. a trained checkpoint (weights plus the arguments it was trained with)
ckpt = torch.load(os.path.join(ROOT, "models", "capacity", "eop_d8_s0", "model.pt"), map_location="cpu", weights_only=False)
args = ckpt["args"]
model = build_method("eop", env, d=args["d"], K=args["K"], M=args["M"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
print(f"EOP with d = {args['d']}: {param_counts(model)['n_params']} learned parameters")

# 3. filter one random walk and predict the next reading from the latent state
data = sample_trajectories(env, 1, 21, np.random.default_rng(0))
obs, act = torch.tensor(data["obs"], dtype=torch.float32), torch.tensor(data["actions"], dtype=torch.long)
with torch.no_grad():
    latent, _ = model.filter(obs, act)                                    # (1, 21, d)
    pred = [model.rollout_mean(latent[:, t], act[:, t:t + 1]).item() for t in range(20)]
beliefs, _ = BayesOracle(env).filter(data["obs"], data["actions"])       # exact filtering posterior, for reference
print("\nstep  position  reading  next reading: predicted / observed   exact filter's top position")
for t in range(0, 20, 3):
    print(f"{t:4d}  {data['states'][0, t]:8d}  {obs[0, t]:7.3f}  {pred[t]:23.3f} / {obs[0, t + 1]:.3f}  {beliefs[0, t].argmax():12d} (p = {beliefs[0, t].max():.2f})")

# 4. plan in the latent state: reach the brightest position (x = 0) and hold it for 5 steps
summary, _ = eval_tasks(env, model, tasks=["standard"], controllers=["model", "reactive"], n_episodes=50, seed=0)
print("\n" + summary[["controller", "success_rate", "steps_mean", "n_episodes"]].to_string(index=False))
