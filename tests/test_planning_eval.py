import numpy as np
import torch

from pcell import make_env, build_model
from pcell.planning import success_from_states, cem_plan, run_episodes, BeliefCEMController, eval_planning
from pcell.oracle import BayesOracle
from pcell.evaluate import eval_prediction, make_eval_data


def test_success_rule_ring_requires_hold():
    env = make_env("ring")
    g = int(np.flatnonzero(env.goal)[0])
    s = np.array([[5, g, g, g, g, 3, g, g, g, g, g, 1],
                  [5, g, g, g, g, 3, 3, 3, 3, 3, 3, 3]])
    succ, steps = success_from_states(env, s)
    assert succ.tolist() == [True, False] and steps[0] == 10


def test_cem_finds_best_sequence():
    target = torch.tensor([2, 0, 1, 1, 2])
    score = lambda seqs: (seqs == target).float().sum(-1)  # noqa: E731
    a, probs, _ = cem_plan(score, n=4, A=3, horizon=5, pop=128, n_elite=16, iters=6,
                        gen=torch.Generator().manual_seed(0))
    assert (a == 2).all()


def test_belief_push_torch_matches_numpy():
    env = make_env("arena")
    c = BeliefCEMController(env)
    rng = np.random.default_rng(0)
    b = rng.random((40, env.S)) * env.valid
    b /= b.sum(1, keepdims=True)
    a = rng.integers(0, env.A, 40)
    ref = BayesOracle(env).push(b, a)
    out = c.push_t(torch.as_tensor(b, dtype=torch.float32), torch.as_tensor(a)).numpy()
    assert np.allclose(out, ref, atol=1e-6)


def test_truestate_planner_solves_ring():
    env = make_env("ring")
    summ, _ = eval_planning(env, None, ["truestate", "random"], n_episodes=40, T=60, seed=0)
    sr = dict(zip(summ.controller, summ.success_rate))
    assert sr["truestate"] > 0.9 and sr["random"] < sr["truestate"]


def test_eval_prediction_oracle_like_model_runs():
    env = make_env("ring")
    m = build_model("cell", env)
    data = make_eval_data(env, "test", n=16, T=100)
    df = eval_prediction(m, env, data, kmax=5)
    assert list(df.k) == [1, 2, 3, 4, 5]
    assert (df.kl >= -1e-6).all() and np.isfinite(df.nll).all()
    assert (df.nll >= df.nll_oracle - 0.05).all()


def test_posterior_sampling_planner_beats_open_loop_on_ring():
    from pcell.envs import make_env
    from pcell.planning import eval_planning
    env = make_env("ring")
    summ, _ = eval_planning(env, None, controllers=("oracle", "oracle_ps"), n_episodes=60, seed=3)
    sr = dict(zip(summ.controller, summ.success_rate))
    assert sr["oracle_ps"] >= 0.9
    assert sr["oracle_ps"] >= sr["oracle"]
