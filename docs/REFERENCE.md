# Reference: models, commands and output columns

This page documents the package behind [arXiv:2612.30235](https://arxiv.org/abs/2612.30235). It uses the names in the code; the README maps them to the paper's terms (`oracle` = exact Bayes filter, `belief` = filtering posterior, `cell` / `eop` = the paper's model).

The package has two layers. The base layer (`envs`, `oracle`, `models`, `train`, `evaluate`, `planning`, `run`) holds the simulator, the exact filter, the model, its baselines and the planner; `results/ring_main` comes from it. The ring layer (`ring_methods`, `ring_eval`, `ring_tasks`, `ring_run`) adds the control models, counterfactual tests, the darkness task and test-time shifts; the other result folders come from it. "Design note" below means an unpublished specification of the control models B–G, whose equation numbers are not those of the paper.

## Conventions

```
s_0 ~ init (uniform over valid states), o_0 = mu(s_0) + N(0, sigma^2)
a_t is chosen after o_t;  s_{t+1} ~ P[a_t](s_t, .);  o_{t+1} = mu(s_{t+1}) + noise
arrays (B, T): states[:, t] = s_t, obs[:, t] = o_t, actions[:, t] = a_t (last action unused)
posterior latent h_t / belief b_t: after seeing o_t
k-step prediction from origin t:  p(o_{t+k} | o_{0:t}, a_{0:t+k-1}) uses actions[:, t:t+k]
```

## Worlds

Common attributes: `S, A, P (A,S,S), succ (A,S), noop (S,), slip, mu (S,), sigma, init (S,), valid (S,),
goal (S,), goal_hold, obs_range, factor_names, factor_shape, factors(states), action_names,
behaviour_policy()`; methods `reset(B, rng)`, `step(states, actions, rng)`, `observe(states, rng)`.
`P[a] = (1-slip)·D[succ[a]] + slip·D[noop]` (a slip = the action fails).

* **ring (E1)**: 24 positions, actions {left, stay, right}. Light: base 0.1 + Gaussian bumps on ring
  distance, global max 1.0 at x=0 (width 3.5), local max 0.6 at x=10 (width 1.5).  92% of positions
  share their intensity (|ΔL| < 2σ) with ≥3 positions.  Task: at x=0 for ≥5 consecutive steps by step 60.
* **arena (E2)**: 7×7×4 headings = 196 states (192 valid: the light cell (5,3) is impassable);
  actions {forward, turn-left (CCW), turn-right}. Reading = 0.05 + I0·max(0,cos)/(1+d²/4) with line
  of sight, else 0.05; I0 = 1.1875 so the reading is 1.0 when 4-adjacent and facing the light.
  Thin occluding wall x=3.5, y∈[2.5,4.5] blocks movement and sight (dark wedge = 38% of cells).
  Task: adjacent to and facing the light (4 goal states) by step 60.
* **lamp (E3)**: 16 positions × lamp{off,on} × phase{0..7} = 256 states; actions {left, stay, right,
  press}; press toggles the lamp only at x=0; lamp at x=8 (profile 0.9·exp(-d²/(2·1.5²))); ambient
  0.1 + 0.1 sin(2π·phase/8), phase advances every step (also on slips).  Task: lamp on and agent at
  x=8 by step 60 (random initial lamp state).
* **behaviour policy**: sticky random actions (repeat w.p. 0.8).  Lamp: sticky walk over
  {left, stay, right} plus a one-shot 'press' interrupt w.p. 0.25 per step (≈44% of 64-step episodes
  toggle the lamp; with press as an ordinary sticky action only ≈20% did).

## Base layer: modules

| module | content |
|---|---|
| `pcell/envs.py` | `DiscretePOMDP` (batched numpy simulator + exact tensors), `make_env('ring'\|'arena'\|'lamp')`, `StickyRandomPolicy`, `sample_trajectories` |
| `pcell/oracle.py` | `BayesOracle` (filter, k-step predictive mixtures, exact NLL, grid densities), `make_grid`, `kl_on_grid` |
| `pcell/models.py` | `PredictiveCell`, `WindowModel`, `GRUBaseline`, `Persistence`, `CellConfig`, `build_model`, `count_params` |
| `pcell/train.py` | `train_model` (fresh behaviour data every step), `DEFAULT_STEPS` |
| `pcell/evaluate.py` | `make_eval_data`, `eval_prediction`, `eval_probes`, `fit_gaussian_scales`, `quadrature_error` |
| `pcell/planning.py` | `cem_plan`, `LatentCEMController`, `BeliefCEMController` (oracle / true-state), reactive climbers, `run_episodes`, `eval_planning` |
| `pcell/run.py` | CLI |
| `tests/` | unit tests |

## Base layer: Python interface

```python
import numpy as np, torch
from pcell import make_env, build_model, count_params, BayesOracle, sample_trajectories
from pcell.train import train_model
from pcell.evaluate import make_eval_data, eval_prediction, eval_probes, fit_gaussian_scales
from pcell.planning import eval_planning

env = make_env("ring", sigma=0.05)
model = build_model("cell", env, d=16, K=3)          # cell|amortised|window|gru|noaction|noinfer|persistence
print(count_params(model))
log = train_model(model, env, steps=1500, H=10, seed=0)    # tidy DataFrame (train/val rows)
if model.kind == "gaussian":                          # gru, persistence: fit s_k on validation data
    fit_gaussian_scales(model, env)
data = make_eval_data(env, "test")                   # fixed 512 x 100 set (seed 10000) + oracle beliefs
pred = eval_prediction(model, env, data)             # per k=1..30: nll, nll_oracle, kl, mae, ... (+ _se)
pooled, by_t = eval_probes(model, env, data)         # probe accuracies / belief R^2 / KL
summary, episodes = eval_planning(env, model, ["model", "memoryless", "random", "reactive", "oracle", "truestate"])

# oracle directly
orc = BayesOracle(env)
d = sample_trajectories(env, 8, 50, np.random.default_rng(0))
beliefs, loglik = orc.filter(d["obs"], d["actions"])        # (B,T,S), (B,T) one-step log p(o_t|past)
for out in orc.predictive(beliefs, d["obs"], d["actions"], t_idx=np.arange(10, 20), kmax=30):
    out["k"], out["logp_obs"], out["mean"], out["b"]          # exact k-step predictive mixture
```

Model interface (all latent models): `filter(obs, actions) -> (posts, priors)` (B,T,d);
`trans(h, a)`; `loss(obs, actions, H)`; `online_init(n)`, `online_step(state, o, a_prev)`;
`rollout_mean(h, actions)`.  Energy models (`kind='energy'`) also expose `head.log_prob(o, h)`,
`head.grid_logp(h)`, `head.mean_obs(h)`, `head.nll_grad(o, h)` (analytic gradient), `rbf.grid`.

### The model
* transition `h0_t = tanh(A_{a_{t-1}} h_{t-1} + c_{a_{t-1}})`, `h0_0 = h_init` (learned);
* energy `E(o|h) = -(W h + b)·phi(o)`, phi = 32 Gaussian RBFs on [-0.3, 1.3] (std = centre spacing),
  `p(o|h) = exp(-E)/Z(h)`, Z by trapezoid quadrature on a 200-point grid → exact normalised 1-D density;
* inference (`inference='gradient'`): K (=3) steps
  `h ← h + η[Wᵀ(phi(o_t) − E_{p(·|h)}phi) − λ(h − h0_t)]` = gradient descent on
  `F(h) = −log p(o_t|h) + λ/2‖h − h0_t‖²`; η, λ learnable via softplus (init 0.5, 1.0);
* `inference='amortised'`: `h = h0 + σ(V z + v) ⊙ tanh(U z + u)`, `z = [h0, phi(o) − E_{p(·|h0)}phi]` (K ignored unless K=0);
* `noaction`: one shared transition matrix; `noinfer`: K=0 (no observation correction).

`count_params(model)` gives the exact number of learned parameters.

### Training objective
Each Adam step draws 64 fresh behaviour sequences of length 64 from the uniform start distribution.
Loss = mean over all (t, k≤H) of −log p(o_{t+k}|h_{t+k}) with h rolled open-loop from every posterior
h_t using the true future actions (all B·T rollouts in parallel), + mean_t −log p(o_t|h0_t).
GRU: same structure with squared error.  Adam lr 3e-3, grad-norm clip 1.0, cosine decay to 10%.

## Base layer: command line and output files

```bash
python -m pcell.run --env ring|arena|lamp \
   --model cell|amortised|window|gru|noaction|noinfer|persistence \
   --seed 0 --d 16 --H 10 --K 3 --sigma 0.05 --steps 1500 --out runs/ring_cell_s0 [--plan]
```
Other options: `--slip`, `--batch`, `--tseq`, `--lr`, `--clip`, `--no-cosine`, `--eta-init`,
`--lam-init`, `--rbf-width`, `--M`, `--G`, `--kmax`, `--threads` (default 1), `--no-probes`,
`--load model.pt` (evaluate without training), planning: `--controllers model,memoryless,random,reactive,oracle,truestate`,
`--plan-episodes 200`, `--plan-T 60`, `--plan-horizon 15`, `--plan-pop 128`, `--plan-elites 16`, `--plan-iters 4`.

Outputs in `--out`:

| file | content |
|---|---|
| `train_log.csv` | step, time_s, split (train/val), loss, prior_nll, roll_nll, nll_k1, nll_kH (or MSE analogues), grad_norm, lr, eta, lam |
| `pred.csv` | per k = 1..30: nll, nll_oracle, nll_gap, mae, mae_oracle, mae_true, kl (each with `_se` over 512 test trajectories); origins t∈[20,70) |
| `probes.csv` | probe (linear/mlp/chance/oracle_map/ridge/mean_belief/oracle), target (state, factors, belief), metric (accuracy/r2/kl/entropy), value |
| `probes_time.csv` | probe accuracy vs time since reset t=1..60 (linear, mlp, oracle_map) |
| `plan.csv` | controller, success_rate, success_se, steps_mean, steps_median, return_mean, return_se, n_episodes, wall_s |
| `plan_episodes.csv` | per-episode success, steps, return |
| `run_info.csv` | key/value: n_params, steps, wall times (train/pred/probe/plan/total), fitted s_k |
| `model.pt` | `state_dict`, CLI args, config |

All CSVs carry env, model, seed, d, H, K, sigma columns for concatenation.

**Saving time in parallel tracks.** The `random`, `reactive`, `oracle` and `truestate` controllers do
not depend on the model; the belief planners are the slowest part (≈1–2 min per 200 episodes on
arena/lamp).  Run them once per env/seed, e.g.
`python -m pcell.run --env arena --model persistence --plan --controllers random,reactive,oracle,truestate --out runs/arena_ctrl_s0`,
and use `--plan --controllers model,memoryless` for the model runs.

## Ring layer: methods

Notation: o_t scalar reading, a_t ∈ {left, stay, right} chosen after o_t (conventions above),
onehot(a) ∈ R³; MLP_Dp(x) = W₂ tanh(W₁x + b₁) + b₂ with hidden width Dp (Dp = 0 → linear).

| name | method | latent used for probes / planning | objective | parameters (exact) |
|---|---|---|---|---|
| `eop` | **energy-based observation prediction (EOP)** with prediction-error state inference = `PredictiveCell` of the base layer (`inference='gradient'`): prior h⁰_t = tanh(A_{a_{t−1}} h_{t−1} + c_{a_{t−1}}); K=3 gradient steps on F(h) = −log p(o_t∣h) + λ/2‖h − h⁰_t‖²; quadrature-normalised RBF energy density p(o∣h) ∝ exp((Wh+b)·φ(o)), M = 32 RBFs | h_t (d) | multi-step NLL, H = 10 (+ prior NLL) | 3(d²+d) + (32d+32) + d + 2 → d=1: 73, 2: 118, 4: 226, 8: 514, 16: 1378, 32: 4258 |
| `B` | memoryless forward predictor: ô_{t+1} = MLP_Dp(o_t, onehot a_t); k-step by feeding back its own prediction | o_t (1) | MSE | 6Dp + 1 → Dp=4: 25, 16: 97 |
| `C` | tiny recurrent observation predictor: h_t = tanh(W_h h_{t−1} + W_o o_t + W_a onehot a_{t−1} + b) (design note eq. 11); ô_{t+1} = MLP_Dp(h_t, onehot a_t); open-loop rollouts feed ô back into the recurrence | h_t (Dh) | MSE | Dh² + 5Dh + (Dh+3)Dp + 2Dp + 1 → (2,4): 43, (8,16): 313 |
| `D` | minimal JEPA: same recurrence; z_t = f_θ(o_t, h_t) = MLP_Dp → R^Dz (eq. 12); Δẑ_t = g_φ(z_t, h_t, a_t) = MLP_Dp (eq. 14); ẑ_{t+1} = z_t + Δẑ_t (eq. 15); Δz_t = sg(z_{t+1}) − z_t (eq. 16) | [h_t, z_t] (Dh+Dz) | L_pair + λ_V L_var | core: rec + (1+Dh)Dp+Dp+DpDz+Dz + (Dz+Dh+3)Dp+Dp+DpDz+Dz; probe q: DzDp+2Dp+1 → (Dh,Dz,Dp)=(2,1,4): 68 + 13, (8,4,16): 656 + 97 |
| `E` | OT-JEPA: D plus Wasserstein transition matching | [h, z] | L_pair + λ_W L_OT + λ_V L_var | as D |
| `F` | OT without variance term | [h, z] | L_pair + λ_W L_OT | as D |
| `G` | OT only | [h, z] | L_OT | as D |

* L_pair = mean_i ‖Δẑ_i − Δz_i‖²₂ (eq. 17, summed over dimensions).
* L_var = mean_d [max(0, γ − Std(z_d))]², Std over all B·T latents of the batch, Std = √(Var + 1e-4); γ = 1, λ_V = 1 (eq. 18).
* L_OT = mean over actions present in the batch of W²₂({Δẑ_i}, {Δz_i} : a_i = a) (eqs. 19–25), λ_W = 1.
  Dz = 1: exact sorted 1-D W²₂ (`w2_sorted_1d`; unit test: equals the brute-force optimal assignment).
* Method letters only set the default weights (D: λ_W=0, λ_V=1; E: 1, 1; F: 1, 0; G: L_pair weight 0, λ_W=1, λ_V=0);
  `--lamW/--lamV` override them (the effective values are written to `run_info.csv`).
* Parameter counts are exact learnable-parameter counts (`param_counts`), checked against the closed
  forms (`expected_param_counts`) in the tests.  For D–G the light probe q is reported separately
  (`n_params_probe`) and in `n_params_total`.  EOP's capacity knob is d (its 32-RBF head adds 32d+32);
  B/C/D–G use Dh, Dz, Dp (design note sweep: Dz ∈ {1,2,4,8}, Dh ∈ {0,1,2,4,8}, Dp ∈ {1,2,4,8,16}).
  `Dh = 0` is supported (no memory).

### Common interface (`ring_methods` docstring)
```
loss(obs, actions, H=None, prior_weight=1.0) -> (loss, info)   # training objective (used by train_model)
filter(obs, actions) -> (latents (B,T,d), aux)                  # filtered latent after o_t (for probes)
rollout_mean(latent, actions (N,K)) -> (N,K)                     # open-loop predicted intensity ô_{t+k}, k=1..K
online_init(n); online_step(state, o_or_None, a_prev) -> (state, latent)   # o=None: missing reading
kind = 'energy' (eop: own density) | 'gaussian' (point predictor: N(ô, s_k²), s_k fitted per k)
```
Missing reading (o = None): EOP skips the inference step (h_t = prior); C feeds its own prediction
ô_t = MLP(h_{t−1}, a_{t−1}) into the recurrence; D–G predict ẑ_t = z_{t−1} + g(z_{t−1}, h_{t−1}, a_{t−1}),
decode ô_t = q(ẑ_t) and advance h with ô_t (z_t := ẑ_t, i.e. exactly one open-loop rollout step);
B uses its own last prediction.  A test checks that a dark stretch reproduces the open-loop rollout.

## Ring layer: displacement losses on the EOP latent

A smoke test and a 30-run repair pilot (joint light probe, multi-step training, both; D and E at
Dh/Dz/Dp = 2/1/4, 8/4/16 and 16/8/32) found no JEPA configuration that forms a usable world model on the
ring (KL10 1.1-1.4, belief R2 <= 0.50, planning <= 0.38). Following the design note's rule that the OT
term must be tested on a *functional* base architecture, the package applies the design note's two transition losses
to EOP's latent:

* prior displacement  `dh_hat_t = T(h_{t-1}, a_{t-1}) - h_{t-1}` (what the action model predicts);
* realised displacement `dh_t = sg(h_t) - h_{t-1}`, where `h_t` is the observation-corrected posterior;
* `--eop-lamP`: pointwise `mean ||dh_hat_t - dh_t||^2` (analogue of L_pair);
* `--eop-lamW`: action-conditioned W2^2 between {dh_hat_t} and {dh_t} per action a_{t-1}
  (sorted 1-D for d=1, sliced x d for d>1; analogue of L_OT). Note W2^2 <= pointwise for d=1.

No variance floor is needed: the observation NLL anchors the latent. Both default to 0.
Config labels gain `_P<lamP>` / `_W<lamW>`.

## Ring layer: design choices for the control models

| # | choice | default | flag |
|---|---|---|---|
| i | target of the realized transition | **stop-gradient** on z_{t+1} (and hence on h_{t+1} inside it); gradient reaches the encoder only through the context z_t. No EMA target network. | `--stopgrad 0` |
| ii | open-loop latent rollout (planning, E_H) | h is advanced with the probe's decoded reading: ĥ_{t+1} = tanh(W_h ĥ_t + W_o q(ẑ_{t+1}) + W_a a_t + b); ẑ is never re-encoded | — |
| iii | light probe q(z) (eq. 29) | MLP width Dp (linear if Dp < 2), fitted **after** JEPA training on frozen latents of 256 fresh behaviour sequences (Adam 800 steps, lr 1e-2, cosine); pure JEPA objective | `--probe-mode joint_detached` (trained alongside on sg(z), no effect on the latent) / `joint` (probe MSE added to the objective, gradient into the encoder; not pure JEPA) |
| iv | training horizon | one-step transitions (as in the design note) for B–G; EOP keeps its multi-step NLL (H=10). **This is a confound in the default comparison**; use `--train_H` to match. | `--train_H H`: B/C add open-loop k-step MSE (k ≤ H); D–G use L_pair = mean_{k≤H} ‖ẑ_{t+k} − sg(z_{t+k})‖² (k=1 = eq. 17) and, for λ_W > 0, L_OT = mean_k of W² between k-step displacements ẑ_{t+k} − z_t and z_{t+k} − z_t grouped by the full k-step action sequence (groups with < 8 samples skipped; k=1 = eq. 25). The probe then runs jointly on detached latents (needed by choice ii) and is re-fitted post hoc. |
| v | L_OT for Dz > 1 | **sliced** W²₂: 32 random unit directions per batch (shared by all actions), mean of the sorted 1-D W² over directions, × Dz (so E_θ[(θᵀx)²]·Dz = ‖x‖², the same scale as L_pair) | `--n-proj` |
| vi | recurrence start | h_{−1} = 0, a_{−1} = 0, so h_0 = tanh(W_o o_0 + b) (eq. 11 applied at t=0; Algorithm 1 sets h_0 = 0 instead) | — |
| vii | init / nonlinearity | W_h orthogonal, W_o, W_a ~ U(−1,1), b = 0; MLPs PyTorch default init, tanh hidden units | — |
| viii | data | fresh behaviour-policy sequences each update (64 × 64 = 4032 transitions; design note: replay buffer, B = 256) — identical sequences for every method with the same seed | `--batch`, `--tseq` |
| ix | point-predictor density | N(ô_{t+k}, s_k²), s_k = RMS validation residual per k (validation set seed 20000 of the *training* env), floored at 1e-3 | — |

## Ring layer: evaluations and output columns

Every CSV row carries `method, config, seed, sigma, d, Dh, Dz, Dp, lamW, lamV, stopgrad, train_H, beta,
train_steps, n_params, n_params_total, test_env`.

1. **`pred.csv` — observation-level prediction, k = 1..30** (`eval_prediction_v2`): `mae` |ô_{t+k} − o_{t+k}|,
   `mae_true` |ô − μ(s_{t+k})| (true-state expected intensity), `mae_vs_oracle` |ô − oracle predictive mean|,
   `mae_oracle` (oracle mean vs realized; reference), `kl` = KL(oracle ‖ model) by quadrature (EOP: own
   density on its grid; point predictors: N(ô, s_k²) on a 200-point grid), `nll`, `nll_oracle`, `nll_gap`,
   each with `_se` (SE over the 512 trajectories).  For σ = 0 the KL/NLL columns are NaN (see the noise section below).
2. **`latent_metrics.csv`** (`latent_metrics`; columns latent, metric, H, action, dim, value), latent = `z`
   (JEPA), `h` (EOP, C), `full` (probe latent):
   `E_H` (eq. 38: mean_{k≤H} ‖ẑ_{t+k} − z_{t+k}‖², z_{t+k} = filtered latent of the real readings, H ∈ {1,5,10,20}),
   `E_H_norm` (each dimension divided by its held-out Var(z_d), averaged over dimensions: scale-free; 1 ≈
   error as large as the latent's own spread), `E_H_persist` / `E_H_norm_persist` (no-change predictor ẑ = z_t,
   reference), `var`/`std` per dimension, `var_mean`, `std_mean`, `effective_rank` (exp entropy of the
   covariance spectrum), `w2_transition` per action (one-step, held-out t ≥ 20; sorted W² for Dz=1, sliced
   with 256 fixed directions × Dz otherwise; eq. 40) and `w2_transition_norm` (÷ mean Var(Δz) of that
   action), `pair_err_1step`, and **`obs_blind_r2`**: R² between the latent computed from the real readings
   and from a constant reading (same actions).  ≈ 1 means the latent ignores the photoreceptor
   (non-collapsed by Var(z) but carries no world information; see the section on the joint-embedding objective).
3. **`probes.csv` / `probes_time.csv`** — pcell `eval_probes` (belief R², belief KL, state accuracy, linear
   and MLP probes, chance / oracle-MAP references) on the full latent and, for JEPA, on `z` and `h` alone
   (column `latent`).
4. **`counterfactual.csv`** (`eval_counterfactual`, flag `--counterfactual`): at 10 origins per test
   trajectory (t = 20, 25, …, 65; 5120 origins) the model's filtered latent is fixed and each action is
   applied from the same true state (simulator-state cloning), 8 clones with fresh slip / noise; horizon 1 and
   5 (action repeated).  Rows (horizon, action ∈ {left, stay, right, all}, metric): `E_CF` (eq. 32; z for
   JEPA, h for EOP/C; realized latent = model filtered on the cloned readings), `E_CF_norm`,
   `mae_vs_true` (vs the true-state expected intensity e_{s_t}P_a^k μ), `mae_vs_oracle` (vs b_t P_a^k μ),
   `mae_vs_realized`, `oracle_mae_vs_true` (reference), `kl` (KL(oracle_a ‖ model_a)); distinctness:
   `spread_model`, `spread_true`, `spread_oracle` (std over the 3 actions), `spread_ratio`, `corr_centered`
   (correlation of action-centred model vs true predictions; oracle reference `oracle_corr_centered`),
   `best_action_agree` (argmax agreement where the true spread > 0.02), `latent_spread_pred/real`.
5. **`plan.csv` / `plan_episodes.csv`** (`eval_tasks`, flag `--plan`): CEM horizon 15, pop 128, 16 elites,
   4 iterations, sticky proposals (stick 0.5), elites kept and warm-started (pcell `cem_plan`), objective
   J = Σ_k β^{k−1} ô_{t+k} (eq. 30, `--beta`, default 1).  Controllers `model, random, reactive, oracle,
   oracle_ps, truestate` (`--controllers`).  Common random numbers across controllers and methods with the
   same seed.  Summary columns: task, controller, success_rate, success_se, steps_mean, return_mean, …;
   darkness adds `frac_at_goal_dark_onset` and `success_not_at_goal` (success among episodes not already at
   x=0 when darkness began).  `plan_episodes.csv` uses `steps_to_success` (no clash with `train_steps`).
6. **`run_info.csv`** — one row: effective configuration, `n_params`, `n_params_probe`, `n_params_total`,
   probe fit (`probe_mse_heldout`, `probe_r2_heldout`), s_k, `diverged`, wall times (`train_wall_s`,
   `pred_wall_s[env]`, `probe_wall_s[env]`, `cf_wall_s[env]`, `plan_wall_s[env]`, `total_wall_s`).

## Ring layer: tasks

* **standard** — pcell ring task (x = 0 for ≥ 5 consecutive steps within 60).  The local maximum (0.6 at
  x = 10) traps greedy climbing; escaping it needs locally decreasing light (design note task 3).
  `run_task(..., 'standard')` reproduces `pcell.planning.run_episodes` exactly (tested).
* **darkness** (design note task 2) — readings missing (o = None) at steps 8..39; success = x = 0 for ≥ 5
  consecutive steps within steps 8..39 (episodes run 40 steps).  The observation noise is still drawn while
  dark (common random numbers).  Reference behaviour while dark: `reactive` keeps its current mode (hold or
  direction) without updating; `oracle` / `oracle_ps` propagate the exact belief without Bayes updates;
  `truestate` is unaffected; `model` advances its latent with `online_step(state, None, a)`.

## Ring layer: noise levels and test-time shifts

* Observation noise `--sigma` ∈ {0, 0.01, 0.05, 0.1, 0.2} (training and test env).  For σ = 0 the
  simulator is noise-free but the oracle uses σ = 1e-3 internally (`oracle_env_for`); KL / NLL are not
  reported (NaN), MAE-based metrics only.  EOP's RBF head (std 0.0516 on a 0.008 grid) cannot represent
  densities much sharper than its RBF width, so its KL rises at small σ.
* Test-time shifts (`--shift`, repeatable; the model is trained on the default env and evaluated on each
  shifted env; `--load model.pt` avoids retraining, `--no-default-eval` skips the training env):
  `slip=0.15`, `scale=0.8`, `scale=1.2` (the whole light profile × scale: base, global and local peak).
  The oracle and reference planners know the shifted env (Bayes-optimal references); point-predictor scales
  s_k stay those fitted on the training env; EOP's density grid stays its training range (−0.3, 1.3), so for
  scale = 1.2 oracle mass above 1.3 is truncated and renormalised in the KL.

## Ring layer: command line

```bash
python -m pcell.ring_run --method eop|B|C|D|E|F|G --seed S \
   [--d 16 --K 3 --M 32]                       # EOP
   [--Dh 2 --Dz 1 --Dp 4]                      # B (Dp), C (Dh, Dp), D-G (Dh, Dz, Dp)
   [--sigma 0.05 --slip 0.05 --steps 1500 --batch 64 --tseq 64 --lr 3e-3 --clip 1.0]
   [--lamW --lamV --gamma 1 --stopgrad 1 --train_H 1 --n-proj 32 --probe-mode post]
   [--plan --tasks standard,darkness --plan-episodes 200 --controllers model,random,reactive,oracle,oracle_ps,truestate
    --beta 1.0 --plan-horizon 15 --plan-pop 128 --plan-elites 16 --plan-iters 4]
   [--shift slip=0.15 --shift scale=0.8 --shift scale=1.2 --no-default-eval]
   [--counterfactual --cf-reps 8] [--no-probes] [--load DIR/model.pt] [--threads 1] --out DIR
```
Outputs: `train_log.csv` (train/val rows every 50 steps; JEPA: loss, L_pair, L_ot, L_var, std_z_mean,
std_z_min, L_q; B/C: mse_k1, mse_kH; EOP: the base-layer columns), `pred.csv`, `latent_metrics.csv`, `probes.csv`,
`probes_time.csv`, `counterfactual.csv`, `plan.csv`, `plan_episodes.csv`, `run_info.csv`, `model.pt`.
Run several processes with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`
and `--threads 1`.  Reference controllers depend only on (env, task, seed); pass `--controllers model`
to skip recomputing them for every method.

Python:
```python
from pcell.ring_methods import build_method, fit_probe, param_counts
from pcell.ring_eval import ring_env, make_data, fit_scales, eval_prediction_v2, latent_metrics, eval_counterfactual
from pcell.ring_tasks import eval_tasks
from pcell.train import train_model
env = ring_env(sigma=0.05)
m = build_method("E", env, Dh=2, Dz=1, Dp=4)          # eop: build_method("eop", env, d=16)
log = train_model(m, env, steps=1500, seed=0, H=m.train_H)
fit_probe(m, env)                                     # JEPA only (design choice iii)
fit_scales(m, env)                                    # point predictors: s_k
data = make_data(env)
pred = eval_prediction_v2(m, env, data); lat = latent_metrics(m, env, data)
cf = eval_counterfactual(m, env, data); summary, episodes = eval_tasks(env, m, controllers=["model", "reactive"])
```

## Behaviour of the joint-embedding objective

These are properties of the objective as specified (eqs. 11, 14–18, 26), verified not to be
implementation errors (stop-gradient checked by autograd; the same behaviour with the exact gradient):
* **Observation-blind optimum.** Because h_t receives a_{t−1} (eq. 11) and g receives (z_t, h_t, a_t), a
  latent driven by the action sequence alone is perfectly predictable, and its variance across samples
  satisfies L_var.  With `--stopgrad 0` (true gradient of L_pair + L_var) every tested D/E configuration
  converges to it (`obs_blind_r2` ≈ 1, probe R² ≈ 0) while L_pair → ~1e-3.  Latent-space criteria
  (E_H, E_CF, Var(z)) are then excellent although the model predicts nothing about the light.  Always read
  latent metrics together with `obs_blind_r2`, the probe R² and the observation-level metrics.
* **Per-dimension variance floor ≠ non-collapse for Dz > 1.** L_var is per dimension (no covariance term),
  so all Dz dimensions can be collinear (`effective_rank` ≈ 1 at Dz = 4).
* **Scale drift under stop-gradient.** With the default semi-gradient the latent scale can grow during
  training (std(z) > γ) and raw L_pair / E_H rise with it; use `E_H_norm`, `E_CF_norm`, `w2_transition_norm`.

## Evaluation details and caveats
* KL(p_oracle‖p_model) is computed by quadrature on the model's 200-point grid (oracle density
  renormalised on that grid).  For gaussian baselines the density N(pred, s_k²) is renormalised on
  the same grid for KL; their NLL uses the exact Gaussian.
* `evaluate.quadrature_error(model, h)` measures |∫p(o|h)do − 1| on a 10× finer grid (sub-grid
  structure in the energy would make quadrature NLLs optimistic); the tests bound it.
* Probes are trained on 70% of the 512 test trajectories (split by trajectory) with Adam, standardised
  features, softmax (linear) or 1-hidden-layer (64 ReLU) MLP; belief probes use soft targets.
* CEM: categorical per-step proposals with temporally correlated sampling (each step copies the
  previous action w.p. 0.5), elites re-evaluated in the next iteration, and the previous control step's
  elites/marginals shifted by one as a warm start (iCEM-style).  Plain i.i.d. CEM (stick=0) is
  available via `eval_planning(..., stick=0, keep_elites=False)`.
* The oracle-belief planner is open-loop on expected intensity and does not value information.  On
  E1 it freezes on the mirror-symmetric flanks of the global peak (x=1 vs x=23 give identical
  readings), so it is NOT an upper bound on planning success there (0.705 against 0.920 for the
  latent planner at seed 0); the true-state planner is the upper bound.
* Planning return = Σ_{t=1..60} mu(s_t) (noise-free intensity).  All controllers face identical starts,
  slips and observation noise (common random numbers, seed = --seed).

