"""Ring-specific analyses. (i) planning success by start region (start states recomputed with
pcell.planning.run_episodes, same seed / n_episodes; verified against the CLI's random-controller
episodes). (ii) probe accuracy vs time since reset: cell vs oracle MAP."""
import numpy as np, pandas as pd
from scipy import stats
from pcell import make_env
from pcell.planning import run_episodes, make_controllers

ENV = "ring"
ep = pd.read_csv(f"{ENV}_plan_episodes_all.csv")
REG = {0: "goal (x=0)"}
for x in list(range(1, 6)) + list(range(19, 24)): REG[x] = "global-peak flanks (x=1-5,19-23)"
for x in range(8, 13): REG[x] = "local-max neighbourhood (x=8-12)"
for x in [6, 7] + list(range(13, 19)): REG[x] = "elsewhere (x=6,7,13-18)"

starts, checks = [], []
for (sigma, seed, n_ep), _ in ep.groupby(["sigma", "seed", "n_episodes"]):
    env = make_env(ENV, sigma=float(sigma))
    ctrl = make_controllers(env, None, ["random"], seed=int(seed))["random"]
    df, states = run_episodes(env, ctrl, n_episodes=int(n_ep), T=60, seed=int(seed))
    s0 = np.asarray(states)[:, 0]
    starts.append(pd.DataFrame(dict(sigma=sigma, seed=seed, n_episodes=n_ep, episode=np.arange(int(n_ep)), start_x=s0)))
    # verification: recomputed random-controller episodes must equal the CLI's random rows
    ref = ep[(ep.sigma == sigma) & (ep.seed == seed) & (ep.n_episodes == n_ep) & (ep.controller == "random")]
    if len(ref):
        ref = ref.drop_duplicates("episode").sort_values("episode")
        checks.append(dict(sigma=sigma, seed=seed, n_episodes=n_ep, n_compared=len(ref),
                           success_match=bool((ref.success.values.astype(bool) == df.success.values.astype(bool)).all()),
                           max_abs_return_diff=float(np.abs(ref.ret.values - df.ret.values).max())))
starts = pd.concat(starts, ignore_index=True)
pd.DataFrame(checks).to_csv(f"{ENV}_start_state_check.csv", index=False)
ep = ep.merge(starts, on=["sigma", "seed", "n_episodes", "episode"], how="left")
ep["start_region"] = ep.start_x.map(REG)
ep.to_csv(f"{ENV}_plan_episodes.csv", index=False)


def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n < 2: return m, np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h

# (i) main config: cell model vs persistence-run references (same seeds, 200 episodes => identical starts)
sel = ep[(ep.group == "main") & (((ep.model == "cell") & ep.controller.isin(["model", "memoryless"])) |
                                 ((ep.model == "amortised") & (ep.controller == "model")) |
                                 ((ep.model == "persistence") & ep.controller.isin(["oracle", "oracle_ps", "reactive", "truestate", "random"])))].copy()
sel["agent"] = np.where(sel.model == "persistence", sel.controller, sel.model + ":" + sel.controller)
per_seed = sel.groupby(["agent", "start_region", "seed"]).agg(success=("success", "mean"), n=("success", "size")).reset_index()
rows = []
for (a, r), d in per_seed.groupby(["agent", "start_region"]):
    m, lo, hi = ci(d.success.values)
    pooled = sel[(sel.agent == a) & (sel.start_region == r)]
    rows.append(dict(env=ENV, config="main", agent=a, start_region=r, n_seeds=len(d), episodes_total=int(d.n.sum()),
                     successes_total=int(pooled.success.sum()), success_mean_over_seeds=m, ci_low=lo, ci_high=hi,
                     pooled_success=pooled.success.mean()))
reg = pd.DataFrame(rows)
reg.to_csv(f"{ENV}_success_by_start_region.csv", index=False)
per_seed.to_csv(f"{ENV}_success_by_start_region_per_seed.csv", index=False)
# per start position (pooled over seeds)
pos = sel.groupby(["agent", "start_x"]).agg(success=("success", "mean"), n=("success", "size")).reset_index()
pos.to_csv(f"{ENV}_success_by_start_position.csv", index=False)

# (ii) probe accuracy vs time since reset (main config)
pt = pd.read_csv(f"{ENV}_probes_time.csv")
pt = pt[pt.group.isin(["main", "probe_control"])]
rows = []
for (g, mo, pr, t), d in pt.groupby(["group", "model", "probe", "t"]):
    m, lo, hi = ci(d.accuracy.values)
    rows.append(dict(env=ENV, group=g, model=mo, probe=pr, t=t, n_seeds=len(d), mean=m, ci_low=lo, ci_high=hi))
ptime = pd.DataFrame(rows)
ptime.to_csv(f"{ENV}_probe_time_summary.csv", index=False)
# localisation speed: first t at which the seed-mean curve reaches a threshold; plateau = mean over t=41..60
lr = []
for (g, mo, pr), d in ptime.groupby(["group", "model", "probe"]):
    d = d.sort_values("t"); plateau = d[d.t > 40]["mean"].mean()
    def first(th):
        h = d[d["mean"] >= th]; return int(h.t.iloc[0]) if len(h) else np.nan
    lr.append(dict(env=ENV, group=g, model=mo, probe=pr, acc_t1=d[d.t == 1]["mean"].iloc[0], acc_t5=d[d.t == 5]["mean"].iloc[0],
                   acc_t10=d[d.t == 10]["mean"].iloc[0], acc_t20=d[d.t == 20]["mean"].iloc[0], plateau_t41_60=plateau,
                   t_reach_0_5=first(0.5), t_reach_0_8=first(0.8), t_reach_90pct_plateau=first(0.9 * plateau)))
pd.DataFrame(lr).to_csv(f"{ENV}_localisation_speed.csv", index=False)
print(pd.DataFrame(checks).to_string()); print(reg.to_string()); print(pd.DataFrame(lr).to_string())
