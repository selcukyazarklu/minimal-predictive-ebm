"""Aggregate ring (E1) runs: concatenated CSVs, per-seed metrics, summary stats (t CIs),
paired tests (Holm), sufficiency criteria, start-region planning analysis, probe-vs-time."""
import os, glob, numpy as np, pandas as pd
from scipy import stats

ENV = "ring"
CFG = ["env", "model", "seed", "d", "H", "K", "sigma", "steps"]
jobs = pd.read_csv("jobs.csv").set_index("name")
GROUPMAP = {"ablation_sigma_ref": "ablation_sigma"}


def run_meta(name):
    info = pd.read_csv(f"runs/{name}/run_info.csv").set_index("key")["value"].to_dict()
    g = GROUPMAP.get(jobs.loc[name, "group"], jobs.loc[name, "group"])
    m = dict(env=info["env"], model=info["model"], seed=int(info["seed"]), d=int(float(info["d"])),
             H=int(float(info["H"])), K=int(float(info["K"])), sigma=float(info["sigma"]),
             steps=int(float(info["steps"])), group=g, run=name)
    if g == "main": c = "main"
    elif g == "probe_control": c = "untrained_steps0"
    elif g == "capacity": c = f"d{m['d']}_steps{m['steps']}"
    else:
        f = g.replace("ablation_", ""); c = f"{f}={ {'d':m['d'],'H':m['H'],'K':m['K'],'sigma':m['sigma']}[f] }"
    m["config"] = c
    return m, info


names = [n for n in jobs.index if os.path.exists(f"runs/{n}/run_info.csv")
         and "total_wall_s" in open(f"runs/{n}/run_info.csv").read()]
metas, infos = {}, {}
for n in names:
    metas[n], infos[n] = run_meta(n)


def concat(fname):
    out = []
    for n in names:
        p = f"runs/{n}/{fname}"
        if not os.path.exists(p): continue
        df = pd.read_csv(p)
        if len(df) == 0: continue
        if fname == "plan_episodes.csv": df = df.rename(columns={"steps": "steps_to_success"})
        for k in ["env", "model", "seed", "d", "H", "K", "sigma"]:
            if k in df: df = df.drop(columns=k)
        m = metas[n]
        for i, k in enumerate(CFG + ["group", "config", "run"]): df.insert(i, k, m[k])
        out.append(df)
    return pd.concat(out, ignore_index=True)


tabs = {f: concat(f + ".csv") for f in ["pred", "probes", "probes_time", "plan", "train_log", "plan_episodes"]}
ri = []
for n in names:
    m = metas[n]; row = {k: m[k] for k in CFG + ["group", "config", "run"]}
    for k, v in infos[n].items():
        if k not in row: row[k] = v
    ri.append(row)
tabs["run_info"] = pd.DataFrame(ri)
for f, df in tabs.items():
    if f == "plan_episodes": continue
    df.to_csv(f"{ENV}_{f}.csv", index=False)
pe = tabs["plan_episodes"].merge(tabs["plan"][["run", "controller", "n_episodes"]], on=["run", "controller"], how="left")
pe.to_csv(f"{ENV}_plan_episodes_all.csv", index=False)

# ------------------------------------------------------------- per-seed metrics (long)
rows = []
def add(n, metric, value):
    m = metas[n]; rows.append({**{k: m[k] for k in CFG + ["group", "config", "run"]}, "metric": metric, "value": float(value)})

pred, prb, plan = tabs["pred"], tabs["probes"], tabs["plan"]
for n in names:
    p = pred[pred.run == n].set_index("k")
    for k in [1, 5, 10, 30]:
        add(n, f"kl_k{k}", p.loc[k, "kl"]); add(n, f"nll_gap_k{k}", p.loc[k, "nll_gap"])
    for k in [1, 10]:
        add(n, f"mae_k{k}", p.loc[k, "mae"]); add(n, f"mae_oracle_k{k}", p.loc[k, "mae_oracle"])
    q = prb[prb.run == n]
    for _, r in q.iterrows():
        add(n, f"probe_{r.target}_{r.metric}_{r.probe}", r.value)
    for _, r in plan[plan.run == n].iterrows():
        add(n, f"plan_success_{r.controller}", r.success_rate)
        add(n, f"plan_steps_{r.controller}", r.steps_mean)
        add(n, f"plan_return_{r.controller}", r.return_mean)
    for k in ["n_params", "train_wall_s", "plan_wall_s", "total_wall_s"]:
        if k in infos[n] and pd.notna(infos[n][k]): add(n, k, infos[n][k])
    tl = tabs["train_log"]; tl = tl[(tl.run == n) & (tl.split == "val")]
    if len(tl): add(n, "final_val_loss", tl.sort_values("step").loss.iloc[-1])
per_seed = pd.DataFrame(rows)
per_seed.to_csv(f"{ENV}_per_seed_metrics.csv", index=False)


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x); mu = x.mean() if n else np.nan
    if n < 2: return mu, np.nan, np.nan, n, np.nan
    sd = x.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return mu, mu - h, mu + h, n, sd

summ = []
for (g, c, mo, met), d in per_seed.groupby(["group", "config", "model", "metric"], sort=False):
    mu, lo, hi, n, sd = ci(d.value)
    r0 = d.iloc[0]
    summ.append(dict(env=ENV, group=g, config=c, model=mo, d=r0.d, H=r0.H, K=r0.K, sigma=r0.sigma, steps=r0.steps,
                     metric=met, mean=mu, ci_low=lo, ci_high=hi, sd=sd, n_seeds=n, seeds=",".join(map(str, sorted(d.seed)))))
summary = pd.DataFrame(summ)
# default-config reference restricted to seeds 0-2 (comparator for ablations / capacity, n=3)
d02 = per_seed[(per_seed.group == "main") & (per_seed.seed <= 2)]
for (mo, met), d in d02.groupby(["model", "metric"], sort=False):
    mu, lo, hi, n, sd = ci(d.value); r0 = d.iloc[0]
    summ.append(dict(env=ENV, group="main_seeds0-2", config="main", model=mo, d=r0.d, H=r0.H, K=r0.K, sigma=r0.sigma,
                     steps=r0.steps, metric=met, mean=mu, ci_low=lo, ci_high=hi, sd=sd, n_seeds=n, seeds="0,1,2"))
summary = pd.DataFrame(summ)
summary.to_csv(f"{ENV}_summary_stats.csv", index=False)


def vals(group, config, model, metric):
    d = per_seed[(per_seed.group == group) & (per_seed.config == config) & (per_seed.model == model) & (per_seed.metric == metric)]
    return d.set_index("seed").value

# ------------------------------------------------------------- paired tests
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj

tests = []
def paired(family, metric_label, a, b, a_lab, b_lab, note=""):
    x, y = a.align(b, join="inner"); x, y = x.dropna(), y.dropna(); x, y = x.align(y, join="inner")
    diff = (x - y).values; n = len(diff)
    if n < 2: return
    t, p = stats.ttest_rel(x.values, y.values) if np.std(diff) > 0 else (np.nan, 1.0 if np.all(diff == 0) else np.nan)
    mu, lo, hi, _, _ = ci(diff)
    tests.append(dict(env=ENV, family=family, metric=metric_label, a=a_lab, b=b_lab, n_pairs=n, seeds=",".join(map(str, x.index)),
                      mean_a=x.mean(), mean_b=y.mean(), mean_diff=mu, diff_ci_low=lo, diff_ci_high=hi, t=t, p=p, note=note))

M = "main"
base = ["window", "gru", "noaction", "noinfer", "persistence"]
for met, lab in [("kl_k10", "KL k=10"), ("probe_belief_r2_mlp", "belief R2 (mlp)")]:
    for b in base:
        paired(f"cell_vs_baselines|{met}", met, vals(M, M, "cell", met), vals(M, M, b, met), "cell", b)
met = "plan_success"
for b, src in [("window", ("window", "model")), ("gru", ("gru", "model")), ("noaction", ("noaction", "model")),
               ("memoryless", ("cell", "memoryless")), ("reactive", ("persistence", "reactive")), ("random", ("persistence", "random"))]:
    paired(f"cell_vs_baselines|plan_success", "plan_success", vals(M, M, "cell", "plan_success_model"),
           vals(M, M, src[0], f"plan_success_{src[1]}"), "cell:model", f"{src[0]}:{src[1]}")
for r in ["oracle", "oracle_ps", "truestate"]:
    paired("cell_vs_references|plan_success", "plan_success", vals(M, M, "cell", "plan_success_model"),
           vals(M, M, "persistence", f"plan_success_{r}"), "cell:model", f"persistence:{r}")
for met in ["kl_k1", "kl_k10", "kl_k30", "probe_belief_r2_mlp", "probe_state_accuracy_mlp", "plan_success_model"]:
    paired("cell_vs_amortised", met, vals(M, M, "cell", met), vals(M, M, "amortised", met), "cell", "amortised")
for met in ["probe_state_accuracy_linear", "probe_state_accuracy_mlp", "probe_belief_r2_mlp", "probe_belief_r2_linear", "probe_belief_kl_mlp"]:
    paired("cell_vs_untrained|probes", met, vals(M, M, "cell", met), vals("probe_control", "untrained_steps0", "cell", met),
           "cell", "untrained cell (steps=0)", note="seeds 0-2")
# C3 vs reactive for each candidate (raw p used for criterion)
cands = [("main", "main", "cell"), ("main", "main", "amortised")] + \
        [("capacity", c, "cell") for c in sorted(per_seed[per_seed.group == "capacity"].config.unique())]
for g, c, mo in cands:
    paired("C3_vs_reactive", "plan_success", vals(g, c, mo, "plan_success_model"), vals(M, M, "persistence", "plan_success_reactive"),
           f"{mo}[{c}]:model", "persistence:reactive", note="same seed => common random numbers")
    paired("C3_vs_truestate", "plan_success", vals(g, c, mo, "plan_success_model"), vals(M, M, "persistence", "plan_success_truestate"),
           f"{mo}[{c}]:model", "persistence:truestate")
# ablations vs default (main, seeds 0-2) and sigma-matched references
for g in sorted(x for x in per_seed.group.unique() if x.startswith("ablation_")):
    cfgs = sorted(per_seed[(per_seed.group == g) & (per_seed.model == "cell")].config.unique())
    for met in ["kl_k10", "probe_belief_r2_mlp", "plan_success_model"]:
        for c in cfgs:
            paired(f"ablation_vs_default|{g}|{met}", met, vals(g, c, "cell", met), vals(M, M, "cell", met), f"cell[{c}]", "cell[main]",
                   note="default = main runs seeds 0-2 (plan 200 eps vs 100 eps in ablation: not common random numbers)")
    if g == "ablation_sigma":
        for c in cfgs:
            for r in ["reactive", "oracle", "oracle_ps", "truestate"]:
                paired(f"sigma_cell_vs_refs|{c}", "plan_success", vals(g, c, "cell", "plan_success_model"),
                       vals(g, c, "persistence", f"plan_success_{r}"), f"cell[{c}]:model", f"persistence[{c}]:{r}",
                       note="same sigma, seed, 100 eps (common random numbers)")
tt = pd.DataFrame(tests)
tt["p_holm"] = np.nan
for fam, idx in tt.groupby("family").groups.items():
    tt.loc[idx, "p_holm"] = holm(tt.loc[idx, "p"].fillna(1.0).values)
tt["holm_family_size"] = tt.groupby("family").family.transform("size")
tt.to_csv(f"{ENV}_paired_tests.csv", index=False)

# ------------------------------------------------------------- criteria
crit = []
for g, c, mo in cands:
    kl = vals(g, c, mo, "kl_k10"); r2 = vals(g, c, mo, "probe_belief_r2_mlp"); sc = vals(g, c, mo, "plan_success_model")
    seeds = list(sc.index)
    orc = vals(M, M, "persistence", "plan_success_oracle").loc[seeds]; ops = vals(M, M, "persistence", "plan_success_oracle_ps").loc[seeds]
    ts = vals(M, M, "persistence", "plan_success_truestate").loc[seeds]
    k_m, k_lo, k_hi, nk, _ = ci(kl); r_m, r_lo, r_hi, nr, _ = ci(r2); s_m, s_lo, s_hi, ns, _ = ci(sc)
    empty = pd.Series(dict(p=np.nan, mean_diff=np.nan, diff_ci_low=np.nan, diff_ci_high=np.nan,
                           mean_b=vals(M, M, "persistence", "plan_success_reactive").loc[seeds].mean()))
    q = tt[(tt.family == "C3_vs_reactive") & (tt.a == f"{mo}[{c}]:model")]; tr = q.iloc[0] if len(q) else empty
    q = tt[(tt.family == "C3_vs_truestate") & (tt.a == f"{mo}[{c}]:model")]; tsr = q.iloc[0] if len(q) else empty
    if not len(q): tsr = pd.Series(dict(mean_diff=sc.mean() - ts.mean(), diff_ci_low=np.nan, diff_ci_high=np.nan))
    thr_o = orc.mean() - 0.10; thr_a = max(orc.mean(), ops.mean()) - 0.10
    sig = (tr.p < 0.05) and (tr.mean_diff > 0)
    crit.append(dict(env=ENV, group=g, config=c, model=mo, n_seeds=ns,
                     C1_kl10_mean=k_m, C1_ci_low=k_lo, C1_ci_high=k_hi, C1_pass=k_m < 0.05,
                     C2_r2_mean=r_m, C2_ci_low=r_lo, C2_ci_high=r_hi, C2_pass=r_m > 0.9,
                     C3_success_mean=s_m, C3_ci_low=s_lo, C3_ci_high=s_hi,
                     oracle_mean=orc.mean(), oracle_ps_mean=ops.mean(), truestate_mean=ts.mean(),
                     reactive_mean=tr.mean_b, diff_vs_reactive=tr.mean_diff, diff_vs_reactive_ci_low=tr.diff_ci_low,
                     diff_vs_reactive_ci_high=tr.diff_ci_high, p_vs_reactive=tr.p, sig_above_reactive=sig,
                     C3_orig_threshold=thr_o, C3_orig_pass=(s_m >= thr_o) and sig,
                     C3_amended_threshold=thr_a, C3_amended_pass=(s_m >= thr_a) and sig,
                     gap_to_truestate=-tsr.mean_diff, gap_ts_ci_low=-tsr.diff_ci_high, gap_ts_ci_high=-tsr.diff_ci_low))
pd.DataFrame(crit).to_csv(f"{ENV}_criteria.csv", index=False)
print("runs:", len(names)); print(pd.DataFrame(crit).T.to_string())
