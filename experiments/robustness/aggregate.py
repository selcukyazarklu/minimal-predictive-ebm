"""Aggregate the robustness-track runs (robust/runs/<group>/<run>/) into
  out/robustness_<file>.csv     concatenated per-run outputs (+ group, run, mlabel columns)
  out/robustness_per_seed.csv   one row per (group, mlabel/controller, sigma, test_env, dark_len, seed)
  out/robustness_summary_stats.csv  mean, sd, n, 95% t-CI per cell
  out/robustness_tests.csv      paired t-tests over seeds, Holm within family
Pre-specified (written before results existed):
  primary metrics  mae_vs_oracle_k10 (prediction, difficulty-adjusted), belief_r2_mlp, plan_standard,
                   plan_darkness;  secondary: mae_k10, kl_k10 (sigma >= 0.01 only), state_acc_mlp
  H3 level         EOP+W - EOP and EOP+W - EOP+P at each sigma (family = metric, 10 tests)
  H3 degradation   Delta = m(0.2) - m(0.01); EOP+W vs EOP, EOP+W vs EOP+P (family = all primary, 8 tests)
  within-method    m(0.2) - m(0.01) for every method (family = metric, 6 tests)
  shifts           shifted - none (sigma 0.05 model) per method (family = metric x shift, 6 tests) and
                   EOP+W - EOP, EOP+W - EOP+P per shift (family = metric, 6 tests)
  darkness length  EOP+W - EOP and EOP+W - E-rep at each L (family, 6 tests); L=8 vs L=32 per method
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
LABELS = {"eop_d16": "EOP", "eop_d16_W1": "EOP+W", "eop_d16_P1": "EOP+P", "C_Dh8_Dp16": "C",
          "E_Dh8_Dz4_Dp16": "E", "E_Dh8_Dz4_Dp16_probe-joint_tH10": "E-rep", "reference": "ref"}
ORDER = ["EOP", "EOP+W", "EOP+P", "C", "E", "E-rep"]
FILES = dict(run_info="run_info.csv", pred="pred.csv", latent_metrics="latent_metrics.csv", probes="probes.csv",
             probes_time="probes_time.csv", counterfactual="counterfactual.csv", plan="plan.csv",
             plan_episodes="plan_episodes.csv", train_log="train_log.csv")


def load(fn):
    dfs = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "*"))):
        p = os.path.join(d, fn)
        if os.path.exists(p) and os.path.exists(os.path.join(d, "run_info.csv")):
            df = pd.read_csv(p)
            df.insert(0, "run", os.path.basename(d))
            df.insert(0, "group", os.path.basename(os.path.dirname(d)))
            dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    if "config" in df:
        df.insert(2, "mlabel", df["config"].map(LABELS).fillna(df.get("config")))
    if "test_env" in df:
        df["test_env"] = df["test_env"].fillna("none")
    return df


T = {k: load(f) for k, f in FILES.items()}
for k, df in T.items():
    df.to_csv(os.path.join(OUT, f"robustness_{k}.csv"), index=False)

# ------------------------------------------------------------------ per-run metric rows
ri, pred, lat, pr, cf, plan = (T[k] for k in ("run_info", "pred", "latent_metrics", "probes", "counterfactual",
                                               "plan"))
rows = []
model_runs = ri[ri.mlabel.isin(ORDER) & ri.group.isin(["noise", "shift"])]
for _, r in model_runs.iterrows():
    run, grp = r["run"], r["group"]
    p_all = pred[(pred.run == run) & (pred.group == grp)]
    for tenv in sorted(p_all.test_env.unique()):
        row = dict(group=grp, run=run, mlabel=r["mlabel"], config=r["config"], method=r["method"],
                   sigma=float(r["sigma"]), seed=int(r["seed"]), test_env=tenv, controller="model",
                   n_params_total=int(r.get("n_params_total", np.nan)) if pd.notna(r.get("n_params_total")) else np.nan,
                   probe_r2_heldout=r.get("probe_r2_heldout", np.nan))
        p = p_all[p_all.test_env == tenv]
        for k in (1, 10, 30):
            q = p[p.k == k].iloc[0]
            for c in ("mae", "mae_true", "mae_vs_oracle", "kl", "nll_gap"):
                row[f"{c}_k{k}"] = q[c]
            row[f"oracle_mae_k{k}"] = q["mae_oracle"]
        L = lat[(lat.run == run) & (lat.group == grp) & (lat.test_env == tenv)]
        lname = "z" if r["method"] in "DEFG" else "h"

        def lv(metric, latent=lname, H=None):
            s = L[(L.metric == metric) & (L.latent == latent)]
            if H is not None:
                s = s[s.H == H]
            return float(s.value.iloc[0]) if len(s) else np.nan
        row["obs_blind_r2"] = lv("obs_blind_r2", "z" if r["method"] in "DEFG" else "full")
        row["E_H10_norm"] = lv("E_H_norm", H=10)
        row["std_latent_mean"] = lv("std_mean")
        row["erank_latent"] = lv("effective_rank")
        P = pr[(pr.run == run) & (pr.group == grp) & (pr.test_env == tenv)]

        def pv(latent, probe, target, metric):
            s = P[(P.latent == latent) & (P.probe == probe) & (P.target == target) & (P.metric == metric)]
            return float(s.value.iloc[0]) if len(s) else np.nan
        row["belief_r2_mlp"] = pv("full", "mlp", "belief", "r2")
        row["belief_r2_linear"] = pv("full", "linear", "belief", "r2")
        row["belief_kl_mlp"] = pv("full", "mlp", "belief", "kl")
        row["state_acc_mlp"] = pv("full", "mlp", "state", "accuracy")
        row["state_acc_oracle_map"] = pv("full", "oracle_map", "state", "accuracy")
        row["oracle_belief_entropy"] = pv("full", "oracle", "belief", "entropy")
        C = cf[(cf.run == run) & (cf.group == grp) & (cf.test_env == tenv) & (cf.action == "all")]
        for hz in (1, 5):
            for m in ("mae_vs_true", "corr_centered", "best_action_agree", "E_CF_norm"):
                s = C[(C.horizon == hz) & (C.metric == m)]
                row[f"cf{hz}_{m}"] = float(s.value.iloc[0]) if len(s) else np.nan
        PL = plan[(plan.run == run) & (plan.group == grp) & (plan.test_env == tenv) & (plan.controller == "model")]
        for task in ("standard", "darkness"):
            s = PL[PL.task == task]
            row[f"plan_{task}"] = float(s.success_rate.iloc[0]) if len(s) else np.nan
            if task == "darkness" and len(s):
                row["plan_darkness_not_at_goal"] = float(s.success_not_at_goal.iloc[0])
        rows.append(row)
# references (noise and shift groups): one row per controller
refplan = plan[plan.group.isin(["ref_noise", "ref_shift"])]
for (grp, run, tenv, ctrl), g in refplan.groupby(["group", "run", "test_env", "controller"]):
    row = dict(group=grp, run=run, mlabel=ctrl, config="reference", method="ref", sigma=float(g.sigma.iloc[0]),
               seed=int(g.seed.iloc[0]), test_env=tenv, controller=ctrl)
    for task in ("standard", "darkness"):
        s = g[g.task == task]
        row[f"plan_{task}"] = float(s.success_rate.iloc[0]) if len(s) else np.nan
        if task == "darkness" and len(s):
            row["plan_darkness_not_at_goal"] = float(s.success_not_at_goal.iloc[0])
    rows.append(row)
per_seed = pd.DataFrame(rows)
per_seed["dark_len"] = np.nan
# darkness-length sweep
dk = plan[plan.group == "dark"] if "dark_len" in plan else pd.DataFrame()
drows = []
for _, s in dk.iterrows():
    ml = s["mlabel"] if s["config"] != "reference" else s["controller"]
    drows.append(dict(group="dark", run=s["run"], mlabel=ml, config=s["config"], method=s["method"],
                      sigma=float(s["sigma"]), seed=int(s["seed"]), test_env="none", controller=s["controller"],
                      dark_len=int(s["dark_len"]), plan_darkL=float(s["success_rate"]),
                      plan_darkL_not_at_goal=float(s["success_not_at_goal"]),
                      frac_at_goal_dark_onset=float(s["frac_at_goal_dark_onset"])))
per_seed = pd.concat([per_seed, pd.DataFrame(drows)], ignore_index=True)
per_seed.to_csv(os.path.join(OUT, "robustness_per_seed.csv"), index=False)

# ------------------------------------------------------------------ summary stats
METRICS = ["mae_k1", "mae_k10", "mae_k30", "mae_true_k10", "mae_vs_oracle_k1", "mae_vs_oracle_k10",
           "mae_vs_oracle_k30", "oracle_mae_k1", "oracle_mae_k10", "oracle_mae_k30", "kl_k1", "kl_k10", "kl_k30", "nll_gap_k10", "belief_r2_mlp",
           "belief_r2_linear", "belief_kl_mlp", "state_acc_mlp", "state_acc_oracle_map", "obs_blind_r2",
           "E_H10_norm", "std_latent_mean", "erank_latent", "probe_r2_heldout", "cf1_mae_vs_true",
           "cf1_corr_centered", "cf5_corr_centered", "cf1_best_action_agree", "plan_standard", "plan_darkness",
           "plan_darkness_not_at_goal", "plan_darkL", "plan_darkL_not_at_goal", "frac_at_goal_dark_onset"]


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return dict(mean=np.nan, sd=np.nan, n=0, ci_lo=np.nan, ci_hi=np.nan)
    m = x.mean()
    sd = x.std(ddof=1) if n > 1 else np.nan
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=m, sd=sd, n=n, ci_lo=m - h, ci_hi=m + h)


long = per_seed.melt(id_vars=["group", "mlabel", "controller", "sigma", "test_env", "dark_len", "seed"],
                     value_vars=[m for m in METRICS if m in per_seed], var_name="metric").dropna(subset=["value"])
long["dark_len"] = long["dark_len"].fillna(-1)
summ = (long.groupby(["group", "mlabel", "controller", "sigma", "test_env", "dark_len", "metric"])["value"]
        .apply(lambda v: pd.Series(ci(v))).unstack().reset_index())
summ["dark_len"] = summ["dark_len"].replace(-1, np.nan)
summ.to_csv(os.path.join(OUT, "robustness_summary_stats.csv"), index=False)


# ------------------------------------------------------------------ paired tests
def paired(a, b):
    """a, b: Series indexed by seed.  Returns dict with mean diff, CI, t, p (two-sided), n."""
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    d = (j.a - j.b).values
    out = dict(n=len(d), mean_a=j.a.mean(), mean_b=j.b.mean(), diff=d.mean() if len(d) else np.nan)
    if len(d) >= 2 and np.std(d, ddof=1) > 0:
        t, p = stats.ttest_rel(j.a, j.b)
        h = stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d))
        out.update(t=t, p=p, diff_ci_lo=d.mean() - h, diff_ci_hi=d.mean() + h)
    else:
        out.update(t=np.nan, p=(1.0 if len(d) >= 2 and np.all(d == 0) else np.nan), diff_ci_lo=np.nan,
                   diff_ci_hi=np.nan)
    return out


def holm(df):
    df = df.copy()
    df["p_holm"] = np.nan
    for fam, g in df.groupby("family"):
        g = g[g.p.notna()].sort_values("p")
        m = len(g)
        adj, run = [], 0.0
        for i, p in enumerate(g.p.values):
            run = max(run, min(1.0, (m - i) * p))
            adj.append(run)
        df.loc[g.index, "p_holm"] = adj
        df.loc[df.family == fam, "family_size"] = m
    return df


def vals(metric, mlabel, sigma, group="noise", test_env="none", dark_len=None):
    s = per_seed[(per_seed.group == group) & (per_seed.mlabel == mlabel) & np.isclose(per_seed.sigma, sigma)
                 & (per_seed.test_env == test_env)]
    if dark_len is not None:
        s = s[s.dark_len == dark_len]
    return s.set_index("seed")[metric] if metric in s else pd.Series(dtype=float)


tests = []
SIGMAS = [0.0, 0.01, 0.05, 0.1, 0.2]
PRIMARY = ["mae_vs_oracle_k10", "belief_r2_mlp", "plan_standard", "plan_darkness"]
SECONDARY = ["mae_k10", "kl_k10", "state_acc_mlp"]
CONTRASTS = [("EOP+W", "EOP"), ("EOP+W", "EOP+P")]
if len(per_seed):
    for metric in PRIMARY + SECONDARY:
        for sig in SIGMAS:
            if metric == "kl_k10" and sig == 0.0:
                continue
            for a, b in CONTRASTS:
                tests.append(dict(family=f"H3_level:{metric}", primary=metric in PRIMARY, metric=metric,
                                  comparison=f"{a} - {b}", condition=f"sigma={sig:g}",
                                  **paired(vals(metric, a, sig), vals(metric, b, sig))))
    for metric in PRIMARY + SECONDARY:
        fam = "H3_degradation:primary" if metric in PRIMARY else f"H3_degradation:{metric}"
        for a, b in CONTRASTS:
            da = vals(metric, a, 0.2) - vals(metric, a, 0.01)
            db = vals(metric, b, 0.2) - vals(metric, b, 0.01)
            tests.append(dict(family=fam, primary=metric in PRIMARY, metric=metric,
                              comparison=f"Delta[{a}] - Delta[{b}]", condition="Delta = m(0.2) - m(0.01)",
                              **paired(da, db)))
        for ml in ORDER:
            tests.append(dict(family=f"within_method_degradation:{metric}", primary=metric in PRIMARY,
                              metric=metric, comparison=f"{ml}: m(0.2) - m(0.01)", condition=ml,
                              **paired(vals(metric, ml, 0.2), vals(metric, ml, 0.01))))
    for metric in ["mae_vs_oracle_k10", "mae_k10", "belief_r2_mlp", "plan_standard"]:
        for shift in ["slip=0.15", "scale=0.8", "scale=1.2"]:
            for ml in ORDER:
                tests.append(dict(family=f"shift_effect:{metric}:{shift}", primary=metric in PRIMARY,
                                  metric=metric, comparison=f"{ml}: shifted - none", condition=shift,
                                  **paired(vals(metric, ml, 0.05, "shift", shift), vals(metric, ml, 0.05))))
            for a, b in CONTRASTS:
                tests.append(dict(family=f"shift_contrast:{metric}", primary=metric in PRIMARY, metric=metric,
                                  comparison=f"{a} - {b}", condition=shift,
                                  **paired(vals(metric, a, 0.05, "shift", shift),
                                           vals(metric, b, 0.05, "shift", shift))))
    for metric in ["plan_darkL", "plan_darkL_not_at_goal"]:
        for L in (8, 16, 32):
            for a, b in [("EOP+W", "EOP"), ("EOP+W", "E-rep")]:
                tests.append(dict(family=f"dark_length_contrast:{metric}", primary=metric == "plan_darkL",
                                  metric=metric, comparison=f"{a} - {b}", condition=f"L={L}",
                                  **paired(vals(metric, a, 0.05, "dark", dark_len=L),
                                           vals(metric, b, 0.05, "dark", dark_len=L))))
        for ml in ["EOP", "EOP+W", "E-rep", "oracle", "oracle_ps", "reactive", "truestate"]:
            tests.append(dict(family=f"dark_length_effect:{metric}", primary=metric == "plan_darkL", metric=metric,
                              comparison=f"{ml}: L=32 - L=8", condition=ml,
                              **paired(vals(metric, ml, 0.05, "dark", dark_len=32),
                                       vals(metric, ml, 0.05, "dark", dark_len=8))))
tests = holm(pd.DataFrame(tests)) if tests else pd.DataFrame()
tests.to_csv(os.path.join(OUT, "robustness_tests.csv"), index=False)
print(f"runs: {len(ri)}  per_seed rows: {len(per_seed)}  summary rows: {len(summ)}  tests: {len(tests)}")
