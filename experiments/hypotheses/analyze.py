"""Hypotheses track: concatenate per-run CSVs, build per-run metric table, summary stats and paired tests."""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "out")
FILES = dict(pred="pred.csv", latent_metrics="latent_metrics.csv", probes="probes.csv",
             probes_time="probes_time.csv", counterfactual="counterfactual.csv", plan="plan.csv",
             plan_episodes="plan_episodes.csv", run_info="run_info.csv", train_log="train_log.csv")

FIRST = ["B_Dp4", "C_Dh2_Dp4", "D_Dh2_Dz1_Dp4", "E_Dh2_Dz1_Dp4", "F_Dh2_Dz1_Dp4", "G_Dh2_Dz1_Dp4", "eop_d2"]
MOD = ["B_Dp16", "C_Dh8_Dp16", "D_Dh8_Dz4_Dp16", "E_Dh8_Dz4_Dp16", "F_Dh8_Dz4_Dp16", "G_Dh8_Dz4_Dp16",
       "Drep_Dh8_Dz4_Dp16", "Erep_Dh8_Dz4_Dp16", "eop_d8", "eop_d16"]
REG = ["eop_d4"] + [f"eop_d{d}_{k}{l}" for d in (16, 4) for k in "PW" for l in ("0.1", "1")]
JEPA = [l for l in FIRST + MOD if l[0] in "DEFG"]
CAPACITY = {**{l: "first" for l in FIRST}, **{l: "moderate" for l in MOD}, **{l: "eopreg" for l in REG}}


def label_of(run):
    return re.sub(r"_s\d+$", "", run)


def run_dirs():
    return sorted(d for d in glob.glob(os.path.join(RUNS, "*")) if os.path.exists(os.path.join(d, "run_info.csv")))


def concat_all(write=True):
    out = {}
    for key, fn in FILES.items():
        parts = []
        for d in run_dirs():
            p = os.path.join(d, fn)
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            run = os.path.basename(d)
            df.insert(0, "label", label_of(run))
            df.insert(0, "run", run)
            df.insert(2, "capacity", CAPACITY.get(label_of(run), "ref"))
            if key == "run_info" and "seed" not in df.columns:
                df["seed"] = int(run.rsplit("_s", 1)[1])
            parts.append(df)
        if parts:
            out[key] = pd.concat(parts, ignore_index=True)
            if write:
                os.makedirs(OUT, exist_ok=True)
                out[key].to_csv(os.path.join(OUT, f"hypotheses_{key}.csv"), index=False)
    return out


def _g(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    return df[m]


def per_run_metrics(C):
    """One row per (run): label, seed and every scalar metric used in the analyses."""
    rows = []
    pred = C["pred"][C["pred"].test_env == "none"]
    lat = C["latent_metrics"][C["latent_metrics"].test_env == "none"]
    prb = C["probes"][C["probes"].test_env == "none"]
    cf = C["counterfactual"][C["counterfactual"].test_env == "none"] if "counterfactual" in C else None
    pl = C["plan"][C["plan"].test_env == "none"]
    ri = C["run_info"]
    for run in sorted(ri.run.unique()):
        lab = label_of(run)
        seed = int(run.rsplit("_s", 1)[1])
        r = dict(run=run, label=lab, seed=seed, capacity=CAPACITY.get(lab, "ref"))
        info = ri[ri.run == run].iloc[0]
        r["n_params"] = info.get("n_params", np.nan)
        r["n_params_total"] = info.get("n_params_total", np.nan)
        r["diverged"] = info.get("diverged", 0)
        p = pred[pred.run == run]
        for k in (1, 5, 10, 30):
            q = p[p.k == k]
            if len(q):
                q = q.iloc[0]
                for c in ("mae", "kl", "mae_true", "mae_vs_oracle", "mae_oracle", "nll_gap"):
                    r[f"{c}_k{k}"] = q[c]
        l = lat[lat.run == run]
        lname = "z" if lab[0] in "DEFG" else "h"
        for H in (1, 10, 20):
            for met in ("E_H_norm", "E_H_norm_persist", "E_H"):
                v = _g(l, latent=lname, metric=met)
                v = v[v.H == H]
                if len(v):
                    r[f"{met}_H{H}"] = v.value.iloc[0]
        for met in ("std_mean", "var_mean", "effective_rank"):
            v = _g(l, latent=lname, metric=met)
            if len(v):
                r[met] = v.value.iloc[0]
        for lat_name in ("full", "z"):
            v = _g(l, latent=lat_name, metric="obs_blind_r2")
            if len(v):
                r[f"obs_blind_r2_{lat_name}"] = v.value.iloc[0]
        v = _g(l, latent="full", metric="effective_rank")
        if len(v):
            r["effective_rank_full"] = v.value.iloc[0]
        v = _g(l, latent=lname, metric="w2_transition_norm")
        if len(v):
            vm = v[v.action == "mean"]
            r["w2_norm_mean"] = vm.value.iloc[0] if len(vm) else v.value.mean()
        v = _g(l, latent=lname, metric="w2_transition")
        if len(v):
            vm = v[v.action == "mean"]
            r["w2_mean"] = vm.value.iloc[0] if len(vm) else v.value.mean()
        v = _g(l, latent=lname, metric="pair_err_1step")
        if len(v):
            r["pair_err_1step"] = v.value.mean()
        pr = prb[(prb.run == run) & (prb.latent == "full")]
        for probe in ("mlp", "linear", "ridge"):
            v = _g(pr, probe=probe, target="belief", metric="r2")
            if len(v):
                r[f"belief_r2_{probe}"] = v.value.iloc[0]
        v = _g(pr, probe="mlp", target="belief", metric="kl")
        if len(v):
            r["belief_kl_mlp"] = v.value.iloc[0]
        for probe in ("mlp", "linear", "chance", "oracle_map"):
            v = _g(pr, probe=probe, target="state", metric="accuracy")
            if len(v):
                r[f"state_acc_{probe}"] = v.value.iloc[0]
        if cf is not None:
            c = cf[(cf.run == run) & (cf.action == "all")]
            for h in (1, 5):
                for met in ("E_CF", "E_CF_norm", "mae_vs_true", "mae_vs_oracle", "oracle_mae_vs_true", "kl",
                            "corr_centered", "oracle_corr_centered", "best_action_agree",
                            "oracle_best_action_agree", "spread_ratio", "spread_model", "spread_true"):
                    v = c[(c.horizon == h) & (c.metric == met)]
                    if len(v):
                        r[f"cf{h}_{met}"] = v.value.iloc[0]
        q = pl[pl.run == run]
        for _, row in q.iterrows():
            ctrl = "model" if row.controller == "model" else row.controller
            r[f"succ_{row.task}_{ctrl}"] = row.success_rate
            if row.task == "darkness":
                r[f"succ_notgoal_{ctrl}"] = row.success_not_at_goal
                r[f"frac_goal_onset_{ctrl}"] = row.frac_at_goal_dark_onset
                r[f"n_notgoal_{ctrl}"] = row.get("n_not_at_goal", np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def tci(x, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, np.nan, n
    sd = x.std(ddof=1)
    h = stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
    return m, m - h, m + h, sd, n


def summary_stats(M, metrics):
    rows = []
    for lab, g in M.groupby("label"):
        for met in metrics:
            if met not in g.columns:
                continue
            x = g[met].values.astype(float)
            if not np.isfinite(x).any():
                continue
            m, lo, hi, sd, n = tci(x)
            rows.append(dict(label=lab, capacity=CAPACITY.get(lab, "ref"), metric=met, mean=m, ci_low=lo,
                             ci_high=hi, sd=sd, n=n, seeds=",".join(str(s) for s in sorted(g.seed[np.isfinite(x)]))))
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def paired(M, a, b, metric, col_a=None, col_b=None):
    """Paired difference a - b over common seeds. col_* default to metric (for refs use other columns)."""
    A = M[M.label == a].set_index("seed")[col_a or metric]
    Bv = M[M.label == b].set_index("seed")[col_b or metric]
    s = sorted(set(A.dropna().index) & set(Bv.dropna().index))
    d = (A.loc[s] - Bv.loc[s]).values.astype(float)
    m, lo, hi, sd, n = tci(d)
    if n >= 2 and sd > 0:
        t, p = stats.ttest_rel(A.loc[s].values.astype(float), Bv.loc[s].values.astype(float))
    elif n >= 2 and sd == 0:
        t, p = (np.inf if m != 0 else np.nan), (0.0 if m != 0 else 1.0)
    else:
        t, p = np.nan, np.nan
    return dict(a=a, b=b, metric=metric, mean_a=float(A.loc[s].mean()) if s else np.nan,
                mean_b=float(Bv.loc[s].mean()) if s else np.nan, diff=m, diff_ci_low=lo, diff_ci_high=hi,
                n=n, t=t, p=p, seeds=",".join(map(str, s)))


# ----------------------------------------------------------------------------- analyses
REF_CTRLS = ["random", "reactive", "oracle", "oracle_ps", "truestate"]
H1_METRICS = ["mae_k10", "kl_k10", "belief_r2_mlp", "succ_standard_model", "succ_darkness_model"]
H3_METRICS = ["kl_k10", "kl_k30", "mae_k10", "mae_k30", "E_H_norm_H10", "succ_standard_model", "w2_norm_mean"]
RECURRENT = {"first": [l for l in FIRST if not l.startswith("B_")],
             "moderate": [l for l in MOD if not l.startswith("B_")]}
BASE_B = {"first": "B_Dp4", "moderate": "B_Dp16"}


def add_reference_rows(M):
    """Pseudo-labels ref_<controller> carrying the model-independent planning references per seed."""
    R = M[M.label == "refs"]
    rows = []
    for _, r in R.iterrows():
        for c in REF_CTRLS:
            rows.append(dict(run=f"ref_{c}_s{r.seed}", label=f"ref_{c}", seed=r.seed, capacity="ref",
                             succ_standard_model=r.get(f"succ_standard_{c}"),
                             succ_darkness_model=r.get(f"succ_darkness_{c}"),
                             succ_notgoal_model=r.get(f"succ_notgoal_{c}"),
                             frac_goal_onset_model=r.get(f"frac_goal_onset_{c}"),
                             n_notgoal_model=r.get(f"n_notgoal_{c}")))
    # oracle-side counterfactual / prediction references (identical across runs of a seed): take from refs run
    out = pd.concat([M, pd.DataFrame(rows)], ignore_index=True)
    return out


def best_recurrent(M, cap, metric="mae_k10"):
    g = M[M.label.isin(RECURRENT[cap])].groupby("label")
    full = [l for l, x in g if x[metric].notna().sum() == 5]
    means = M[M.label.isin(full)].groupby("label")[metric].mean()
    return means.idxmin() if len(means) else None


def run_tests(M):
    T = []

    def fam(family, comps, metrics):
        for met in metrics:
            rows = [dict(family=family, **paired(M, a, b, met)) for a, b in comps
                    if a in set(M.label) and b in set(M.label)]
            p = [r["p"] for r in rows]
            for r, ph in zip(rows, holm(p)):
                r["p_holm"] = ph
                r["holm_family"] = f"{family} | {met}"
                r["n_in_family"] = len(rows)
            T.extend(rows)

    # H1: memory (C vs B) and best recurrent vs B at each capacity
    comps = []
    best = {}
    for cap in ("first", "moderate"):
        b = BASE_B[cap]
        comps.append((RECURRENT[cap][0], b))           # C vs B
        best[cap] = best_recurrent(M, cap)
        if best[cap] and best[cap] != RECURRENT[cap][0]:
            comps.append((best[cap], b))
    fam("H1", comps, H1_METRICS + ["mae_k30", "kl_k30"])
    # H3 (i): JEPA family
    comps = [("E_Dh2_Dz1_Dp4", "D_Dh2_Dz1_Dp4"), ("F_Dh2_Dz1_Dp4", "D_Dh2_Dz1_Dp4"), ("G_Dh2_Dz1_Dp4", "D_Dh2_Dz1_Dp4"),
             ("E_Dh8_Dz4_Dp16", "D_Dh8_Dz4_Dp16"), ("F_Dh8_Dz4_Dp16", "D_Dh8_Dz4_Dp16"),
             ("G_Dh8_Dz4_Dp16", "D_Dh8_Dz4_Dp16"), ("Erep_Dh8_Dz4_Dp16", "Drep_Dh8_Dz4_Dp16")]
    fam("H3i_JEPA", comps, H3_METRICS)
    # H3 (ii): EOP base with transition losses
    comps = []
    for d in (16, 4):
        for lam in ("0.1", "1"):
            W, P, base = f"eop_d{d}_W{lam}", f"eop_d{d}_P{lam}", f"eop_d{d}"
            comps += [(W, base), (P, base), (W, P)]
    fam("H3ii_EOP", comps, H3_METRICS)
    # Darkness vs oracle references (all model configs)
    cfgs = [l for l in FIRST + MOD + REG if l in set(M.label)]
    for ref in ("ref_oracle", "ref_oracle_ps"):
        fam(f"darkness_vs_{ref}", [(c, ref) for c in cfgs], ["succ_darkness_model", "succ_notgoal_model"])
        fam(f"standard_vs_{ref}", [(c, ref) for c in cfgs], ["succ_standard_model"])
    return pd.DataFrame(T), best


ID_COLS = {"run", "label", "seed", "capacity"}


def collapse_table(M):
    rows = []
    for lab in [l for l in FIRST + MOD if l in set(M.label)]:
        g = M[M.label == lab]
        Dz = 4 if "Dz4" in lab else (1 if "Dz1" in lab else np.nan)
        r = dict(label=lab, n=len(g))
        for met in ("std_mean", "effective_rank", "obs_blind_r2_z", "obs_blind_r2_full", "E_H_norm_H10",
                    "E_H_norm_persist_H10", "belief_r2_mlp"):
            if met in g:
                m, lo, hi, sd, n = tci(g[met])
                r[met] = m
                r[met + "_ci"] = f"[{lo:.3f},{hi:.3f}]"
        if lab in JEPA:
            r["n_scale_collapsed(std_z<0.05)"] = int((g.std_mean < 0.05).sum())
            r["n_rank_collapsed(eff_rank<1.5,Dz=4)"] = int((g.effective_rank < 1.5).sum()) if Dz == 4 else np.nan
            r["n_obs_blind_z(r2>=0.9)"] = int((g.obs_blind_r2_z >= 0.9).sum())
            r["n_obs_blind_full(r2>=0.9)"] = int((g.obs_blind_r2_full >= 0.9).sum())
            r["n_rollout_worse_than_persist"] = int((g.E_H_norm_H10 > g.E_H_norm_persist_H10).sum())
            r["n_any_flag"] = int(((g.std_mean < 0.05) | (g.obs_blind_r2_full >= 0.9) | (g.obs_blind_r2_z >= 0.9)
                                   | (g.E_H_norm_H10 > g.E_H_norm_persist_H10)).sum())
        else:
            r["n_obs_blind_full(r2>=0.9)"] = int((g.obs_blind_r2_full >= 0.9).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def build_all(write=True):
    C = concat_all(write=write)
    M = add_reference_rows(per_run_metrics(C))
    if "steps" in C.get("plan_episodes", pd.DataFrame()).columns:
        raise RuntimeError("unexpected steps column in plan_episodes")
    metrics = [c for c in M.columns if c not in ID_COLS and pd.api.types.is_numeric_dtype(M[c])]
    S = summary_stats(M, metrics)
    T, best = run_tests(M)
    K = collapse_table(M)
    if write:
        M.to_csv(os.path.join(OUT, "hypotheses_per_run_metrics.csv"), index=False)
        S.to_csv(os.path.join(OUT, "hypotheses_summary_stats.csv"), index=False)
        T.to_csv(os.path.join(OUT, "hypotheses_tests.csv"), index=False)
        K.to_csv(os.path.join(OUT, "hypotheses_collapse_diagnostics.csv"), index=False)
    return C, M, S, T, K, best

if __name__ == "__main__":
    build_all()                 # reads runs/*, writes out/hypotheses_*.csv
