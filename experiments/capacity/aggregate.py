"""Aggregate the capacity sweep: per-run metrics, seed summaries, minimum viable model per family, paired tests.

    python aggregate.py                      # recompute from the published tables in ../../results/capacity
    python aggregate.py --runs runs          # aggregate fresh runs written by runner.py

Families: EOP; EOP+P / EOP+W (pointwise / Wasserstein displacement loss on the EOP latent); D, E (joint-embedding
controls); D_rep, E_rep (the same with a jointly trained light probe and a 10-step loss). Thresholds: docs/thresholds.md.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
TAU_S, TAU_E, TAU_V = 0.80, 0.10, 0.05
FAM_ORDER = ["EOP", "EOP+P", "EOP+W", "D", "E", "D_rep", "E_rep"]
PREFIX = {"eop": "EOP", "eopP": "EOP+P", "eopW": "EOP+W", "D": "D", "E": "E", "Drep": "D_rep", "Erep": "E_rep", "refs": "reference"}
METRICS = ["success", "mae_k10", "kl_k10", "std_mean", "obs_blind_r2", "obs_blind_r2_full", "belief_r2_mlp", "state_acc_mlp",
           "effective_rank", "E10_norm", "mae_k1"]
TEST_METRICS = ["success", "mae_k10", "kl_k10", "belief_r2_mlp", "std_mean", "obs_blind_r2"]
COMPARISONS = [("E vs D", "E", "D"), ("E_rep vs D_rep", "E_rep", "D_rep"), ("EOP+W vs EOP", "EOP+W", "EOP"),
               ("EOP+W vs EOP+P", "EOP+W", "EOP+P"), ("EOP+P vs EOP", "EOP+P", "EOP")]
TABLES = ["run_info", "pred", "latent_metrics", "probes", "plan"]


def load(runs):
    """{table: concatenated frame with columns run, family, sweep_cfg first}."""
    if runs is None:
        d = os.path.join(HERE, "..", "..", "results", "capacity")
        return {t: pd.read_csv(next(iter(glob.glob(os.path.join(d, t + ".csv*"))))) for t in TABLES}
    out = {t: [] for t in TABLES}
    for d in sorted(glob.glob(os.path.join(runs, "*"))):
        if not os.path.exists(os.path.join(d, "run_info.csv")):
            continue
        run = os.path.basename(d)
        cfg = re.sub(r"_s\d+$", "", run)
        for t in TABLES:
            df = pd.read_csv(os.path.join(d, t + ".csv"))
            for i, (k, v) in enumerate((("run", run), ("family", PREFIX[cfg.split("_")[0]]), ("sweep_cfg", cfg))):
                df.insert(i, k, v)
            out[t].append(df)
    return {t: pd.concat(v, ignore_index=True) for t, v in out.items()}


def per_run_metrics(T):
    by = {t: dict(tuple(df.groupby("run"))) for t, df in T.items()}
    rows = []
    for run, info in by["run_info"].items():
        ri = info.iloc[0]
        fam = ri["family"]
        if fam == "reference":
            continue
        row = dict(run=run, family=fam, cfg=ri["sweep_cfg"], config=ri["config"], seed=int(run.rsplit("_s", 1)[1]),
                   **{k: ri.get(k, np.nan) for k in ("d", "Dh", "Dz", "Dp")}, n_params=ri["n_params"], n_params_probe=ri.get("n_params_probe", 0),
                   n_params_total=ri["n_params_total"], diverged=int(ri.get("diverged", 0)), train_wall_s=ri.get("train_wall_s", np.nan),
                   total_wall_s=ri.get("total_wall_s", np.nan), probe_r2_heldout=ri.get("probe_r2_heldout", np.nan))
        if row["diverged"]:
            rows.append(row)
            continue
        p = by["plan"][run]
        p = p[(p.task == "standard") & (p.controller == "model") & (p.test_env == "none")].iloc[0]
        q = by["pred"][run]
        q = q[q.test_env == "none"].set_index("k")
        lm, pb = by["latent_metrics"][run], by["probes"][run]
        prim = "h" if fam.startswith("EOP") else "z"

        def lat(metric, latent=prim, H=None):
            s = lm[(lm.test_env == "none") & (lm.latent == latent) & (lm.metric == metric)]
            s = s if H is None else s[s.H == H]
            return float(s.value.iloc[0]) if len(s) else np.nan

        def probe(target, metric):
            s = pb[(pb.test_env == "none") & (pb.latent == "full") & (pb.probe == "mlp") & (pb.target == target) & (pb.metric == metric)]
            return float(s.value.iloc[0]) if len(s) else np.nan

        blind = lat("obs_blind_r2", "full")
        row.update(success=p.success_rate, n_plan_eps=int(p.n_episodes), mae_k10=q.mae[10], mae_oracle_k10=q.mae_oracle[10], kl_k10=q.kl[10],
                   mae_vs_oracle_k10=q.mae_vs_oracle[10], mae_k1=q.mae[1], kl_k1=q.kl[1], latent_primary=prim, std_mean=lat("std_mean"),
                   obs_blind_r2=lat("obs_blind_r2") if np.isfinite(lat("obs_blind_r2")) else blind, effective_rank=lat("effective_rank"),
                   E10_norm=lat("E_H_norm", H=10), obs_blind_r2_full=blind, belief_r2_mlp=probe("belief", "r2"), state_acc_mlp=probe("state", "accuracy"))
        row.update(pass_S=row["success"] >= TAU_S, pass_E=row["mae_k10"] <= TAU_E, pass_V=row["std_mean"] >= TAU_V)
        row["pass_all"] = row["pass_S"] and row["pass_E"] and row["pass_V"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("run").reset_index(drop=True)


def tci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return x.mean(), sd, x.mean() - h, x.mean() + h


def summarize(m):
    out = []
    for (fam, cfg), g in m.groupby(["family", "cfg"], sort=False):
        r = dict(family=fam, cfg=cfg, **{k: g[k].iloc[0] for k in ("config", "d", "Dh", "Dz", "Dp", "n_params", "n_params_probe")},
                 C=int(g.n_params_total.iloc[0]), n_seeds=len(g), n_diverged=int(g.diverged.sum()))
        gg = g[g.diverged == 0]
        for k in METRICS:
            r[f"{k}_mean"], r[f"{k}_sd"], r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = tci(gg[k])
        r.update(pass_S_mean=r["success_mean"] >= TAU_S, pass_E_mean=r["mae_k10_mean"] <= TAU_E, pass_V_mean=r["std_mean_mean"] >= TAU_V)
        r["viable"] = bool(r["pass_S_mean"] and r["pass_E_mean"] and r["pass_V_mean"])
        for k in ("pass_S", "pass_E", "pass_V", "pass_all"):
            r[f"n_seed_{k}"] = int(gg[k].sum())
        out.append(r)
    s = pd.DataFrame(out)
    return s.sort_values(["family", "C"], key=lambda c: c.map(FAM_ORDER.index) if c.name == "family" else c, kind="stable").reset_index(drop=True)


def mstar(s, m):
    """Minimum viable model per family: the viable configuration with the fewest learned parameters."""
    rows = []
    for fam in FAM_ORDER:
        g = s[s.family == fam]
        if not len(g):
            continue
        v = g[g.viable].sort_values("C")
        r = dict(family=fam, n_configs=len(g), C_range=f"{g.C.min()}-{g.C.max()}", viable_configs=";".join(v.cfg), Mstar_cfg="none in the evaluated range")
        if len(v):
            b = v.iloc[0]
            r.update(Mstar_cfg=b.cfg, Mstar_C=b.C, Mstar_success=b.success_mean, Mstar_mae_k10=b.mae_k10_mean, Mstar_std=b.std_mean_mean,
                     Mstar_n_seed_pass=b.n_seed_pass_all)
        r.update(best_success=g.success_mean.max(), best_mae_k10=g.mae_k10_mean.min())
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    run = 0.0
    for i, j in enumerate(idx[np.argsort(p[idx])]):
        run = max(run, (len(idx) - i) * p[j])
        out[j] = min(1.0, run)
    return out


def paired_tests(m):
    """Paired t-tests over seeds between families at matched sizes; Holm within comparison x metric."""
    m = m[m.diverged == 0].assign(key=lambda x: x.cfg.str.split("_", n=1).str[1])
    rows = []
    for comp, fa, fb in COMPARISONS:
        A, B = m[m.family == fa], m[m.family == fb]
        keys = [k for k in A.sort_values("n_params_total", kind="stable").key.unique() if k in set(B.key)]
        for met in TEST_METRICS:
            block = []
            for k in keys:
                a, b = A[A.key == k].set_index("seed")[met].align(B[B.key == k].set_index("seed")[met], join="inner")
                diff = (a - b).values.astype(float)
                mu, _, lo, hi = tci(diff)
                t, p = stats.ttest_rel(a.values, b.values) if len(diff) >= 2 and diff.std(ddof=1) > 0 else (np.nan, np.nan)
                block.append(dict(comparison=comp, key=k, metric=met, n=len(diff), mean_A=a.mean(), mean_B=b.mean(), diff_mean=mu,
                                  diff_ci_lo=lo, diff_ci_hi=hi, t=t, p=p))
            for r, h in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = h
            rows += block
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="folder of fresh runs (default: the published tables)")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    M = per_run_metrics(load(args.runs))
    S = summarize(M)
    for name, df in (("per_run_metrics", M), ("summary_stats", S), ("mstar", mstar(S, M)), ("tests", paired_tests(M))):
        df.to_csv(os.path.join(args.out, name + ".csv"), index=False)
    print(S[["family", "cfg", "C", "n_seeds", "success_mean", "mae_k10_mean", "std_mean_mean", "viable", "n_seed_pass_all"]].round(3).to_string())
