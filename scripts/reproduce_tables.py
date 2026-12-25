"""Rebuild the result tables of arXiv:2612.30235v1 from the per-run files in results/ and check them against the paper.

    python scripts/reproduce_tables.py            # writes results/tables/*.md and results/tables/check.csv

No model is trained or evaluated here: every number is recomputed from the stored per-seed (or per-episode)
outputs. The check compares each recomputed value with the value printed in the paper, at the printed precision.
Two kinds of difference are expected and marked in the output; any other disagreement makes the script exit with an error.
ROUNDED_TWICE: one unit in the last printed digit, because the paper rounded an already rounded number.
RERUN: results/gain_inference holds a full re-run of the gain experiments made for this release. It repeats the paper's
success counts except for the online gradient at gain 1.2, where one episode out of 600 more succeeds.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(ROOT, "tables")
CHECK = []
RERUN = {("Table 5", "EOP d = 16 + online log-gain gradient: gain 1.2"), ("Section 5.7", "d16 online - none 1.2: diff"),
         ("Section 5.7", "d16 online - none 1.2: p_holm")}
ROUNDED_TWICE = {("Table 2", "Persistence: MAE k=10"), ("Section 6.1", "lamp: posterior R2")}


def read(track, name):
    p = os.path.join(ROOT, track, name + ".csv")
    return pd.read_csv(p if os.path.exists(p) else p + ".gz")


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def check(table, item, value, paper, decimals=3):
    """Equal at the printed precision (1e-9 absorbs floating-point noise at a rounding boundary)."""
    ok = abs(value - paper) <= 0.5 * 10 ** -decimals + 1e-9
    CHECK.append(dict(table=table, item=item, recomputed=round(float(value), decimals + 2), paper=paper, ok=ok))


def write(name, title, df):
    os.makedirs(OUT, exist_ok=True)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in df.itertuples(index=False))
    with open(os.path.join(OUT, name + ".md"), "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n{head}{body}")
    print(f"\n{title}\n{df.to_string(index=False)}")


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


# ------------------------------------------------------------------ prediction and latent sufficiency (ring_main)
pred, prb, plan = read("ring_main", "pred"), read("ring_main", "probes"), read("ring_main", "plan")


def pr(df, group, model, config, k, col):
    d = df[(df.group == group) & (df.model == model) & (df.config == config) & (df.k == k)]
    return d.sort_values("seed")[col].values


def pb(group, model, config, target, metric, probe):
    d = prb[(prb.group == group) & (prb.model == model) & (prb.config == config) & (prb.target == target)
            & (prb.metric == metric) & (prb.probe == probe)]
    return d.sort_values("seed").value.values


NAMES = [("cell", "EOP, gradient correction", (0.140, 0.158, 0.372, 0.069, 0.914, 0.881)),
         ("amortised", "EOP, amortised correction", (0.102, 0.154, 0.605, 0.071, 0.939, 0.898)),
         ("window", "8-step window model", (0.265, 0.587, 1.180, 0.125, 0.651, 0.693)),
         ("gru", "GRU, squared error", (0.398, 0.712, 0.891, 0.114, 0.782, 0.800)),
         ("noaction", "EOP without actions", (0.514, 1.174, 0.922, 0.229, 0.351, 0.439)),
         ("noinfer", "EOP without correction (K = 0)", (1.458, 1.193, 0.903, 0.234, -0.001, 0.042)),
         ("persistence", "Persistence", (0.708, 1.515, 1.284, 0.277, 0.221, 0.300))]
COLS = ["KL k=1", "KL k=10", "KL k=30", "MAE k=10", "Posterior R2", "Position accuracy"]
rows = []
for m, lab, paper in NAMES:
    v = [pr(pred, "main", m, "main", k, "kl").mean() for k in (1, 10, 30)] + [pr(pred, "main", m, "main", 10, "mae").mean(),
         pb("main", m, "main", "belief", "r2", "mlp").mean(), pb("main", m, "main", "state", "accuracy", "mlp").mean()]
    rows.append([lab] + [f3(x) for x in v])
    for c, x, p in zip(COLS, v, paper):
        check("Table 2", f"{lab}: {c}", x, p)
u = [pb("probe_control", "cell", "untrained_steps0", *a).mean() for a in (("belief", "r2", "mlp"), ("state", "accuracy", "mlp"))]
rows.append(["Untrained EOP (probe control)", "-", "-", "-", "-"] + [f3(x) for x in u])
check("Table 2", "Untrained EOP: Posterior R2", u[0], 0.285)
check("Table 2", "Untrained EOP: Position accuracy", u[1], 0.418)
omae = pr(pred, "main", "cell", "main", 10, "mae_oracle").mean()
omap = pb("main", "cell", "main", "state", "accuracy", "oracle_map").mean()
rows.append(["Exact Bayes filter", "0", "0", "0", f3(omae), "1", f3(omap)])
check("Table 2", "Bayes filter: MAE k=10", omae, 0.062)
check("Table 2", "Bayes filter: MAP accuracy", omap, 0.933)
for lab, x, lohi in (("KL k=1", pr(pred, "main", "cell", "main", 1, "kl"), (0.132, 0.147)), ("KL k=30", pr(pred, "main", "cell", "main", 30, "kl"), (0.324, 0.421)),
                     ("KL k=10", pr(pred, "main", "cell", "main", 10, "kl"), (0.140, 0.176)),
                     ("Posterior R2", pb("main", "cell", "main", "belief", "r2", "mlp"), (0.898, 0.930))):
    for side, a, b in zip(("CI low", "CI high"), ci(x)[1:], lohi):
        check("Table 2", f"EOP: {lab} {side}", a, b)
write("table2_prediction", "Table 2. Prediction and latent sufficiency (ring, d = 16, 5 seeds)", pd.DataFrame(rows, columns=["Model"] + COLS))

# ------------------------------------------------------------------ planning on the standard task (ring_main)
def pl(model, ctrl, group="main", config="main", col="success_rate"):
    d = plan[(plan.group == group) & (plan.config == config) & (plan.model == model) & (plan.controller == ctrl)]
    return d.sort_values("seed")[col].values


CTRL = [("persistence", "truestate", "True-state planner", 1.000, 10.5), ("persistence", "oracle_ps", "Posterior-sampling planner", 0.995, 16.2),
        ("cell", "model", "EOP latent planner", 0.882, 20.1), ("amortised", "model", "EOP latent planner, amortised correction", 0.860, 16.2),
        ("persistence", "oracle", "Open-loop exact-posterior planner", 0.745, 14.4), ("window", "model", "Window-model planner", 0.716, 21.5),
        ("gru", "model", "GRU planner", 0.470, 29.7), ("cell", "memoryless", "EOP with latent reset every step", 0.237, 27.7),
        ("persistence", "reactive", "Reactive hill-climbing controller", 0.135, 11.6), ("persistence", "random", "Random actions", 0.028, 23.2),
        ("noaction", "model", "EOP without actions", 0.020, 11.3)]
CIS = {"Posterior-sampling planner": (0.991, 0.999), "EOP latent planner": (0.794, 0.970), "EOP latent planner, amortised correction": (0.790, 0.930),
       "Open-loop exact-posterior planner": (0.693, 0.797), "Window-model planner": (0.639, 0.793)}
rows = []
for m, c, lab, ps, pt in CTRL:
    s, t = pl(m, c), pl(m, c, col="steps_mean")
    mu, lo, hi = ci(s)
    rows.append([lab, f"{mu:.3f}", f"[{lo:.3f}, {hi:.3f}]", f"{np.nanmean(t):.1f}"])
    check("Table 3", f"{lab}: success", mu, ps)
    check("Table 3", f"{lab}: steps to success", np.nanmean(t), pt, 1)
    if lab in CIS:
        check("Table 3", f"{lab}: CI low", lo, CIS[lab][0])
        check("Table 3", f"{lab}: CI high", hi, CIS[lab][1])
write("table3_planning", "Table 3. Standard-task planning (ring, 5 seeds x 200 episodes)",
      pd.DataFrame(rows, columns=["Controller", "Success", "95% t-interval", "Steps to success"]))

# ------------------------------------------------------------------ capacity sweep
cap = read("capacity", "per_run_metrics")
rows = []
PAPER_CAP = {4: (226, 0.520, 0.143, 0.548), 8: (514, 0.920, 0.083, 0.839), 16: (1378, 0.873, None, 0.918), 1: (73, None, None, 0.149),
             2: (118, None, None, 0.239), 32: (4258, None, None, 0.959)}
for d in (1, 2, 4, 8, 16, 32):
    g = cap[(cap.family == "EOP") & (cap.d == d)]
    s, e, r = g.success.mean(), g.mae_k10.mean(), g.belief_r2_mlp.mean()
    n_pass = int((g.success.ge(0.80) & g.mae_k10.le(0.10) & g.std_mean.ge(0.05)).sum())
    rows.append([d, int(g.n_params_total.iloc[0]), f3(s), f3(e), f3(r), f"{n_pass}/{len(g)}"])
    for lab, x, p in zip(("parameters", "success", "MAE k=10", "Posterior R2"), (g.n_params_total.iloc[0], s, e, r), PAPER_CAP[d]):
        if p is not None:
            check("Section 5.4", f"EOP d={d}: {lab}", x, p, 0 if lab == "parameters" else 3)
g = cap[(cap.family == "EOP") & (cap.d == 8)]
for lab, x, lohi in (("success", g.success, (0.802, 1.038)), ("MAE k=10", g.mae_k10, (0.060, 0.107))):
    for side, a, b in zip(("CI low", "CI high"), ci(x)[1:], lohi):
        check("Section 5.4", f"EOP d=8: {lab} {side}", a, b)
write("figure2_capacity", "Figure 2. Capacity sweep of EOP (3 seeds; thresholds: success >= 0.80, MAE <= 0.10, latent std >= 0.05)",
      pd.DataFrame(rows, columns=["d", "Parameters", "Success", "MAE k=10", "Posterior R2", "Seeds passing"]))

# ------------------------------------------------------------------ ablations (ring_main; default = seeds 0-2 of the main runs)
pred02, plan02 = pred[pred.seed <= 2], plan[plan.seed <= 2]
AB = [("Default (K = 3, H = 10, 1,500 updates)", "main", "main", (0.137, 0.151, 0.348, 0.918, 0.873)),
      ("K = 1", "ablation_K", "K=1", (0.133, 0.141, 0.323, 0.929, 0.920)), ("K = 5", "ablation_K", "K=5", (0.136, 0.148, 0.354, 0.922, 0.857)),
      ("H = 1", "ablation_H", "H=1", (0.099, 0.346, 1.010, 0.900, 0.947)), ("H = 5", "ablation_H", "H=5", (0.114, 0.196, 0.542, 0.922, 0.803)),
      ("H = 15", "ablation_H", "H=15", (0.157, 0.141, 0.271, 0.924, 0.923)),
      ("4,000 updates", "capacity", "d16_steps4000", (0.097, 0.105, 0.330, 0.949, 0.943)),
      ("d = 32, 4,000 updates", "capacity", "d32_steps4000", (0.057, 0.073, 0.331, 0.971, 0.902))]
rows = []
for lab, g, c, paper in AB:
    v = [pr(pred02, g, "cell", c, k, "kl").mean() for k in (1, 10, 30)]
    v.append(pb(g, "cell", c, "belief", "r2", "mlp")[:3].mean())
    p = plan02[(plan02.group == g) & (plan02.config == c) & (plan02.model == "cell") & (plan02.controller == "model")]
    v.append(p.success_rate.mean())
    rows.append([lab] + [f3(x) for x in v])
    for m, x, q in zip(("KL k=1", "KL k=10", "KL k=30", "Posterior R2", "success"), v, paper):
        check("Table 4", f"{lab}: {m}", x, q)
write("table4_ablations", "Table 4. Ablations of the correction and the training horizon (d = 16, 3 seeds)",
      pd.DataFrame(rows, columns=["Setting", "KL k=1", "KL k=10", "KL k=30", "Posterior R2", "Success"]))

# ------------------------------------------------------------------ robustness
rob, rpb = read("robustness", "plan"), read("robustness", "probes")
std = rob[rob.task == "standard"]
rows = []
for sg, eop, ops, r2 in ((0.0, 0.982, 1.000, None), (0.01, 0.973, 1.000, 0.985), (0.05, 0.873, 0.993, 0.918), (0.1, 0.730, 0.882, 0.847),
                         (0.2, 0.480, 0.512, 0.696)):
    a = std[(std.group == "noise") & (std.mlabel == "EOP") & (std.sigma == sg)].success_rate.mean()
    ref = {c: std[(std.group == "ref_noise") & (std.controller == c) & (std.sigma == sg)].success_rate.mean() for c in ("oracle_ps", "reactive")}
    q = rpb[(rpb.group == "noise") & (rpb.mlabel == "EOP") & (rpb.sigma == sg) & (rpb.latent == "full") & (rpb.probe == "mlp")
            & (rpb.target == "belief") & (rpb.metric == "r2")].value.mean()
    rows.append([sg, f3(a), f3(ref["oracle_ps"]), f3(ref["reactive"]), f3(q)])
    check("Section 5.6", f"sigma={sg}: EOP success", a, eop)
    check("Section 5.6", f"sigma={sg}: posterior-sampling planner", ref["oracle_ps"], ops)
    if r2:
        check("Section 5.6", f"sigma={sg}: EOP posterior R2", q, r2)
write("figure3_noise", "Figure 3. Standard-task success against observation noise (d = 16, 3 seeds x 200 episodes)",
      pd.DataFrame(rows, columns=["sigma", "EOP latent planner", "Posterior-sampling planner", "Reactive controller", "EOP posterior R2"]))
sl = std[(std.group == "shift") & (std.mlabel == "EOP") & (std.test_env == "slip=0.15")].success_rate.mean()
check("Section 5.6", "slip 0.15: EOP success", sl, 0.815)
dark = rob[(rob.group == "dark") & (rob.task == "darkness")]
rows = []
for L, e, o in ((8, 0.350, 0.410), (16, 0.472, 0.552), (32, 0.493, 0.603)):
    a = dark[(dark.dark_len == L) & (dark.mlabel == "EOP")].success_rate.mean()
    b = dark[(dark.dark_len == L) & (dark.controller == "oracle_ps")].success_rate.mean()
    rows.append([L, f3(a), f3(b)])
    check("Section 5.6", f"darkness {L}: EOP", a, e)
    check("Section 5.6", f"darkness {L}: posterior-sampling planner", b, o)
write("section5.6_darkness", "Section 5.6. Darkness task against the number of missing readings (3 seeds x 200 episodes)",
      pd.DataFrame(rows, columns=["Steps without readings", "EOP latent planner", "Posterior-sampling planner"]))

# ------------------------------------------------------------------ gain inference (per-episode runs)
ep = read("gain_inference", "episodes")
new = ep.groupby(["model", "variant", "gain", "seed"]).success.mean().reset_index()
shift = std[(std.mlabel == "EOP") & (std.group == "shift") & std.test_env.str.startswith("scale")]
old = [dict(model="d16", variant="none", gain=float(r.test_env.split("=")[1]), seed=r.seed, success=r.success_rate) for r in shift.itertuples()]
base = std[(std.mlabel == "EOP") & (std.group == "noise") & (std.sigma == 0.05)]
old += [dict(model="d16", variant="none", gain=1.0, seed=r.seed, success=r.success_rate) for r in base.itertuples()]
old += [dict(model="d8", variant="none", gain=1.0, seed=r.seed, success=r.success) for r in cap[(cap.family == "EOP") & (cap.d == 8)].itertuples()]
gain = pd.concat([new, pd.DataFrame(old)], ignore_index=True)
for c in ("reactive", "oracle_ps"):
    d = std[(std.controller == c) & std.group.isin(["ref_shift", "ref_noise"]) & (std.sigma == 0.05) & (std.test_env != "slip=0.15")]
    old = [dict(model="reference", variant=c, gain=float(r.test_env.split("=")[1]) if "=" in r.test_env else 1.0, seed=r.seed, success=r.success_rate)
           for r in d.itertuples()]
    gain = pd.concat([gain, pd.DataFrame(old)], ignore_index=True)
gain = gain.sort_values(["model", "variant", "gain", "seed"]).reset_index(drop=True)
gain.to_csv(os.path.join(ROOT, "gain_inference", "per_seed.csv"), index=False)


def gs(model, variant, g):
    d = gain[(gain.model == model) & (gain.variant == variant) & np.isclose(gain.gain, g)].sort_values("seed")
    return d.success.values if len(d) == 3 else np.full(3, np.nan)


G = [("EOP d = 16, uncorrected", "d16", "none", (0.002, 0.873, 0.042)), ("EOP d = 16 + online log-gain gradient", "d16", "online", (0.630, 0.692, 0.253)),
     ("EOP d = 16 + gain bank, 21 gains", "d16", "bank", (0.858, 0.772, 0.758)), ("EOP d = 16 + gain bank, 41 gains (post hoc)", "d16", "bank41", (0.837, 0.763, 0.710)),
     ("EOP d = 16 + known gain (upper bound)", "d16", "known", (0.888, None, 0.845)), ("EOP d = 8, uncorrected", "d8", "none", (0.000, 0.920, 0.068)),
     ("EOP d = 8 + gain bank, 21 gains", "d8", "bank", (0.890, 0.883, 0.812)), ("Reactive hill-climbing controller", "reference", "reactive", (0.123, 0.135, 0.150)),
     ("Posterior-sampling planner", "reference", "oracle_ps", (0.983, 0.993, 1.000))]
rows = []
for lab, m, v, paper in G:
    x = [gs(m, v, g).mean() for g in (0.8, 1.0, 1.2)]
    rows.append([lab] + [f3(a) for a in x])
    for g, a, p in zip((0.8, 1.0, 1.2), x, paper):
        if p is not None:
            check("Table 5", f"{lab}: gain {g}", a, p)
write("table5_gain", "Table 5. Standard-task success under a test-time change of light gain (3 seeds x 200 episodes, no retraining)",
      pd.DataFrame(rows, columns=["Controller", "Gain 0.8", "Gain 1.0", "Gain 1.2"]))


def holm(p):
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


FAM = {"recovery, d = 16": [("d16", "bank", "none", 0.8), ("d16", "bank", "none", 1.2), ("d16", "online", "none", 0.8), ("d16", "online", "none", 1.2)],
       "cost and remaining gap, d = 16": [("d16", "bank", "none", 1.0), ("d16", "online", "none", 1.0), ("d16", "known", "bank", 0.8), ("d16", "known", "bank", 1.2),
                                          ("d16", "bank", "online", 0.8), ("d16", "bank", "online", 1.2)],
       "d = 8": [("d8", "bank", "none", 0.8), ("d8", "bank", "none", 1.2), ("d8", "bank", "none", 1.0)],
       "sweep, d = 16": [("d16", "bank", "none", g) for g in (0.7, 0.9, 1.1, 1.3)]}
T = []
for fam, tests in FAM.items():
    block = []
    for m, a, b, g in tests:
        x, y = gs(m, a, g), gs(m, b, g)
        mu, lo, hi = ci(x - y)
        t, p = stats.ttest_rel(x, y)
        block.append(dict(family=fam, model=m, contrast=f"{a} - {b}", gain=g, mean_a=x.mean(), mean_b=y.mean(), diff=mu, ci_low=lo, ci_high=hi, t=t, p=p, n_seeds=3))
    for r, h in zip(block, holm(np.array([r["p"] for r in block]))):
        r["p_holm"] = h
    T += block
T = pd.DataFrame(T)
T.to_csv(os.path.join(ROOT, "gain_inference", "tests.csv"), index=False)
Tq = T.set_index(["model", "contrast", "gain"])
for key, paper in {("d16", "bank - none", 0.8): dict(diff=0.857, ci_low=0.620, ci_high=1.093, p_holm=0.016),
                   ("d16", "bank - none", 1.2): dict(diff=0.717, ci_low=0.410, ci_high=1.024, p_holm=0.029),
                   ("d16", "known - bank", 0.8): dict(diff=0.030), ("d16", "known - bank", 1.2): dict(diff=0.087),
                   ("d16", "online - none", 0.8): dict(diff=0.628, p_holm=0.049), ("d16", "online - none", 1.2): dict(diff=0.212, p_holm=0.060),
                   ("d16", "bank - none", 1.0): dict(diff=-0.102, ci_low=-0.149, ci_high=-0.055, p=0.011, p_holm=0.068),
                   ("d16", "bank - none", 0.7): dict(diff=0.882, p_holm=0.007), ("d16", "bank - none", 0.9): dict(diff=0.425, p_holm=0.018),
                   ("d16", "bank - none", 1.1): dict(diff=0.422, p_holm=0.10), ("d16", "bank - none", 1.3): dict(diff=0.672, p_holm=0.025)}.items():
    for col, v in paper.items():
        check("Section 5.7", f"{' '.join(map(str, key))}: {col}", Tq.loc[key, col], v, 2 if v == 0.10 else 3)


def near(d, t):
    return (np.abs(np.log(d[f"ghat_t{t}"] / d.gain)) < np.log(1.051)).mean()


e = {(v, g): d for (v, g), d in ep[ep.model == "d16"].groupby(["variant", "gain"])}
if ("bank", 1.0) in e:
    b1 = e["bank", 1.0]
    b1 = b1[np.abs(np.log(b1.ghat_t10)) < np.log(1.051)]
    raw = read("robustness", "plan_episodes")
    raw = raw[(raw.group == "noise") & (raw.mlabel == "EOP") & (raw.sigma == 0.05) & (raw.task == "standard") & (raw.controller == "model")]
    both = b1.merge(raw[["seed", "episode", "success"]], on=["seed", "episode"], suffixes=("", "_uncorrected"))
    check("Section 5.7", "bank, gain 1.0, estimate within 5% at step 10: success", both.success.mean(), 0.783)
    check("Section 5.7", "the same episodes, uncorrected", both.success_uncorrected.astype(bool).mean(), 0.858)
    for g, grid, onl, frac in ((0.8, 0.805, 0.917, 0.03), (1.2, 1.192, 1.051, 0.17)):
        check("Section 5.7", f"bank, gain {g}: median estimate at step 10", e["bank", g].ghat_t10.median(), grid)
        check("Section 5.7", f"bank, gain {g}: share within 5% at step 60", near(e["bank", g], 60), 0.90, 2)
        check("Section 5.7", f"online, gain {g}: median estimate at step 10", e["online", g].ghat_t10.median(), onl)
        check("Section 5.7", f"online, gain {g}: share within 5% at step 10", near(e["online", g], 10), frac, 2)
    check("Section 5.7", "bank, gain 1.0: share more than 5% off at step 5", 1 - near(e["bank", 1.0], 5), 0.76, 2)

# ------------------------------------------------------------------ other numbers quoted in the text
hyp, oth = read("hypotheses", "per_run_metrics"), read("other_worlds", "summary")


def h(label, col):
    return hyp[hyp.label == label][col].mean()


for lab, col, p, dec in (("eop_d16", "cf5_corr_centered", 0.979, 3), ("eop_d8", "cf5_corr_centered", 0.948, 3), ("eop_d16", "cf5_oracle_corr_centered", 0.994, 3),
                         ("eop_d16", "obs_blind_r2_full", -0.55, 2)):
    check("Section 5.2", f"{lab}: {col}", h(lab, col), p, dec)
check("Section 5.2", "EOP: linear probe R2", pb("main", "cell", "main", "belief", "r2", "linear").mean(), 0.879)
check("Section 5.9", "EOP: linear regression R2", pb("main", "cell", "main", "belief", "r2", "ridge").mean(), 0.306)
check("Section 5.9", "Untrained EOP: linear probe R2", pb("probe_control", "cell", "untrained_steps0", "belief", "r2", "linear").mean(), 0.180)
loc = read("ring_main", "localisation_speed")
for m, pbn, p in (("cell", "mlp", 8), ("cell", "oracle_map", 5), ("gru", "mlp", 27)):
    d = loc[(loc.group == "main") & (loc.model == m) & (loc.probe == pbn)]
    check("Section 5.2", f"{m}/{pbn}: steps to 80% position accuracy", d.t_reach_0_8.iloc[0], p, 0)
succ, react = pl("cell", "model"), pl("persistence", "reactive")
check("Section 5.3", "EOP - reactive", (succ - react).mean(), 0.747)
check("Section 5.3", "posterior-sampling - EOP", (pl("persistence", "oracle_ps") - succ).mean(), 0.113)
check("Section 5.3", "true-state - EOP", (pl("persistence", "truestate") - succ).mean(), 0.118)
reg = read("ring_main", "success_by_start_region")
reg = reg[reg.start_region.str.startswith("global-peak flanks")].set_index("agent").success_mean_over_seeds
check("Section 5.3", "open-loop exact-posterior planner from the flanks", reg["oracle"], 0.389)
check("Section 5.3", "EOP latent planner from the flanks", reg["cell:model"], 0.855)
for lab, col, p in (("eop_d8", "succ_darkness_model", 0.555), ("refs", "succ_darkness_oracle", 0.613), ("refs", "succ_darkness_reactive", 0.067),
                    ("refs", "succ_darkness_random", 0.017)):
    check("Section 5.3", f"darkness, {lab}: {col}", h(lab, col), p)
floor = read("ring_main", "head_kl_floor").query("env == 'ring'").kl_floor_mean.max()
check("Section 5.1", "density-head KL floor at most 0.0001 (1 = yes)", floor <= 0.0001, 1, 0)
ctl = cap[cap.family.isin(["D", "E", "D_rep", "E_rep"])].groupby("cfg").agg(s=("success", "mean"), e=("mae_k10", "mean"), v=("std_mean", "mean"), b=("obs_blind_r2", "mean"))
check("Section 5.8", "controls: best mean success", ctl.s.max(), 0.21, 2)
check("Section 5.8", "controls: best MAE k=10", ctl.e.min(), 0.18, 2)
check("Section 5.9", "joint-embedding configurations above the variance floor", (ctl.v >= 0.05).sum(), 32, 0)
check("Section 5.9", "of which observation-blind (R2 > 0.5)", (ctl.b > 0.5).sum(), 14, 0)
d4 = cap[(cap.family == "EOP") & (cap.d == 4)]
check("Section 5.9", "EOP d=4: latent std", d4.std_mean.mean(), 0.667)
check("Section 5.9", "EOP d=4: smallest effective rank", d4.effective_rank.min(), 2.0, 1)
check("Section 5.9", "EOP d=4: largest effective rank", d4.effective_rank.max(), 3.1, 1)
check("Section 5.9", "EOP d=4: blindness R2", d4.obs_blind_r2.mean(), -0.48, 2)
for w, p in (("arena", 0.33), ("lamp", 0.55)):
    d = oth[(oth.env == w) & (oth.group == "main") & (oth.model == "cell") & (oth.metric == "belief_r2_mlp")]
    check("Section 6.1", f"{w}: posterior R2", d["mean"].iloc[0], p, 2)

C = pd.DataFrame(CHECK)
C["note"] = ["" if r.ok else "paper rounded twice" if (r.table, r.item) in ROUNDED_TWICE else "re-run: one episode in 600"
             if (r.table, r.item) in RERUN else "DIFFERS" for r in C.itertuples()]
C.to_csv(os.path.join(OUT, "check.csv"), index=False)
print(f"\n{int(C.ok.sum())} of {len(C)} published values reproduced at the printed precision")
if (~C.ok).any():
    print(C[~C.ok].to_string(index=False))
sys.exit(int((C.note == "DIFFERS").any()))
