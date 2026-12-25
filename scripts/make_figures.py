"""Redraw Figures 2-4 of arXiv:2612.30235v1 from results/ (run scripts/reproduce_tables.py first: it writes the
per-seed gain table that the last figure reads).

    python scripts/make_figures.py      # writes figures/figure2_capacity.png, figure3_noise.png, figure4_gain.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY = "#1F5FA8", "#C8641B", "#6B6B6B"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2: capacity frontier
cap = pd.read_csv(os.path.join(RES, "capacity", "per_run_metrics.csv"))
cap = cap[cap.family == "EOP"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
for ax, col, lab, thr, thr_lab in ((axes[0], "success", "Planning success (standard task)", 0.80, "threshold 0.80"),
                                   (axes[1], "mae_k10", "10-step prediction error (MAE)", 0.10, "threshold 0.10")):
    m = cap.groupby("n_params_total")[col].mean()
    ax.axhline(thr, color=GREY, lw=0.9, ls="--")
    ax.scatter(cap.n_params_total, cap[col], s=12, color=BLUE, alpha=0.45, lw=0, zorder=3)
    ax.plot(m.index, m.values, "-o", color=BLUE, lw=1.6, ms=5, zorder=4)
    ax.scatter([514], [m.loc[514]], s=110, facecolor="none", edgecolor=ORANGE, lw=1.6, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(m.index, [f"{int(p):,}\n({d})" for p, d in zip(m.index, (1, 2, 4, 8, 16, 32))])
    ax.minorticks_off()
    ax.set_xlabel("Learned parameters (latent size d)")
    ax.set_ylabel(lab)
    ax.set_xlim(58, 5400)
    ax.annotate(thr_lab, (60, thr), xytext=(0, 3), textcoords="offset points", color=GREY, fontsize=8)
bayes = cap.mae_oracle_k10.mean()
axes[1].axhline(bayes, color="black", lw=0.9, ls=":")
axes[1].annotate("exact Bayes filter", (60, bayes), xytext=(0, 3), textcoords="offset points", fontsize=8)
axes[0].set_ylim(-0.04, 1.04)
axes[1].set_ylim(0.04, 0.25)
axes[0].annotate("smallest viable model\n(514 parameters)", (514, cap[cap.d == 8].success.mean()), xytext=(18, -62), textcoords="offset points",
                 fontsize=8, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkB=7))
for ax, l in zip(axes, "ab"):
    ax.text(-0.16, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
save(fig, "figure2_capacity")

# ------------------------------------------------------------------ Figure 3: observation noise
rob = pd.read_csv(os.path.join(RES, "robustness", "plan.csv"))
rob = rob[rob.task == "standard"]
S = [0.0, 0.01, 0.05, 0.1, 0.2]
fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
for d, lab, c, mk, ls, dx in ((rob[(rob.group == "ref_noise") & (rob.controller == "oracle_ps")], "posterior-sampling planner (exact filter)", GREY, "s", "--", -0.07),
                              (rob[(rob.group == "noise") & (rob.mlabel == "EOP")], "EOP latent planner, d = 16", BLUE, "o", "-", 0.0),
                              (rob[(rob.group == "ref_noise") & (rob.controller == "reactive")], "reactive hill-climbing controller", ORANGE, "^", ":", 0.07)):
    g = d.groupby("sigma").success_rate
    x = np.arange(len(S))
    ax.plot(x, g.mean().loc[S], marker=mk, color=c, ls=ls, lw=1.6, ms=5, label=lab, zorder=4)
    ax.scatter([S.index(s) + dx for s in d.sigma], d.success_rate, s=11, color=c, alpha=0.45, lw=0, zorder=3)
ax.set_xticks(range(len(S)), [str(s) for s in S])
ax.set_xlabel("Observation noise σ (same in training and test)")
ax.set_ylabel("Planning success")
ax.set_ylim(-0.03, 1.05)
fig.legend(loc="outside lower center", ncols=1)
save(fig, "figure3_noise")

# ------------------------------------------------------------------ Figure 4: gain tolerance
g = pd.read_csv(os.path.join(RES, "gain_inference", "per_seed.csv"))
g = g[g.model == "d16"]
fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
for v, lab, c, mk, ls, dx in (("known", "true gain given (upper bound)", GREY, "s", "", 0.012), ("bank", "gain bank, 21 gains", BLUE, "o", "-", 0.0),
                              ("none", "uncorrected", ORANGE, "^", "--", 0.0)):
    d = g[g.variant == v]
    m = d.groupby("gain").success.mean()
    ax.plot(m.index + dx, m.values, marker=mk, color=c, ls=ls or "none", lw=1.6, ms=5, label=lab, zorder=4,
            markerfacecolor="white" if v == "known" else c)
    ax.scatter(d.gain + dx, d.success, s=11, color=c, alpha=0.45, lw=0, zorder=3)
ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
ax.set_xlabel("Light gain at test time (training gain = 1)")
ax.set_ylabel("Planning success")
ax.set_ylim(-0.03, 1.05)
fig.legend(loc="outside lower center", ncols=1)
save(fig, "figure4_gain")
