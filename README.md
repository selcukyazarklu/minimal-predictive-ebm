# A minimal action-conditioned energy-based predictive model

Code, trained models and per-run results for

> Selçuk Yazar, **A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation**, 2026. [arXiv:2612.30235](https://arxiv.org/abs/2612.30235)

An agent on a ring of 24 positions sees one noisy light reading per step, and most positions give the same reading. The model (EOP, energy-based observation prediction) keeps a small latent state, moves it with an action-gated transition, scores the next reading with an energy that is normalised exactly by one-dimensional quadrature, and corrects the state after each reading with a few prediction-error steps. It is trained only on the likelihood of future readings. Because the world is small, an exact Bayes filter is available as the reference for everything the model learns.

![Capacity sweep: planning success and prediction error against the number of learned parameters](figures/figure2_capacity.png)

*Figure 2 of the paper, redrawn from `results/capacity`. Small dots are single seeds, large dots their means.*

| Result | EOP | Comparison |
|---|---|---|
| Smallest model that passes the preset thresholds on every seed | 514 parameters (d = 8), planning success 0.920 | no control model with 25–1,017 parameters passes |
| 10-step KL divergence from the exact Bayes predictive density (d = 16) | 0.158 nats | 0.587 window model, 0.712 GRU, 1.515 persistence |
| Filtering posterior decoded from the latent state (d = 16) | R² = 0.914 | 0.285 for an untrained model |
| Planning success in the latent state (d = 16) | 0.882 | 0.135 reactive controller, 0.995 posterior-sampling planner on the exact filter |
| Planning success after a ±20% change of light gain, no retraining (d = 16) | 0.858 / 0.758 with a gain bank | 0.002 / 0.042 uncorrected |

## Install

Python 3.10 or later; everything runs on a CPU.

```bash
git clone <this repository>
cd minimal-predictive-ebm
pip install -e ".[test]"
python -m pytest -q tests        # 103 tests, about 20 s
```

`environment.yml` pins the versions used for the paper's runs (Python 3.11, PyTorch 2.14.1). The tests, the quick start, the training command below and the gain-inference runs were also checked with Python 3.13 and PyTorch 2.16.

## Quick start

```bash
python examples/quickstart.py    # loads the 514-parameter model, follows it, lets it plan (about 20 s)
```

Train the same model from scratch and evaluate it (1–10 minutes, depending on the machine):

```bash
python -m pcell.ring_run --method eop --d 8 --seed 0 --plan --tasks standard --controllers model --out runs/eop_d8_s0
```

This writes `pred.csv`, `probes.csv`, `latent_metrics.csv`, `plan.csv`, `run_info.csv` and `model.pt` to `runs/eop_d8_s0`. Training is seeded, but weights depend on the platform and the PyTorch version, so expect results close to the published ones, not identical.

## Check the paper's numbers

```bash
python scripts/reproduce_tables.py    # seconds; writes results/tables/
python scripts/make_figures.py        # redraws Figures 2-4 into figures/
```

The first script recomputes the result tables and the main numbers quoted in the text from the stored per-seed and per-episode outputs, without training anything, and compares each with the value printed in arXiv v1 (`results/tables/check.csv`). 257 of the 262 values agree at the printed precision. The other five are small and known:

- Two were rounded twice in the paper and are off by one unit in the last digit: the 10-step MAE of persistence (0.276, printed 0.277) and the posterior R² in the lamp world (0.54, printed 0.55).
- Three come from one episode. `results/gain_inference` is a full re-run of the gain experiments made for this release; it repeats the paper's success counts except for the online log-gain gradient at gain 1.2, where 153 instead of 152 of 600 episodes succeed (0.255, printed 0.253, and the two test values that depend on it).

Which file backs which part of the paper:

| In the paper | Data | Written to |
|---|---|---|
| Table 2, Sections 5.1–5.2 | `results/ring_main` | `results/tables/table2_prediction.md` |
| Table 3, Section 5.3 | `results/ring_main`, `results/hypotheses` (darkness task) | `results/tables/table3_planning.md` |
| Figure 2, Section 5.4 | `results/capacity` | `results/tables/figure2_capacity.md` |
| Table 4, Section 5.5 | `results/ring_main` | `results/tables/table4_ablations.md` |
| Figure 3, Section 5.6 | `results/robustness` | `results/tables/figure3_noise.md`, `section5.6_darkness.md` |
| Table 5, Figure 4, Section 5.7 | `results/gain_inference`, `results/robustness` | `results/tables/table5_gain.md` |
| Sections 5.2, 5.8, 5.9 (counterfactuals, control models) | `results/hypotheses`, `results/capacity` | `results/tables/check.csv` |
| Section 6.1 (two harder worlds) | `results/other_worlds` | `results/tables/check.csv` |

## Repeat the experiments

Each folder in `experiments/` holds the job list, a resumable runner and the analysis. Run the commands inside the folder. Times are single-core totals on the machine used for the paper.

| Folder | What it covers | Commands | Runs | CPU time |
|---|---|---|---|---|
| `ring_main` | model against baselines, ablations | `python make_jobs.py`, `python runner.py 3`, `python analyze_ring.py`, `python analyze_ring_env.py` | 83 | 32 h |
| `capacity` | model size sweep, control models | `python runner.py`, `python aggregate.py --runs runs` | 147 | 11 h |
| `hypotheses` | control models, counterfactual tests, darkness task | `python runner.py`, `python analyze.py` | 135 | 13 h |
| `robustness` | noise, slip, gain shift, length of darkness | `python runner.py`, `python aggregate.py` | 138 | 12 h |
| `gain_inference` | test-time gain inference on frozen models | `python run_gain.py --workers 2` | 72 | 2 h |

`ring_main/head_floor.py` computes the density-head limit quoted in Section 5.1. The viability thresholds, written down before the capacity sweep, are in [`docs/thresholds.md`](docs/thresholds.md).

## What is where

```
pcell/          simulator, exact Bayes filter, model, baselines and controls, training, evaluation, planner
experiments/    job lists, runners and analysis scripts
models/         388 trained checkpoints (weights and training arguments), one folder per run
results/        per-run and per-episode outputs, summaries and tests; files over 1 MB are gzipped CSV
scripts/        table check and figures
examples/       quick start
docs/           reference for the models, commands and CSV columns; thresholds
tests/          unit tests
```

pandas reads the gzipped files directly: `pd.read_csv("results/ring_main/plan_episodes.csv.gz")`.

## Names in the code

The code was written before the paper's terminology was settled, and its names were kept so that it still matches the stored outputs.

| Paper | Code and CSV files |
|---|---|
| EOP, gradient correction | `eop` (`pcell.ring_run`), `cell` (`pcell.run`, `results/ring_main`) |
| EOP with amortised correction / without actions / without correction (K = 0) | `amortised` / `noaction` / `noinfer` |
| exact Bayes filter | `oracle` |
| filtering posterior, posterior R² | `belief`, `belief_r2` |
| open-loop exact-posterior / posterior-sampling / true-state planner | `oracle` / `oracle_ps` / `truestate` |
| reactive hill-climbing controller, latent reset every step | `reactive`, `memoryless` |
| scalar light sensor | photoreceptor |
| memoryless and recurrent observation predictors | `B`, `C` |
| joint-embedding controls | `D`–`G`; `Drep`, `Erep` with a jointly trained light probe and a 10-step loss |
| pointwise / Wasserstein displacement-matching loss on the EOP latent | `eopP` / `eopW` |

[`docs/REFERENCE.md`](docs/REFERENCE.md) describes every model, option and output column.

## Citation

```bibtex
@misc{yazar2026minimal,
  title         = {A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation},
  author        = {Yazar, Sel{\c{c}}uk},
  year          = {2026},
  eprint        = {2612.30235},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.30235}
}
```

## License and contact

MIT, see [`LICENSE`](LICENSE). Questions: Selçuk Yazar, Department of Software Engineering, Kırklareli University, selcukyazar@klu.edu.tr
