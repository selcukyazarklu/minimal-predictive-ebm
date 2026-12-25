"""pcell -- single-photoreceptor ring world: methods for action-conditioned predictive-state learning.

v2 (ring method comparison): ring_methods (eop, B, C, D-G), ring_eval, ring_tasks, ring_run (CLI).
v1 testbed modules below are unchanged.

Modules
-------
envs      batched discrete POMDPs with a scalar photoreceptor (ring, arena, lamp)
oracle    exact Bayes filter, k-step predictive mixtures, NLL, grid densities
models    PredictiveCell (gradient / amortised inference) and baselines
train     multi-step NLL / MSE training loop
evaluate  prediction metrics (NLL, MAE, KL to oracle) and latent probes
planning  CEM model-predictive control and comparison controllers
run       command-line entry point  (python -m pcell.run ...)
ring_methods  v2 methods: EOP (energy-based observation prediction), B, C, JEPA family D-G
ring_eval     v2 evaluations (prediction, latent metrics, probes, counterfactual cloning)
ring_tasks    v2 planning tasks (standard, darkness) and controllers
ring_run      v2 CLI  (python -m pcell.ring_run ...)
"""
import os as _os

# keep BLAS single-threaded unless the caller already decided otherwise
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "2.1.0"

from .envs import make_env, DiscretePOMDP, StickyRandomPolicy, sample_trajectories, ENV_NAMES  # noqa: E402,F401
from .oracle import BayesOracle  # noqa: E402,F401
from .models import build_model, count_params, MODEL_NAMES  # noqa: E402,F401
