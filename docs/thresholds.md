# Capacity track: pre-registered minimum-viable thresholds (fixed before the sweep)

Written before any capacity-sweep run was launched. Values are taken from the approved plan; not to be changed.

| symbol | quantity | rule | source column |
|---|---|---|---|
| tau_S | planning success, standard task, controller `model`, 200 episodes per seed | mean over seeds >= 0.80 | plan.csv: task=standard, controller=model, success_rate |
| tau_E | 10-step open-loop observation MAE on the fixed test set (oracle 0.062) | mean over seeds <= 0.10 | pred.csv: k=10, test_env=none, mae |
| tau_V | latent standard deviation, mean over dimensions (non-collapsed) | mean over seeds >= 0.05 | latent_metrics.csv: metric=std_mean, latent = z (JEPA D/E) or h (EOP) |

* A configuration is *viable* when all three thresholds hold on the seed means (seeds 0, 1, 2).
* Capacity C(M) = `n_params_total` (all learnable parameters incl. the light probe q for JEPA models).
* Minimum viable model M* per family = viable configuration with the smallest C(M); "none in the evaluated range" otherwise.
* Per-seed pass counts (all three thresholds on the individual seed) are reported alongside.
* Diagnostic, reported next to tau_V but NOT part of the rule: `obs_blind_r2` (latent from real vs constant readings, same actions; ~1 = observation-blind latent that can still pass tau_V).
* H4: Wasserstein matching lowers M* — compared for E vs D, repaired E vs repaired D, EOP+W vs EOP, and EOP+W vs EOP+P.
