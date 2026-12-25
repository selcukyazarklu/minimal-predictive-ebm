# Table 2. Prediction and latent sufficiency (ring, d = 16, 5 seeds)

| Model | KL k=1 | KL k=10 | KL k=30 | MAE k=10 | Posterior R2 | Position accuracy |
|---|---|---|---|---|---|---|
| EOP, gradient correction | 0.140 | 0.158 | 0.372 | 0.069 | 0.914 | 0.881 |
| EOP, amortised correction | 0.102 | 0.154 | 0.605 | 0.071 | 0.939 | 0.898 |
| 8-step window model | 0.265 | 0.587 | 1.180 | 0.125 | 0.651 | 0.693 |
| GRU, squared error | 0.398 | 0.712 | 0.891 | 0.114 | 0.782 | 0.800 |
| EOP without actions | 0.514 | 1.174 | 0.922 | 0.229 | 0.351 | 0.439 |
| EOP without correction (K = 0) | 1.458 | 1.193 | 0.903 | 0.234 | -0.001 | 0.042 |
| Persistence | 0.708 | 1.515 | 1.284 | 0.276 | 0.221 | 0.300 |
| Untrained EOP (probe control) | - | - | - | - | 0.285 | 0.418 |
| Exact Bayes filter | 0 | 0 | 0 | 0.062 | 1 | 0.933 |
