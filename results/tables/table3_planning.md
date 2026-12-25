# Table 3. Standard-task planning (ring, 5 seeds x 200 episodes)

| Controller | Success | 95% t-interval | Steps to success |
|---|---|---|---|
| True-state planner | 1.000 | [1.000, 1.000] | 10.5 |
| Posterior-sampling planner | 0.995 | [0.991, 0.999] | 16.2 |
| EOP latent planner | 0.882 | [0.794, 0.970] | 20.1 |
| EOP latent planner, amortised correction | 0.860 | [0.790, 0.930] | 16.2 |
| Open-loop exact-posterior planner | 0.745 | [0.693, 0.797] | 14.4 |
| Window-model planner | 0.716 | [0.639, 0.793] | 21.5 |
| GRU planner | 0.470 | [-0.053, 0.993] | 29.7 |
| EOP with latent reset every step | 0.237 | [0.142, 0.332] | 27.7 |
| Reactive hill-climbing controller | 0.135 | [0.127, 0.143] | 11.6 |
| Random actions | 0.028 | [0.012, 0.044] | 23.2 |
| EOP without actions | 0.020 | [0.008, 0.032] | 11.3 |
