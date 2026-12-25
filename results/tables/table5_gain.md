# Table 5. Standard-task success under a test-time change of light gain (3 seeds x 200 episodes, no retraining)

| Controller | Gain 0.8 | Gain 1.0 | Gain 1.2 |
|---|---|---|---|
| EOP d = 16, uncorrected | 0.002 | 0.873 | 0.042 |
| EOP d = 16 + online log-gain gradient | 0.630 | 0.692 | 0.255 |
| EOP d = 16 + gain bank, 21 gains | 0.858 | 0.772 | 0.758 |
| EOP d = 16 + gain bank, 41 gains (post hoc) | 0.837 | 0.763 | 0.710 |
| EOP d = 16 + known gain (upper bound) | 0.888 | - | 0.845 |
| EOP d = 8, uncorrected | 0.000 | 0.920 | 0.068 |
| EOP d = 8 + gain bank, 21 gains | 0.890 | 0.883 | 0.812 |
| Reactive hill-climbing controller | 0.123 | 0.135 | 0.150 |
| Posterior-sampling planner | 0.983 | 0.993 | 1.000 |
