# Findings

[Back to results](README.md) · [Main README](../../README.md)

## Finding 1: Effect of Actor-Q Normalization

Following the Q-value scaling in [TD3+BC](https://arxiv.org/abs/2106.06860), we find that QNorm improves the RLT baseline's average seen-task success from **44.65% to 50.57%**. It also reduces the weighted Q-gradient contribution to actor updates in most settings. We therefore use QNorm in both RLT and Sight-RLT.

| Method | QNorm | Peg | Kit | Lift | Charger | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RLT | Off | 34.28 ± 5.29 | 32.88 ± 5.88 | 54.80 ± 0.88 | 56.65 ± 8.58 | 44.65 ± 2.88 |
| RLT | On | 33.62 ± 3.30 | 37.72 ± 6.97 | 63.30 ± 1.12 | 67.63 ± 8.45 | 50.57 ± 3.94 |
| Sight-RLT | Off | 38.62 ± 3.19 | 49.22 ± 7.17 | 53.63 ± 4.97 | 52.98 ± 11.08 | 48.61 ± 1.79 |
| Sight-RLT | On | 50.90 ± 4.20 | 53.95 ± 3.34 | 68.20 ± 5.24 | 74.30 ± 2.68 | 61.84 ± 2.59 |

![Weighted actor-Q gradient norms with and without QNorm](media/qnorm_weighted_gradients.png)
