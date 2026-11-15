| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| w08s02 | 19.200% | 153 x 2.0 | 0.395 [0.324, 0.467] | 0.435 | 0.910 | 0.582 | 27100 | 36.8 |
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| w08s02_hes_m3 | 19.200% | 153 x 2.0 | 0.493 [0.422, 0.569] | 0.569 | 0.868 | 0.467 | 25221 | 3.2 |

Paired against **w08s02** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| base | 153 | +0.082 [+0.029, +0.134] | 0.003 | 32/12 | -0.106 | +0.024 | 78/24 | 0.000 |
| w08s02_hes_m3 | 153 | +0.098 [+0.049, +0.147] | 0.000 | 34/9 | -0.116 | +0.018 | 81/17 | 0.000 |
