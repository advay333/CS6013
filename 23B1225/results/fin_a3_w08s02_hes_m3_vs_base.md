| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| w08s02 | 19.200% | 153 x 2.0 | 0.395 [0.324, 0.467] | 0.435 | 0.910 | 0.582 | 27100 | 36.8 |
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| w08s02_hes_m3 | 19.200% | 153 x 2.0 | 0.493 [0.422, 0.569] | 0.569 | 0.868 | 0.467 | 25221 | 3.2 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| w08s02 | 153 | -0.082 [-0.134, -0.029] | 0.003 | 12/32 | +0.113 | -0.031 | 24/78 | 0.000 |
| w08s02_hes_m3 | 153 | +0.016 [-0.029, +0.065] | 0.590 | 22/21 | -0.009 | -0.008 | 62/50 | 0.299 |
