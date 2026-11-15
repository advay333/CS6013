| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| end_p3 | - | 153 x 2.0 | 0.448 [0.376, 0.520] | 0.549 | 0.815 | 0.503 | 25746 | 33.0 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| end_p3 | 153 | -0.029 [-0.082, +0.023] | 0.321 | 18/23 | +0.008 | +0.021 | 54/52 | 0.923 |
