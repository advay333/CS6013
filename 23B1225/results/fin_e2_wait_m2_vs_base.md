| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| wait_m2 | - | 153 x 2.0 | 0.523 [0.451, 0.592] | 0.667 | 0.784 | 0.356 | 23742 | 6.7 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| wait_m2 | 153 | +0.046 [-0.003, +0.098] | 0.101 | 28/18 | -0.085 | +0.039 | 91/28 | 0.000 |
