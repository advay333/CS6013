| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| wait_m5 | - | 153 x 2.0 | 0.529 [0.458, 0.598] | 0.680 | 0.779 | 0.350 | 23362 | 0.6 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| wait_m5 | 153 | +0.052 [+0.003, +0.101] | 0.044 | 29/14 | -0.094 | +0.042 | 96/23 | 0.000 |
