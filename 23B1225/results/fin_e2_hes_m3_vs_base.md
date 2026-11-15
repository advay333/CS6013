| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| hes_m3 | - | 153 x 2.0 | 0.536 [0.464, 0.608] | 0.673 | 0.796 | 0.350 | 23401 | 3.1 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| hes_m3 | 153 | +0.059 [+0.007, +0.111] | 0.037 | 29/17 | -0.091 | +0.032 | 93/25 | 0.000 |
