| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| a1old_b30 | - | 153 x 2.0 | 0.500 [0.431, 0.569] | 0.719 | 0.695 | 0.320 | 22926 | 3.3 |
| a1_b15 | - | 153 x 2.0 | 0.526 [0.458, 0.595] | 0.755 | 0.697 | 0.288 | 22757 | 9.8 |

Paired against **a1old_b30** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a1_b15 | 153 | +0.026 [-0.023, +0.078] | 0.375 | 26/21 | -0.025 | -0.001 | 67/68 | 1.000 |
