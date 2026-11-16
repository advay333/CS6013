| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 4.0 | 0.479 [0.410, 0.547] | 0.544 | 0.880 | 0.492 | 25800 | 34.8 |
| sub20 | - | 153 x 4.0 | 0.492 [0.426, 0.559] | 0.609 | 0.807 | 0.428 | 24867 | 3.2 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| sub20 | 153 | +0.013 [-0.018, +0.044] | 0.467 | 27/21 | -0.053 | +0.040 | 84/37 | 0.000 |
