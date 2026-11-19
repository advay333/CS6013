| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | - | 153 x 2.0 | 0.542 [0.471, 0.614] | 0.859 | 0.631 | 0.173 | 20550 | 2.3 |
| a2_b15 | - | 153 x 2.0 | 0.539 [0.471, 0.608] | 0.794 | 0.679 | 0.232 | 20691 | 6.9 |

Paired against **a2_b15** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | 153 | +0.003 [-0.046, +0.052] | 1.000 | 23/21 | -0.041 | +0.038 | 78/67 | 0.406 |
