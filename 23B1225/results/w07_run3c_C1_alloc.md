| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 123 x 2.0 | 0.524 [0.443, 0.602] | 0.569 | 0.921 | 0.463 | 24867 | 33.6 |
| C1_alloc | 19.519% | 123 x 2.0 | 0.447 [0.366, 0.528] | 0.504 | 0.887 | 0.533 | 25947 | 37.1 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| C1_alloc | 123 | -0.077 [-0.130, -0.024] | 0.009 | 10/27 | +0.058 | +0.020 | 27/56 | 0.002 |
