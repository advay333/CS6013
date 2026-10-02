| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 123 x 8.0 | 0.512 [0.437, 0.586] | 0.563 | 0.910 | 0.465 | 24572 | 32.9 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
