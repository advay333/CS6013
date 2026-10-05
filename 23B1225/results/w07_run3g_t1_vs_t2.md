| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| W07_S01_20 | - | 123 x 2.0 | 0.435 [0.354, 0.516] | 0.504 | 0.863 | 0.561 | 26390 | 37.8 |
| W07_S02_20 | - | 123 x 2.0 | 0.459 [0.378, 0.541] | 0.504 | 0.911 | 0.528 | 25703 | 35.7 |

Paired against **W07_S01_20** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| W07_S02_20 | 123 | +0.024 [-0.024, +0.073] | 0.399 | 18/12 | +0.000 | -0.024 | 45/32 | 0.171 |
