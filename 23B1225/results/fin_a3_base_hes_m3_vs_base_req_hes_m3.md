| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 2.0 | 0.477 [0.405, 0.549] | 0.559 | 0.854 | 0.487 | 25866 | 34.8 |
| base_req_hes_m3 | - | 153 x 2.0 | 0.536 [0.464, 0.608] | 0.673 | 0.796 | 0.350 | 23401 | 3.1 |
| base_hes_m3 | - | 153 x 2.0 | 0.542 [0.471, 0.614] | 0.680 | 0.798 | 0.369 | 23506 | 3.1 |

Paired against **base_req_hes_m3** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| base | 153 | -0.059 [-0.111, -0.007] | 0.037 | 17/29 | +0.098 | -0.039 | 25/93 | 0.000 |
| base_hes_m3 | 153 | +0.007 [-0.042, +0.056] | 0.900 | 24/20 | -0.005 | -0.001 | 64/58 | 0.651 |
