# A2 declaration (f153_c24k)

Candidates: samples [4, 5] (fresh: never used to choose training traces). Base: samples 0-7 on all 153; fresh samples [8, 9] on the unseen problems.

## All 153 problems (A2's numbers include memorisation of its ~90 HMMT traces)

| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 153 x 8.0 | 0.466 [0.399, 0.533] | 0.534 | 0.872 | 0.502 | 25720 | 34.0 |
| a2_b30 | - | 153 x 2.0 | 0.542 [0.471, 0.614] | 0.859 | 0.631 | 0.173 | 20550 | 2.3 |
| a2_b15 | - | 153 x 2.0 | 0.539 [0.471, 0.608] | 0.794 | 0.679 | 0.232 | 20691 | 6.9 |
| a1old_b30 | - | 153 x 2.0 | 0.500 [0.431, 0.569] | 0.719 | 0.695 | 0.320 | 22926 | 3.3 |
| a1_b15 | - | 153 x 2.0 | 0.526 [0.458, 0.595] | 0.755 | 0.697 | 0.288 | 22757 | 9.8 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | 153 | +0.077 [+0.033, +0.122] | 0.001 | 49/21 | -0.205 | +0.128 | 134/9 | 0.000 |
| a2_b15 | 153 | +0.074 [+0.029, +0.122] | 0.003 | 45/22 | -0.176 | +0.103 | 123/12 | 0.000 |
| a1old_b30 | 153 | +0.034 [-0.008, +0.079] | 0.134 | 37/27 | -0.128 | +0.094 | 106/22 | 0.000 |
| a1_b15 | 153 | +0.060 [+0.019, +0.105] | 0.008 | 41/21 | -0.154 | +0.093 | 111/18 | 0.000 |


### b choice: paired against a1old_b30

| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| a1old_b30 | - | 153 x 2.0 | 0.500 [0.431, 0.569] | 0.719 | 0.695 | 0.320 | 22926 | 3.3 |
| a1_b15 | - | 153 x 2.0 | 0.526 [0.458, 0.595] | 0.755 | 0.697 | 0.288 | 22757 | 9.8 |

Paired against **a1old_b30** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a1_b15 | 153 | +0.026 [-0.023, +0.078] | 0.375 | 26/21 | -0.025 | -0.001 | 67/68 | 1.000 |


### b choice: paired against a2_b15

| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | - | 153 x 2.0 | 0.542 [0.471, 0.614] | 0.859 | 0.631 | 0.173 | 20550 | 2.3 |
| a2_b15 | - | 153 x 2.0 | 0.539 [0.471, 0.608] | 0.794 | 0.679 | 0.232 | 20691 | 6.9 |

Paired against **a2_b15** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | 153 | +0.003 [-0.046, +0.052] | 1.000 | 23/21 | -0.041 | +0.038 | 78/67 | 0.406 |


## UNSEEN problems (61): vs base

| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 61 x 2.0 | 0.049 [0.016, 0.090] | 0.172 | 0.286 | 0.902 | 31697 | 35.8 |
| a2_b30 | - | 61 x 2.0 | 0.148 [0.082, 0.213] | 0.713 | 0.207 | 0.336 | 27218 | 2.2 |
| a2_b15 | - | 61 x 2.0 | 0.131 [0.074, 0.197] | 0.590 | 0.222 | 0.475 | 27559 | 7.4 |
| a1old_b30 | - | 61 x 2.0 | 0.090 [0.041, 0.148] | 0.459 | 0.196 | 0.615 | 29662 | 3.4 |
| a1_b15 | - | 61 x 2.0 | 0.139 [0.066, 0.221] | 0.516 | 0.270 | 0.566 | 29456 | 10.6 |

Paired against **base** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| a2_b30 | 61 | +0.098 [+0.033, +0.164] | 0.007 | 13/2 | -0.112 | +0.014 | 48/1 | 0.000 |
| a2_b15 | 61 | +0.082 [+0.025, +0.148] | 0.017 | 9/1 | -0.093 | +0.011 | 40/1 | 0.000 |
| a1old_b30 | 61 | +0.041 [-0.016, +0.107] | 0.309 | 8/4 | -0.056 | +0.015 | 33/1 | 0.000 |
| a1_b15 | 61 | +0.090 [+0.016, +0.172] | 0.040 | 10/3 | -0.093 | +0.003 | 33/2 | 0.000 |


## UNSEEN problems: vs a1_b15 (the better A1)

| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| base | - | 61 x 2.0 | 0.049 [0.016, 0.090] | 0.172 | 0.286 | 0.902 | 31697 | 35.8 |
| a2_b30 | - | 61 x 2.0 | 0.148 [0.082, 0.213] | 0.713 | 0.207 | 0.336 | 27218 | 2.2 |
| a2_b15 | - | 61 x 2.0 | 0.131 [0.074, 0.197] | 0.590 | 0.222 | 0.475 | 27559 | 7.4 |
| a1old_b30 | - | 61 x 2.0 | 0.090 [0.041, 0.148] | 0.459 | 0.196 | 0.615 | 29662 | 3.4 |
| a1_b15 | - | 61 x 2.0 | 0.139 [0.066, 0.221] | 0.516 | 0.270 | 0.566 | 29456 | 10.6 |

Paired against **a1_b15** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| base | 61 | -0.090 [-0.172, -0.016] | 0.040 | 3/10 | +0.098 | -0.008 | 2/33 | 0.000 |
| a2_b30 | 61 | +0.008 [-0.082, +0.090] | 1.000 | 11/9 | -0.041 | +0.033 | 43/10 | 0.000 |
| a2_b15 | 61 | -0.008 [-0.082, +0.057] | 1.000 | 8/8 | -0.016 | +0.025 | 37/9 | 0.000 |
| a1old_b30 | 61 | -0.049 [-0.131, +0.025] | 0.280 | 5/8 | +0.011 | +0.038 | 23/21 | 0.880 |


Power: 26 of the 61 unseen problems were solved at least once by any model here; a difference smaller than its CI is NOT evidence either way.

## Accuracy by training status (candidates, fresh samples)

| group | n | a2_b30 | a2_b15 | a1old_b30 | a1_b15 |
|---|---|---|---|---|---|
| trained by A1 and A2 | 21 | 0.857 | 0.952 | 0.857 | 0.857 |
| trained by A2 only | 71 | 0.789 | 0.768 | 0.747 | 0.761 |
| unseen | 61 | 0.147 | 0.131 | 0.090 | 0.139 |

Midterm-50 (TRAINED ON; graders' metric, one sample each): a2_b30 46/50; a2_b15 48/54; a1old_b30 48/46; a1_b15 46/48

## Decision

* rule: A2 if its all-153 accuracy >= A1's AND A2 - A1 on the unseen set >= -0.02
* best A1 a1_b15 (0.526), best A2 a2_b30 (0.542) on all 153
* A2 - A1 on unseen: +0.008 [-0.082, +0.090]
* **PICK: a2_b30** -> a2_artifacts/sub20_a2_b30_a2f153_c24k_r32_lr2e-04_cw256x2_s0_calf153_c24k
* FLAG: A1's two builds differ in calibration as well as b (a1old_b30 = old calibration)
