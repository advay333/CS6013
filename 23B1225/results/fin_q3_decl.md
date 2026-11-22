| model | size | n (probs x k) | acc [95% CI] | parse | acc given parsed | trunc | mean tok | Wait/10k |
|---|---|---|---|---|---|---|---|---|
| control | - | 153 x 1.0 | 0.039 [0.013, 0.072] | 0.588 | 0.067 | 0.471 | 23642 | 1.8 |
| b3 | - | 153 x 1.0 | 0.085 [0.046, 0.131] | 0.627 | 0.135 | 0.431 | 25837 | 2.1 |
| b4 | - | 153 x 1.0 | 0.085 [0.046, 0.131] | 0.693 | 0.123 | 0.386 | 25311 | 0.9 |
| b5 | - | 153 x 1.0 | 0.098 [0.052, 0.150] | 0.660 | 0.149 | 0.399 | 25518 | 0.5 |

Paired against **control** (per-problem means, common problems):

| model | n | delta acc [95% CI] | p | better/worse | loss: termination | loss: reasoning | shorter/longer | p (length) |
|---|---|---|---|---|---|---|---|---|
| b3 | 153 | +0.046 [+0.013, +0.085] | 0.037 | 8/1 | -0.005 | -0.040 | 50/59 | 0.444 |
| b4 | 153 | +0.046 [+0.007, +0.092] | 0.062 | 9/2 | -0.013 | -0.033 | 51/63 | 0.303 |
| b5 | 153 | +0.059 [+0.013, +0.105] | 0.021 | 11/2 | -0.011 | -0.048 | 51/61 | 0.395 |

**PICK: b5** (acc 0.098 vs control 0.039) -> set WINNER = 'q3_artifacts/rec_deep_pen_b5' in final_p08_sub10_rehearsal_molab.py and rerun it
