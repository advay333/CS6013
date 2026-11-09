# E8 thinking budget: base model forced to answer after C thinking tokens

612 base samples (P0.2, graders' request). Original 32K accuracy 0.479, truncation 0.492.

| cap | accuracy | delta vs 32K [95% CI] | better/worse probs | forced | acc natural | acc forced | forced parse | mean think tok | holdout acc |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | 0.188 | -0.291 [-0.346, -0.237] | 0/75 | 1.00 | 1.000 | 0.184 | 0.243 | 4089 | 0.093 |
| 8192 | 0.304 | -0.175 [-0.219, -0.132] | 3/60 | 0.94 | 1.000 | 0.262 | 0.340 | 8081 | 0.193 |
| 12288 | 0.382 | -0.096 [-0.132, -0.064] | 5/42 | 0.88 | 0.986 | 0.302 | 0.420 | 11803 | 0.250 |
| 16384 | 0.453 | -0.026 [-0.056, +0.002] | 15/22 | 0.80 | 0.975 | 0.325 | 0.463 | 15267 | 0.350 |
| 24576 | 0.556 | +0.077 [+0.051, +0.106] | 35/3 | 0.64 | 0.959 | 0.326 | 0.585 | 21196 | 0.479 |
