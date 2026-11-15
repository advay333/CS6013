# E2 hes_m3 {"13784": -3.0, "13428": -3.0, "3655": -3.0, "50821": -3.0, "32645": -3.0, "20734": -3.0} on the HMMT pool (2 seeds)

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.536 | 0.673 | 0.7961 | 0.350 | 23401 |
| holdout | 70 | 0.486 | 0.600 | 0.8095 | 0.457 | 25133 |
| trained-on | 236 | 0.551 | 0.695 | 0.7927 | 0.318 | 22887 |
| hmmt_feb_2023 | 60 | 0.517 | 0.617 | 0.8378 | 0.400 | 22794 |
| hmmt_feb_2024 | 60 | 0.417 | 0.600 | 0.6944 | 0.417 | 24669 |
| hmmt_feb_2025 | 60 | 0.667 | 0.783 | 0.8511 | 0.283 | 23980 |
| hmmt_feb_2026 | 66 | 0.485 | 0.651 | 0.7442 | 0.364 | 23318 |
| hmmt_nov_2025 | 60 | 0.600 | 0.717 | 0.8372 | 0.283 | 22250 |

**Midterm-50 score (graders' metric):** seed 42 = 46.0, mean over seeds 45.0, SD across seeds 1.4142 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 46.0, 1: 44.0}

**Whole pool, per seed:** mean 53.59, SD 0.9263; standard error of a k-seed mean: {1: 0.93, 2: 0.65, 4: 0.46, 8: 0.33}

**Truncation headroom:** accuracy 0.5359, if_truncated_finished_at_acc_given_parsed 0.8143, problems_with_any_correct 94, problems_with_correct_under_16k 42, problems_with_correct_under_8k 11, median_tokens_correct 16892.0, median_tokens_wrong_finished 24425.0, shortest_correct_per_problem_median 16487.0

Pass-rate histogram: {'1': 70, '0': 59, '[0.5,1)': 24}
