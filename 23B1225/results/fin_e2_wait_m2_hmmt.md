# E2 wait_m2 {"13784": -2.0, "13428": -2.0, "3655": -2.0} on the HMMT pool (2 seeds)

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.523 | 0.667 | 0.7843 | 0.356 | 23742 |
| holdout | 70 | 0.500 | 0.557 | 0.8974 | 0.471 | 25541 |
| trained-on | 236 | 0.530 | 0.699 | 0.7576 | 0.322 | 23208 |
| hmmt_feb_2023 | 60 | 0.567 | 0.683 | 0.8293 | 0.333 | 22916 |
| hmmt_feb_2024 | 60 | 0.433 | 0.617 | 0.7027 | 0.383 | 25125 |
| hmmt_feb_2025 | 60 | 0.567 | 0.700 | 0.8095 | 0.333 | 24109 |
| hmmt_feb_2026 | 66 | 0.470 | 0.636 | 0.7381 | 0.409 | 23255 |
| hmmt_nov_2025 | 60 | 0.583 | 0.700 | 0.8333 | 0.317 | 23352 |

**Midterm-50 score (graders' metric):** seed 42 = 44.0, mean over seeds 40.0, SD across seeds 5.6569 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 44.0, 1: 36.0}

**Whole pool, per seed:** mean 52.28, SD 1.8455; standard error of a k-seed mean: {1: 1.85, 2: 1.3, 4: 0.92, 8: 0.65}

**Truncation headroom:** accuracy 0.5229, if_truncated_finished_at_acc_given_parsed 0.8023, problems_with_any_correct 94, problems_with_correct_under_16k 42, problems_with_correct_under_8k 11, median_tokens_correct 17324.0, median_tokens_wrong_finished 27674, shortest_correct_per_problem_median 17594.5

Pass-rate histogram: {'1': 66, '0': 59, '[0.5,1)': 28}
