# E2 wait_m5 {"13784": -5.0, "13428": -5.0, "3655": -5.0} on the HMMT pool (2 seeds)

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.529 | 0.680 | 0.7788 | 0.350 | 23362 |
| holdout | 70 | 0.471 | 0.600 | 0.7857 | 0.443 | 25431 |
| trained-on | 236 | 0.547 | 0.703 | 0.7771 | 0.322 | 22748 |
| hmmt_feb_2023 | 60 | 0.550 | 0.700 | 0.7857 | 0.333 | 22669 |
| hmmt_feb_2024 | 60 | 0.433 | 0.650 | 0.6667 | 0.367 | 23867 |
| hmmt_feb_2025 | 60 | 0.633 | 0.800 | 0.7917 | 0.233 | 23209 |
| hmmt_feb_2026 | 66 | 0.470 | 0.591 | 0.7949 | 0.455 | 23987 |
| hmmt_nov_2025 | 60 | 0.567 | 0.667 | 0.85 | 0.350 | 23014 |

**Midterm-50 score (graders' metric):** seed 42 = 46.0, mean over seeds 46.0, SD across seeds 0.0 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 46.0, 1: 46.0}

**Whole pool, per seed:** mean 52.94, SD 0.0; standard error of a k-seed mean: None

**Truncation headroom:** accuracy 0.5294, if_truncated_finished_at_acc_given_parsed 0.8017, problems_with_any_correct 95, problems_with_correct_under_16k 47, problems_with_correct_under_8k 12, median_tokens_correct 17214.5, median_tokens_wrong_finished 24920, shortest_correct_per_problem_median 16537

Pass-rate histogram: {'1': 67, '0': 58, '[0.5,1)': 28}
