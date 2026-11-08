# Week08 Submission02 20% on the midterm 50, 8 seeds

50/153 problems, samples [0, 1, 2, 3, 4, 5, 6, 7], 400 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 400 | 0.362 | 0.420 | 0.8631 | 0.605 | 26824 |
| holdout | 72 | 0.208 | 0.222 | 0.9375 | 0.778 | 30118 |
| trained-on | 328 | 0.396 | 0.463 | 0.8553 | 0.567 | 26101 |
| hmmt_feb_2023 | 136 | 0.434 | 0.485 | 0.8939 | 0.544 | 25486 |
| hmmt_feb_2024 | 136 | 0.324 | 0.397 | 0.8148 | 0.625 | 27418 |
| hmmt_feb_2025 | 0 | 0.000 | 0.000 | - | 0.000 | 0 |
| hmmt_feb_2026 | 128 | 0.328 | 0.375 | 0.875 | 0.648 | 27614 |
| hmmt_nov_2025 | 0 | 0.000 | 0.000 | - | 0.000 | 0 |

**Midterm-50 score (graders' metric):** seed 42 = 32.0, mean over seeds 36.25, SD across seeds 2.7124 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 32.0, 1: 40.0, 2: 38.0, 3: 38.0, 4: 36.0, 5: 34.0, 6: 38.0, 7: 34.0}

**Whole pool, per seed:** mean None, SD None; standard error of a k-seed mean: None

**Truncation headroom:** accuracy 0.3625, if_truncated_finished_at_acc_given_parsed 0.8847, problems_with_any_correct 24, problems_with_correct_under_16k 14, problems_with_correct_under_8k 3, median_tokens_correct 18619, median_tokens_wrong_finished 25664, shortest_correct_per_problem_median 15615.5

Pass-rate histogram: {'1': 13, '0': 26, '(0,0.5)': 6, '[0.5,1)': 5}
