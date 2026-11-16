# C1 submission-ready 20% (rot_ecsq + head penalty), plain graders request, 4 seeds

153/153 problems, samples [0, 1, 2, 3], 612 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 612 | 0.492 | 0.610 | 0.807 | 0.428 | 24867 |
| holdout | 140 | 0.436 | 0.486 | 0.8971 | 0.557 | 27436 |
| trained-on | 472 | 0.508 | 0.646 | 0.7869 | 0.390 | 24105 |
| hmmt_feb_2023 | 120 | 0.500 | 0.583 | 0.8571 | 0.433 | 24172 |
| hmmt_feb_2024 | 120 | 0.417 | 0.583 | 0.7143 | 0.458 | 25836 |
| hmmt_feb_2025 | 120 | 0.500 | 0.608 | 0.8219 | 0.442 | 25569 |
| hmmt_feb_2026 | 132 | 0.477 | 0.614 | 0.7778 | 0.432 | 24626 |
| hmmt_nov_2025 | 120 | 0.567 | 0.658 | 0.8608 | 0.375 | 24157 |

**Midterm-50 score (graders' metric):** seed 42 = 42.0, mean over seeds 42.5, SD across seeds 3.7859 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 42.0, 1: 40.0, 2: 40.0, 3: 48.0}

**Whole pool, per seed:** mean 49.19, SD 2.5809; standard error of a k-seed mean: {1: 2.58, 2: 1.82, 4: 1.29, 8: 0.91}

**Truncation headroom:** accuracy 0.4918, if_truncated_finished_at_acc_given_parsed 0.8373, problems_with_any_correct 102, problems_with_correct_under_16k 44, problems_with_correct_under_8k 12, median_tokens_correct 19078, median_tokens_wrong_finished 26242.0, shortest_correct_per_problem_median 18172.0

Pass-rate histogram: {'1': 48, '0': 51, '[0.5,1)': 36, '(0,0.5)': 18}
