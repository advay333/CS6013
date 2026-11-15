# A3 w08s02 + head penalty hes_m3 (weights), plain graders request, 2 seeds

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.493 | 0.569 | 0.8678 | 0.467 | 25221 |
| holdout | 70 | 0.357 | 0.429 | 0.8333 | 0.614 | 27605 |
| trained-on | 236 | 0.534 | 0.610 | 0.875 | 0.424 | 24514 |
| hmmt_feb_2023 | 60 | 0.517 | 0.567 | 0.9118 | 0.450 | 24248 |
| hmmt_feb_2024 | 60 | 0.383 | 0.483 | 0.7931 | 0.550 | 26420 |
| hmmt_feb_2025 | 60 | 0.467 | 0.533 | 0.875 | 0.483 | 25701 |
| hmmt_feb_2026 | 66 | 0.470 | 0.591 | 0.7949 | 0.470 | 25081 |
| hmmt_nov_2025 | 60 | 0.633 | 0.667 | 0.95 | 0.383 | 24669 |

**Midterm-50 score (graders' metric):** seed 42 = 44.0, mean over seeds 44.0, SD across seeds 0.0 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 44.0, 1: 44.0}

**Whole pool, per seed:** mean 49.34, SD 2.3122; standard error of a k-seed mean: {1: 2.31, 2: 1.63, 4: 1.16, 8: 0.82}

**Truncation headroom:** accuracy 0.4935, if_truncated_finished_at_acc_given_parsed 0.899, problems_with_any_correct 87, problems_with_correct_under_16k 35, problems_with_correct_under_8k 8, median_tokens_correct 18708, median_tokens_wrong_finished 26658, shortest_correct_per_problem_median 17741

Pass-rate histogram: {'1': 64, '0': 66, '[0.5,1)': 23}
