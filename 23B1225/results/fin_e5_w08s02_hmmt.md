# E5 W08 S02 20% on the HMMT pool (2 seeds)

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.395 | 0.435 | 0.9098 | 0.582 | 27100 |
| holdout | 70 | 0.257 | 0.286 | 0.9 | 0.757 | 29219 |
| trained-on | 236 | 0.436 | 0.479 | 0.9115 | 0.530 | 26472 |
| hmmt_feb_2023 | 60 | 0.417 | 0.433 | 0.9615 | 0.583 | 26786 |
| hmmt_feb_2024 | 60 | 0.283 | 0.367 | 0.7727 | 0.650 | 28020 |
| hmmt_feb_2025 | 60 | 0.433 | 0.467 | 0.9286 | 0.550 | 27570 |
| hmmt_feb_2026 | 66 | 0.348 | 0.394 | 0.8846 | 0.621 | 26902 |
| hmmt_nov_2025 | 60 | 0.500 | 0.517 | 0.9677 | 0.500 | 26245 |

**Midterm-50 score (graders' metric):** seed 42 = 34.0, mean over seeds 35.0, SD across seeds 1.4142 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 34.0, 1: 36.0}

**Whole pool, per seed:** mean 39.55, SD 2.3122; standard error of a k-seed mean: {1: 2.31, 2: 1.63, 4: 1.16, 8: 0.82}

**Truncation headroom:** accuracy 0.3954, if_truncated_finished_at_acc_given_parsed 0.9246, problems_with_any_correct 71, problems_with_correct_under_16k 27, problems_with_correct_under_8k 4, median_tokens_correct 20917, median_tokens_wrong_finished 25490.5, shortest_correct_per_problem_median 20061

Pass-rate histogram: {'1': 50, '0': 82, '[0.5,1)': 21}
