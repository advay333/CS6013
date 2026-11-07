# P0.2 base model on the HMMT pool (8 seeds)

153/153 problems, samples [0, 1, 2, 3, 4, 5, 6, 7], 1224 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 1224 | 0.466 | 0.534 | 0.8716 | 0.502 | 25720 |
| holdout | 280 | 0.382 | 0.432 | 0.8843 | 0.596 | 27681 |
| trained-on | 944 | 0.490 | 0.565 | 0.8687 | 0.475 | 25139 |
| hmmt_feb_2023 | 240 | 0.512 | 0.554 | 0.9248 | 0.479 | 25042 |
| hmmt_feb_2024 | 240 | 0.354 | 0.454 | 0.7798 | 0.571 | 26656 |
| hmmt_feb_2025 | 240 | 0.487 | 0.554 | 0.8797 | 0.496 | 26200 |
| hmmt_feb_2026 | 264 | 0.436 | 0.519 | 0.8394 | 0.526 | 25527 |
| hmmt_nov_2025 | 240 | 0.542 | 0.592 | 0.9155 | 0.438 | 25196 |

**Midterm-50 score (graders' metric):** seed 42 = 40.0, mean over seeds 43.0, SD across seeds 3.3806 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 40.0, 1: 48.0, 2: 44.0, 3: 40.0, 4: 46.0, 5: 40.0, 6: 40.0, 7: 46.0}

**Whole pool, per seed:** mean 46.57, SD 2.7237; standard error of a k-seed mean: {1: 2.72, 2: 1.93, 4: 1.36, 8: 0.96}

**Truncation headroom:** accuracy 0.4657, if_truncated_finished_at_acc_given_parsed 0.9037, problems_with_any_correct 101, problems_with_correct_under_16k 43, problems_with_correct_under_8k 12, median_tokens_correct 19186.0, median_tokens_wrong_finished 25845, shortest_correct_per_problem_median 17231

Pass-rate histogram: {'1': 42, '0': 52, '[0.5,1)': 37, '(0,0.5)': 22}
