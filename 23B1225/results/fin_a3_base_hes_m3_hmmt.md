# A3 base + head penalty hes_m3 (weights), plain graders request, 2 seeds

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.542 | 0.680 | 0.7981 | 0.369 | 23506 |
| holdout | 70 | 0.486 | 0.586 | 0.8293 | 0.500 | 25881 |
| trained-on | 236 | 0.559 | 0.708 | 0.7904 | 0.331 | 22802 |
| hmmt_feb_2023 | 60 | 0.550 | 0.650 | 0.8462 | 0.400 | 22938 |
| hmmt_feb_2024 | 60 | 0.450 | 0.617 | 0.7297 | 0.417 | 24857 |
| hmmt_feb_2025 | 60 | 0.583 | 0.733 | 0.7955 | 0.350 | 23774 |
| hmmt_feb_2026 | 66 | 0.500 | 0.621 | 0.8049 | 0.379 | 23305 |
| hmmt_nov_2025 | 60 | 0.633 | 0.783 | 0.8085 | 0.300 | 22677 |

**Midterm-50 score (graders' metric):** seed 42 = 48.0, mean over seeds 45.0, SD across seeds 4.2426 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 48.0, 1: 42.0}

**Whole pool, per seed:** mean 54.25, SD 0.9263; standard error of a k-seed mean: {1: 0.93, 2: 0.65, 4: 0.46, 8: 0.33}

**Truncation headroom:** accuracy 0.5425, if_truncated_finished_at_acc_given_parsed 0.8372, problems_with_any_correct 95, problems_with_correct_under_16k 47, problems_with_correct_under_8k 12, median_tokens_correct 17254.5, median_tokens_wrong_finished 24641, shortest_correct_per_problem_median 16191

Pass-rate histogram: {'1': 71, '0': 58, '[0.5,1)': 24}
