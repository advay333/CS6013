# a1_b15 (a1_b15_a1final_calf153_c24k), samples 4-5

153/153 problems, samples [4, 5], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.526 | 0.755 | 0.697 | 0.288 | 22757 |
| holdout | 70 | 0.443 | 0.714 | 0.62 | 0.343 | 24627 |
| trained-on | 236 | 0.551 | 0.767 | 0.7182 | 0.271 | 22202 |
| hmmt_feb_2023 | 60 | 0.550 | 0.750 | 0.7333 | 0.300 | 22812 |
| hmmt_feb_2024 | 60 | 0.417 | 0.767 | 0.5435 | 0.283 | 24096 |
| hmmt_feb_2025 | 60 | 0.550 | 0.767 | 0.7174 | 0.283 | 22979 |
| hmmt_feb_2026 | 66 | 0.500 | 0.697 | 0.7174 | 0.333 | 22152 |
| hmmt_nov_2025 | 60 | 0.617 | 0.800 | 0.7708 | 0.233 | 21808 |

**Midterm-50 score (graders' metric):** seed 42 = None, mean over seeds 47.0, SD across seeds 1.4142 (graders' baseline 43.5 +/- 4.12).
Per seed: {4: 46.0, 5: 48.0}

**Whole pool, per seed:** mean 52.61, SD 0.4596; standard error of a k-seed mean: {1: 0.46, 2: 0.32, 4: 0.23, 8: 0.16}

**Truncation headroom:** accuracy 0.5261, if_truncated_finished_at_acc_given_parsed 0.7266, problems_with_any_correct 97, problems_with_correct_under_16k 46, problems_with_correct_under_8k 11, median_tokens_correct 16849, median_tokens_wrong_finished 25607, shortest_correct_per_problem_median 16576

Pass-rate histogram: {'1': 64, '0': 56, '[0.5,1)': 33}
