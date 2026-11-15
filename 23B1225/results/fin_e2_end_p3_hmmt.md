# E2 end_p3 {"248069": 3.0} on the HMMT pool (2 seeds)

153/153 problems, samples [0, 1], 306 records.

| slice | n | acc | parse | acc given parsed | trunc | mean tok |
|---|---|---|---|---|---|---|
| overall | 306 | 0.448 | 0.549 | 0.8155 | 0.503 | 25746 |
| holdout | 70 | 0.371 | 0.514 | 0.7222 | 0.571 | 27559 |
| trained-on | 236 | 0.470 | 0.559 | 0.8409 | 0.483 | 25208 |
| hmmt_feb_2023 | 60 | 0.500 | 0.533 | 0.9375 | 0.483 | 25034 |
| hmmt_feb_2024 | 60 | 0.367 | 0.500 | 0.7333 | 0.517 | 26693 |
| hmmt_feb_2025 | 60 | 0.433 | 0.533 | 0.8125 | 0.550 | 26464 |
| hmmt_feb_2026 | 66 | 0.409 | 0.545 | 0.75 | 0.545 | 25262 |
| hmmt_nov_2025 | 60 | 0.533 | 0.633 | 0.8421 | 0.417 | 25326 |

**Midterm-50 score (graders' metric):** seed 42 = 36.0, mean over seeds 36.0, SD across seeds 0.0 (graders' baseline 43.5 +/- 4.12).
Per seed: {0: 36.0, 1: 36.0}

**Whole pool, per seed:** mean 44.77, SD 0.4667; standard error of a k-seed mean: {1: 0.47, 2: 0.33, 4: 0.23, 8: 0.17}

**Truncation headroom:** accuracy 0.4477, if_truncated_finished_at_acc_given_parsed 0.8581, problems_with_any_correct 81, problems_with_correct_under_16k 34, problems_with_correct_under_8k 5, median_tokens_correct 19222, median_tokens_wrong_finished 27185, shortest_correct_per_problem_median 19222

Pass-rate histogram: {'1': 56, '0': 72, '[0.5,1)': 25}
