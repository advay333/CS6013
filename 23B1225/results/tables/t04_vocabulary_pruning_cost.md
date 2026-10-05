# Vocabulary pruning simulated on base (proxy, 88 dev traces)

| keep set | fill | rows kept | KL | fill norm | other pruning metrics |
|---|---|---|---|---|---|
| v1 | zero | 61122 | 0.00058 | 0 | {"fill_in_top20": 0} |
| v1 | mean_dropped | 61122 | 0.00052 | 0.272 | {"fill_in_top20": 0} |
| v1 | neg_mean_hidden | 61122 | 0.00266 | 0.645 | {"fill_in_top20": 0} |
| v2 | mean_dropped | 62334 | 0.00027 | 0.272 | {"fill_in_top20": 0} |
| v2 | zero | 62334 | 0.00029 | 0 | {"fill_in_top20": 0} |
