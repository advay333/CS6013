# Week06 S01 (GPTQv2) vs S02 (+AWQ): length and termination, each paired against base

| target | set | model | longer than base | shorter than base | p (length sign) | termination loss |
|---|---|---|---|---|---|---|
| 40% | 322 q | S01_40 (no AWQ) | 172 | 129 | 0.0153 | 0.03 |
| 40% | 322 q | S02_40 (AWQ) | 146 | 155 | 0.6448 | 0.024 |
| 20% | 322 q | S01_20 (no AWQ) | 195 | 102 | 0 | 0.046 |
| 20% | 322 q | S02_20 (AWQ) | 205 | 94 | 0 | 0.044 |
| 20% | dev | S01_20 (no AWQ) | 58 | 27 | 0.001 | 0.07 |
| 20% | dev | S02_20 (AWQ) | 55 | 31 | 0.0127 | 0.038 |
| 40% | dev | S01_40 (no AWQ) | 49 | 33 | 0.097 | 0.045 |
| 40% | dev | S02_40 (AWQ) | 29 | 55 | 0.006 | -0.029 |
