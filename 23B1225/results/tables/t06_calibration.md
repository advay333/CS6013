# Calibration ablation (GPTQv2+AWQ, flat int3, 20%; proxy 88 traces)

| calibration | KL | better than W06 on | lq(</think>) | compress min | peak GiB |
|---|---|---|---|---|---|
| W06 (128 x last 4K, AIME24/25 + MATH-500) | 0.0544 | - | -1.061 | - | - |
| A 128 x 4K | 0.05218 | 66/88 | -1.459 | 24 | 23 |
| B 512 x 4K | 0.05116 | 79/88 | -1.401 | 37 | 54 |
| C 64 x full | 0.04993 | 78/88 | -1.247 | 31 | 56 |
