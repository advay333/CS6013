# 20% Track 1 vs Track 2 (both: GPTQv2+AWQ, pruned vocab, calibration C + dev)

| submission | size % | size if bit-packed % | proxy KL | lq(</think>) | dev acc | acc given parsed | compress min | decompress min |
|---|---|---|---|---|---|---|---|---|
| Track 2 (S01) | 19.52 | - | 0.021 | -1.203 | 0.435 | 0.863 | 25.05 | 3.9 |
| Track 1 (S02) | 19.2 | 21.25 | 0.0129 | -1.067 | 0.459 | 0.911 | 23.39 | 3.98 |

Dev numbers not held out (dev traces in calibration). Track 1 - Track 2 on dev: +0.024, p 0.40 (results/w07_run3g_t1_vs_t2.json).
