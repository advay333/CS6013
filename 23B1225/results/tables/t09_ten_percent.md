# 10%: RTN at 2 bits vs the shipped GPTQv2 ternary/int2 build

| model | size % | proxy KL | lq(</think>) (base -0.82) | argmax agree |
|---|---|---|---|---|
| RTN int2 g128, whole model (sweep) | - | 6.722 | -11.26 | 0.068 |
| RTN ternary g128, whole model (sweep) | - | 7.76 | -10.73 | 0.05 |
| GPTQv2 a10_tern, shipped (3F) | 9.635 | 1.204 | -6.28 | 0.664 |

Sweep rows: 24 traces, unpruned vocabulary. 3F: 88 traces, dev traces in calibration.
