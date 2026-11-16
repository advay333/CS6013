# B2: rot_ecsq (equal bytes per tensor) vs W08 S02, P1 HMMT proxy

W08 S02 = GPTQv2 + AWQ int3/int4 g128; ecsq_eq = GPTQv2 + rotation + ECSQ, no AWQ. E3's 0.3-0.7x tensor error was measured against plain GPTQ.

size: ecsq {'text_bytes': 1659669270, 'vision_bytes': 667028480, 'text_gib': 1.5456874575465918, 'size_frac': 0.19180833375275694, 'denominator_gib': 8.0585}  |  W08 S02 {'text_bytes': 1661303440, 'vision_bytes': 667028480, 'text_gib': 1.5472093969583511, 'size_frac': 0.1919971951304028, 'denominator_gib': 8.0585}
compress 19.5 min, decompress 3.34 min

| metric | W08 S02 | ecsq_eq | delta (ecsq - W08) +/- se | traces where ecsq lower |
|---|---|---|---|---|
| kl | 0.01382 | 0.01041 | -0.00341 +/- 0.00023 | 32/32 |
| kl_last256 | 0.00751 | 0.00565 | -0.00186 +/- 0.00030 | 30/32 |
| nll | 0.40666 | 0.40312 | -0.00354 +/- 0.00041 | 30/32 |
| lq_think_end | -1.18688 | -1.11337 | +0.07351 +/- 0.08138 | 12/32 |
| lq_im_end | -0.18421 | -0.14704 | +0.03716 +/- 0.01036 | 8/32 |

summaries (token-weighted):

```
w08s02  {"traces": 32, "tokens": 697199, "kl": 0.014108393230233279, "nll": 0.4156515261685988, "base_nll": 0.3999989527181218, "agree": 0.9617526653130477, "nll_gap": 0.015652573450476992, "kl_last256": 0.007507744059694232, "lq_think_end": -1.1868844933633227, "lp_think_end": -0.8540793925931212, "lq_im_end": -0.18420709458587226, "lp_im_end": -0.12041362774471054, "q_think_end_window": 5.389303020153502e-05, "p_think_end_window": 9.339412754344467e-05}
ecsq_eq {"traces": 32, "tokens": 697199, "kl": 0.010635316197679871, "nll": 0.4118269360567689, "base_nll": 0.3999989527181218, "agree": 0.9658132019319025, "nll_gap": 0.011827983338647097, "kl_last256": 0.005647727790346835, "lq_think_end": -1.1133702270744834, "lp_think_end": -0.8540793925931212, "lq_im_end": -0.14704297064236016, "lp_im_end": -0.12041362774471054, "q_think_end_window": 5.3910946279212e-05, "p_think_end_window": 9.339412754344467e-05}
```
