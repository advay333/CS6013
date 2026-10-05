# Allocation: predicted (sum of RTN unit KLs, 24 traces) vs measured (GPTQv2+AWQ build, proxy, 88 traces)

| recipe | predicted sum (RTN) | measured KL (GPTQ) | measured / predicted |
|---|---|---|---|
| flat int3 (C, 2B) | 0.195 | 0.0499 | 0.256 |
| a20_sweep (C1, 3B) | 0.081 | 0.0212 | 0.262 |
| a20t1_rans (3E shipped, dev in calib) | 0.055 | 0.0129 | 0.235 |
| a20t1_rans (Run 4 twin, held out) | 0.055 | 0.0129 | 0.235 |
| a10_tern (3F shipped) | 1.526 | 1.204 | 0.789 |
