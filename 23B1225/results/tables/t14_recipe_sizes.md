# Priced recipe sizes (tools/predict_budget.py, AWQ upper bound)

| recipe | size % | bits/param |
|---|---|---|
| W06 20% (w3g128_flat) | 19.37 | 3.189 |
| C2 (flat3 + pruned int4 emb) | 17.34 | 2.855 |
| W07 20% T2 (a20_sweep) | 19.53 | 3.214 |
| W07 20% T1 bit-packed | 21.25 | 3.498 |
| W07 20% T1 rANS (3B entropy) | 19.31 | 3.179 |
| W07 10% T2 (a10_tern) | 9.635 | 1.586 |
