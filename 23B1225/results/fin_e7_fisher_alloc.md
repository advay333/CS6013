# E7 bit allocation: per-band KL sweep vs Fisher (band / tensor / tile)

RTN g128 on 200 decoder linear tensors, embedding bf16; budget = a20_sweep's own bytes on them (1.483 GiB). 24 proxy traces. 'better' = traces with lower KL than sweep_band.

| allocation | GiB | int2/int3/int4 share | Fisher-predicted loss | KL | kl_last256 | better vs sweep |
|---|---|---|---|---|---|---|
| sweep_band | 1.483 | 0.00/0.58/0.42 | 6.1058e-05 | 0.08727 | 0.05878 | 0/24 |
| flat_int3 | 1.307 | 0.00/1.00/0.00 | 1.3084e-04 | 0.32251 | 0.19635 | 0/24 |
| fisher_band_b34 | 1.483 | 0.00/0.58/0.42 | 5.9370e-05 | 0.09184 | 0.06003 | 0/24 |
| fisher_band_b234 | 1.483 | 0.04/0.51/0.46 | 5.8617e-05 | 0.08743 | 0.05938 | 10/24 |
| fisher_tensor_b34 | 1.483 | 0.00/0.58/0.42 | 5.3840e-05 | 0.07933 | 0.05787 | 24/24 |
| fisher_tensor_b234 | 1.482 | 0.05/0.47/0.47 | 5.2830e-05 | 0.07933 | 0.04988 | 24/24 |
| fisher_tile_b34 | 1.483 | 0.00/0.58/0.42 | 5.0032e-05 | 0.06996 | 0.04391 | 24/24 |
| fisher_tile_b234 | 1.483 | 0.09/0.41/0.51 | 4.7496e-05 | 0.06741 | 0.04017 | 24/24 |
